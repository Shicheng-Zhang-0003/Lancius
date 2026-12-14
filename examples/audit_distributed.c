/*
 * audit_distributed: the TCP ring communicator, proven with real processes.
 *
 * Forks `WORLD` children on loopback, each with its own rank and port, and
 * checks:
 *   1. all-reduce SUM against the serial sum (ring order is not the serial
 *      order, so this is a tolerance check, not bit equality)
 *   2. all-reduce MAX and MIN (order-independent: exact)
 *   3. broadcast from a non-zero root
 *   4. barrier: no child may report completion before every rank arrived
 *   5. world_size 1 is a no-op
 *   6. an unreachable peer fails with an error instead of hanging
 *
 * Exit 0 iff every check passes.
 */
#define _POSIX_C_SOURCE 200809L
#include <lancius.h>
#include <lancius/lancius_distributed.h>
#include <lancius/lancius_framework.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define WORLD 4
#define COUNT 257

typedef struct {
    double tp[2][20];      /* [rank][4*5] tensor-parallel matmul result */
    double zero_w[2][2][4]; /* [rank][param][elem] after shard+step+gather */
    size_t zero_np[2];     /* group params held by each rank */
    double zero_tot[2];    /* group state elements held by each rank */
    double sum[WORLD][COUNT];
    double maxv[WORLD][COUNT];
    double minv[WORLD][COUNT];
    double bcast[WORLD][COUNT];
    int status[WORLD];
} shared_t;

static int g_checks = 0;
static int g_fails = 0;

static void check(int cond, const char* what) {
    g_checks++;
    if (!cond) { g_fails++; printf("  FAIL: %s\n", what); }
}

static void fill_rank(double* p, size_t n, int rank, unsigned salt) {
    for (size_t i = 0; i < n; i++)
        p[i] = sin((double)(rank + 1) * (double)(i % 17) * 0.37 + (double)salt) * (double)(rank + 1);
}

static int pick_free_port(void) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    a.sin_port = 0;
    int port = -1;
    if (bind(fd, (struct sockaddr*)&a, sizeof(a)) == 0) {
        socklen_t len = sizeof(a);
        if (getsockname(fd, (struct sockaddr*)&a, &len) == 0) port = (int)ntohs(a.sin_port);
    }
    close(fd);
    return port;
}

static void child_main(int rank, const lancius_dist_endpoint* eps, shared_t* sh) {
    lancius_dist* d = lancius_dist_create(rank, WORLD, eps, 10000);
    if (!d) _exit(10);
    if (lancius_dist_rank(d) != rank || lancius_dist_world_size(d) != WORLD) _exit(11);

    double sum[COUNT], maxv[COUNT], minv[COUNT], bcast[COUNT];
    fill_rank(sum, COUNT, rank, 1);
    fill_rank(maxv, COUNT, rank, 2);
    fill_rank(minv, COUNT, rank, 3);
    fill_rank(bcast, COUNT, rank, 4);
    if (lancius_allreduce(d, sum, COUNT, LANCIUS_DIST_SUM) != 0) _exit(12);
    if (lancius_allreduce(d, maxv, COUNT, LANCIUS_DIST_MAX) != 0) _exit(13);
    if (lancius_allreduce(d, minv, COUNT, LANCIUS_DIST_MIN) != 0) _exit(14);
    if (lancius_dist_broadcast(d, bcast, COUNT, 2) != 0) _exit(15);
    if (lancius_barrier(d) != 0) _exit(16);

    memcpy(sh->sum[rank], sum, sizeof(sum));
    memcpy(sh->maxv[rank], maxv, sizeof(maxv));
    memcpy(sh->minv[rank], minv, sizeof(minv));
    memcpy(sh->bcast[rank], bcast, sizeof(bcast));
    sh->status[rank] = 1;
    lancius_dist_destroy(d);
    _exit(0);
}


/* ---------------- data-parallel trainer slice ---------------- */

typedef struct {
    double x[4];
    double y;
} trow_t;

typedef struct {
    lancius_module_t* mod;
    lancius_graph* g;
    lancius_training_graph* tg;
    lancius_schedule* bwd;
    lancius_arena* ar;
    lancius_node *X, *Y, *W;
    double *xb, *yb;
    size_t rows;
} train_fixture;

static lancius_param_t* g_Wparam;

/* loss = mean((X @ W - Y)^2), X [rows,4], W [4,1], Y [rows,1]; the W
 * gradient is copied into the parameter so the trainer owns the update. */
static int tb_step(void* ctx, const void* batch_rows, size_t nrows,
                   lancius_trainer_t* tr, double* loss_out) {
    (void)tr;
    train_fixture* f = (train_fixture*)ctx;
    if (nrows != f->rows) return -2;
    const trow_t* rows = (const trow_t*)batch_rows;
    for (size_t r = 0; r < nrows; r++) {
        memcpy(f->xb + r * 4, rows[r].x, 4 * sizeof(double));
        f->yb[r] = rows[r].y;
    }
    lancius_arena_reset(f->ar);
    lancius_schedule_execute(f->bwd, f->ar);
    if (lancius_get_error() != LANCIUS_ERROR_OK) { lancius_clear_error(); return -3; }
    if (!f->tg->loss_node || !f->tg->loss_node->runtime_data) return -4;
    *loss_out = f->tg->loss_node->runtime_data[0];
    lancius_node* gw = f->tg->grad_nodes[f->W->id];
    if (!gw || !gw->runtime_data) return -5;
    memcpy(g_Wparam->grad, gw->runtime_data, 4 * sizeof(double));
    return 0;
}

static int train_build(train_fixture* f, size_t rows, int keep_graph) {
    memset(f, 0, sizeof(*f));
    f->rows = rows;
    f->mod = lancius_module_create("dp");
    f->g = lancius_graph_create();
    f->xb = (double*)calloc(rows * 4, sizeof(double));
    f->yb = (double*)calloc(rows, sizeof(double));
    if (!f->mod || !f->g || !f->xb || !f->yb) return -1;
    lancius_param_t* pw = lancius_module_add_param(f->mod, "W", 4, 1);
    if (!pw) return -1;
    for (int i = 0; i < 4; i++) pw->data[i] = 0.1 * (i + 1);
    g_Wparam = pw;
    f->W = lancius_input(f->g, 4, 1);
    f->X = lancius_input(f->g, rows, 4);
    f->Y = lancius_input(f->g, rows, 1);
    if (!f->W || !f->X || !f->Y) return -1;
    lancius_node_bind_external(f->W, pw->data);
    lancius_node_bind_external(f->X, f->xb);
    lancius_node_bind_external(f->Y, f->yb);
    lancius_node* pred = lancius_matmul(f->g, f->X, f->W);
    lancius_node* diff = pred ? lancius_sub(f->g, pred, f->Y) : NULL;
    lancius_node* sq = diff ? lancius_mul(f->g, diff, diff) : NULL;
    lancius_node* tot = sq ? lancius_sum(f->g, sq) : NULL;
    lancius_node* inv = lancius_const_scalar(f->g, 1.0 / (double)rows, 2);
    lancius_node* loss = (tot && inv) ? lancius_mul(f->g, tot, inv) : NULL;
    if (!loss) return -1;
    f->tg = lancius_ir_autodiff(f->g, loss);
    f->bwd = f->tg ? lancius_ir_schedule(f->tg->graph) : NULL;
    f->ar = lancius_arena_create(32 * 1024 * 1024);
    (void)keep_graph;
    return (f->tg && f->bwd && f->ar) ? 0 : -1;
}

static void train_rows(trow_t* rows, size_t n, size_t offset) {
    for (size_t i = 0; i < n; i++) {
        size_t j = offset + i;
        for (int d = 0; d < 4; d++) rows[i].x[d] = sin((double)(j * 4 + d) * 0.31);
        rows[i].y = 0.5 * rows[i].x[0] - 0.25 * rows[i].x[1] + 0.125 * rows[i].x[2];
    }
}

/* One sharded AdamW step: each rank owns half the params, then gathers. */
static void child_zero(int rank, const lancius_dist_endpoint* eps, shared_t* sh) {
    lancius_dist* d = lancius_dist_create(rank, 2, eps, 10000);
    if (!d) _exit(30);
    lancius_module_t* mod = lancius_module_create("z");
    lancius_param_t* p0 = lancius_module_add_param(mod, "w0", 4, 1);
    lancius_param_t* p1 = lancius_module_add_param(mod, "w1", 4, 1);
    if (!mod || !p0 || !p1) _exit(31);
    for (int i = 0; i < 4; i++) {
        p0->data[i] = 0.1 * (i + 1);
        p0->grad[i] = 0.2 - 0.05 * i;
        p1->data[i] = -0.3 + 0.1 * i;
        p1->grad[i] = -0.1 + 0.03 * i;
    }
    lancius_optimizer_t* opt = lancius_optimizer_create(LANC_OPT_ADAMW);
    lancius_param_t* all[2] = {p0, p1};
    if (!opt || lancius_optimizer_add_group(opt, all, 2, 1.0, 0.01) != 0) _exit(32);
    if (lancius_optimizer_shard_group(opt, 0, d) != 0) _exit(33);
    lancius_optimizer_step(opt, 0.05);
    if (lancius_optimizer_gather_params(opt, d) != 0) _exit(34);
    sh->zero_np[rank] = opt->groups[0].nparams;
    sh->zero_tot[rank] = (double)opt->groups[0].total_n;
    for (int i = 0; i < 4; i++) {
        sh->zero_w[rank][0][i] = p0->data[i];
        sh->zero_w[rank][1][i] = p1->data[i];
    }
    lancius_optimizer_destroy(opt);
    lancius_module_destroy(mod);
    lancius_dist_destroy(d);
    _exit(0);
}

/* Tensor-parallel linear: the output columns are split, then gathered. */
static void child_tp(int rank, const lancius_dist_endpoint* eps, shared_t* sh) {
    lancius_dist* d = lancius_dist_create(rank, 2, eps, 10000);
    if (!d) _exit(40);
    enum { M = 4, K = 6, N = 5 };
    double a[M * K], w[K * N], out[M * N];
    for (int i = 0; i < M * K; i++) a[i] = 0.1 * (double)(i + 1) - 0.4;
    for (int i = 0; i < K * N; i++) w[i] = 0.2 - 0.03 * (double)i;
    if (lancius_parallel_matmul(d, out, a, w, M, K, N) != 0) _exit(41);
    for (int i = 0; i < M * N; i++) sh->tp[rank][i] = out[i];
    lancius_dist_destroy(d);
    _exit(0);
}

int main(void) {
    printf("================================================================\n");
    printf("  Lancius distributed ring audit (world=%d)\n", WORLD);
    printf("================================================================\n");

    int ports[WORLD];
    for (int i = 0; i < WORLD; i++) {
        ports[i] = pick_free_port();
        if (ports[i] < 0) { printf("  FAIL: no free port\n"); return 1; }
        for (int j = 0; j < i; j++) if (ports[j] == ports[i]) { i--; break; }
    }
    lancius_dist_endpoint eps[WORLD];
    for (int i = 0; i < WORLD; i++) { eps[i].host = "127.0.0.1"; eps[i].port = ports[i]; }

    shared_t* sh = (shared_t*)mmap(NULL, sizeof(shared_t), PROT_READ | PROT_WRITE,
                                   MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    check(sh != MAP_FAILED, "shared result region maps");
    if (sh == MAP_FAILED) return 1;
    memset(sh, 0, sizeof(*sh));

    pid_t kids[WORLD];
    int spawned = 1;
    for (int r = 0; r < WORLD; r++) {
        pid_t pid = fork();
        if (pid == 0) child_main(r, eps, sh);
        if (pid < 0) { spawned = 0; break; }
        kids[r] = pid;
    }
    check(spawned, "all ranks forked");
    int all_exit0 = 1;
    for (int r = 0; r < WORLD; r++) {
        int st = 0;
        if (waitpid(kids[r], &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) all_exit0 = 0;
    }
    check(all_exit0, "every rank exited cleanly");
    int all_done = 1;
    for (int r = 0; r < WORLD; r++) if (sh->status[r] != 1) all_done = 0;
    check(all_done, "every rank passed the barrier");

    /* References, independently computed here. */
    double ref_sum[COUNT] = {0}, ref_max[COUNT], ref_min[COUNT], ref_bcast[COUNT];
    for (int r = 0; r < WORLD; r++) {
        double s[COUNT], mx[COUNT], mn[COUNT], bc[COUNT];
        fill_rank(s, COUNT, r, 1);
        fill_rank(mx, COUNT, r, 2);
        fill_rank(mn, COUNT, r, 3);
        fill_rank(bc, COUNT, r, 4);
        for (size_t i = 0; i < COUNT; i++) {
            ref_sum[i] += s[i];
            if (r == 0 || mx[i] > ref_max[i]) ref_max[i] = mx[i];
            if (r == 0 || mn[i] < ref_min[i]) ref_min[i] = mn[i];
            if (r == 2) ref_bcast[i] = bc[i];
        }
    }

    int sum_ok = 1, max_ok = 1, min_ok = 1, bc_ok = 1;
    for (int r = 0; r < WORLD; r++) {
        for (size_t i = 0; i < COUNT; i++) {
            double tol = 1e-12 * (1.0 + fabs(ref_sum[i]));
            if (fabs(sh->sum[r][i] - ref_sum[i]) > tol) sum_ok = 0;
            if (sh->maxv[r][i] != ref_max[i]) max_ok = 0;
            if (sh->minv[r][i] != ref_min[i]) min_ok = 0;
            if (sh->bcast[r][i] != ref_bcast[i]) bc_ok = 0;
        }
    }
    check(sum_ok, "all-reduce SUM matches the serial sum on every rank");
    check(max_ok, "all-reduce MAX is exact on every rank");
    check(min_ok, "all-reduce MIN is exact on every rank");
    check(bc_ok, "broadcast from root 2 reaches every rank");

    /* Data-parallel trainer: two ranks average their gradients; the result
     * must equal one process stepping on the union batch. */
    {
        enum { DPW = 2, PB = 8 };
        int dp_ports[DPW];
        for (int i = 0; i < DPW; i++) dp_ports[i] = pick_free_port();
        lancius_dist_endpoint dpe[DPW];
        for (int i = 0; i < DPW; i++) { dpe[i].host = "127.0.0.1"; dpe[i].port = dp_ports[i]; }
        double* wsh = (double*)mmap(NULL, DPW * 4 * sizeof(double), PROT_READ | PROT_WRITE,
                                    MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        check(wsh != MAP_FAILED, "trainer result region maps");
        if (wsh != MAP_FAILED) {
            trow_t all[DPW * PB];
            train_rows(all, DPW * PB, 0);
            pid_t kids2[DPW];
            int ok_fork = 1;
            for (int r = 0; r < DPW; r++) {
                pid_t pid = fork();
                if (pid == 0) {
                    lancius_dist* d = lancius_dist_create(r, DPW, dpe, 10000);
                    if (!d) _exit(20);
                    train_fixture f;
                    if (train_build(&f, PB, 0) != 0) _exit(21);
                    lancius_trainer_t* tr = lancius_trainer_create(f.mod);
                    lancius_optimizer_t* opt = lancius_optimizer_create(LANC_OPT_SGD);
                    if (!tr || !opt || lancius_optimizer_add_group(opt, &g_Wparam, 1, 1.0, 0.0) != 0) _exit(22);
                    tr->opt = opt;
                    tr->clip = 0.0;
                    tr->step_fn = tb_step;
                    tr->step_ctx = &f;
                    lancius_trainer_set_distributed(tr, d);
                    double loss = 0.0;
                    if (lancius_trainer_step_on_batch(tr, all + r * PB, PB, &loss) != 0) _exit(23);
                    memcpy(wsh + r * 4, g_Wparam->data, 4 * sizeof(double));
                    lancius_trainer_destroy(tr);
                    lancius_optimizer_destroy(opt);
                    lancius_dist_destroy(d);
                    _exit(0);
                }
                if (pid < 0) { ok_fork = 0; break; }
                kids2[r] = pid;
            }
            check(ok_fork, "trainer ranks forked");
            int exit_ok = 1;
            for (int r = 0; r < DPW; r++) {
                int st = 0;
                if (waitpid(kids2[r], &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) exit_ok = 0;
            }
            check(exit_ok, "trainer ranks exited cleanly");

            /* Single-process reference on the union batch. */
            train_fixture f;
            check(train_build(&f, DPW * PB, 0) == 0, "reference trainer builds");
            lancius_trainer_t* tr = lancius_trainer_create(f.mod);
            lancius_optimizer_t* opt = lancius_optimizer_create(LANC_OPT_SGD);
            check(tr && opt, "reference trainer allocates");
            if (tr && opt) {
                lancius_optimizer_add_group(opt, &g_Wparam, 1, 1.0, 0.0);
                tr->opt = opt;
                tr->clip = 0.0;
                tr->step_fn = tb_step;
                tr->step_ctx = &f;
                double loss = 0.0;
                check(lancius_trainer_step_on_batch(tr, all, DPW * PB, &loss) == 0,
                      "reference trainer steps");
                double worst = 0.0;
                for (int r = 0; r < DPW; r++)
                    for (int i = 0; i < 4; i++) {
                        double d = fabs(wsh[r * 4 + i] - g_Wparam->data[i]);
                        if (d > worst) worst = d;
                    }
                printf("  trainer: max |W_distributed - W_serial| = %.3e\n", worst);
                check(worst < 1e-10, "data-parallel step matches the serial union step");
            }
            if (tr) lancius_trainer_destroy(tr);
            if (opt) lancius_optimizer_destroy(opt);
            if (f.bwd) lancius_schedule_destroy(f.bwd);
            if (f.tg) lancius_training_graph_destroy(f.tg);
            if (f.g) lancius_graph_destroy(f.g);
            if (f.mod) lancius_module_destroy(f.mod);
            if (f.ar) lancius_arena_destroy(f.ar);
            free(f.xb);
            free(f.yb);
            munmap(wsh, DPW * 4 * sizeof(double));
        }
    }

    /* world_size 1 is a valid no-op ring. */
    {
        lancius_dist_endpoint one = {"127.0.0.1", pick_free_port()};
        lancius_dist* d = lancius_dist_create(0, 1, &one, 1000);
        check(d != NULL, "world 1 creates");
        if (d) {
            double buf[4] = {1.0, -2.0, 3.5, 0.0};
            check(lancius_allreduce(d, buf, 4, LANCIUS_DIST_SUM) == 0 &&
                  buf[0] == 1.0 && buf[1] == -2.0 && buf[2] == 3.5,
                  "world 1 collectives are no-ops");
            lancius_dist_destroy(d);
        }
    }

    /* An unreachable successor must fail, not hang. */
    {
        lancius_dist_endpoint pair[2];
        pair[0].host = "127.0.0.1";
        pair[0].port = pick_free_port();
        pair[1].host = "127.0.0.1";
        pair[1].port = pick_free_port(); /* nobody listens here */
        lancius_clear_error();
        lancius_dist* d = lancius_dist_create(0, 2, pair, 300);
        check(d == NULL, "unreachable peer is rejected");
        check(lancius_get_error() != LANCIUS_ERROR_OK, "unreachable peer sets an error");
    }

    /* ZeRO-1: sharded optimizer state, gathered weights. */
    {
        int zports[2] = {pick_free_port(), pick_free_port()};
        lancius_dist_endpoint zeps[2];
        for (int i = 0; i < 2; i++) { zeps[i].host = "127.0.0.1"; zeps[i].port = zports[i]; }
        pid_t kids3[2];
        int ok_fork = 1;
        for (int r = 0; r < 2; r++) {
            pid_t pid = fork();
            if (pid == 0) child_zero(r, zeps, sh);
            if (pid < 0) { ok_fork = 0; break; }
            kids3[r] = pid;
        }
        check(ok_fork, "ZeRO ranks forked");
        int exit_ok = 1;
        for (int r = 0; r < 2; r++) {
            int st = 0;
            if (waitpid(kids3[r], &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) exit_ok = 0;
        }
        check(exit_ok, "ZeRO ranks exited cleanly");
        check(sh->zero_np[0] == 1 && sh->zero_np[1] == 1, "each rank holds half the parameters");
        check(sh->zero_tot[0] == 4.0 && sh->zero_tot[1] == 4.0, "optimizer state is halved per rank");

        /* Serial reference with the same init and grads. */
        lancius_module_t* mod = lancius_module_create("z");
        lancius_param_t* p0 = lancius_module_add_param(mod, "w0", 4, 1);
        lancius_param_t* p1 = lancius_module_add_param(mod, "w1", 4, 1);
        if (p0 && p1) {
            for (int i = 0; i < 4; i++) {
                p0->data[i] = 0.1 * (i + 1);
                p0->grad[i] = 0.2 - 0.05 * i;
                p1->data[i] = -0.3 + 0.1 * i;
                p1->grad[i] = -0.1 + 0.03 * i;
            }
            lancius_optimizer_t* opt = lancius_optimizer_create(LANC_OPT_ADAMW);
            lancius_param_t* all[2] = {p0, p1};
            if (opt && lancius_optimizer_add_group(opt, all, 2, 1.0, 0.01) == 0) {
                lancius_optimizer_step(opt, 0.05);
                int same = 1;
                for (int r = 0; r < 2; r++)
                    for (int i = 0; i < 4; i++) {
                        if (sh->zero_w[r][0][i] != p0->data[i]) same = 0;
                        if (sh->zero_w[r][1][i] != p1->data[i]) same = 0;
                    }
                check(same, "gathered weights equal a serial optimizer step exactly");
            } else {
                check(0, "serial reference optimizer builds");
            }
            if (opt) lancius_optimizer_destroy(opt);
        }
        lancius_module_destroy(mod);
    }

    /* Tensor parallel: split columns, gather, match a serial matmul. */
    {
        int tports[2] = {pick_free_port(), pick_free_port()};
        lancius_dist_endpoint teps[2];
        for (int i = 0; i < 2; i++) { teps[i].host = "127.0.0.1"; teps[i].port = tports[i]; }
        pid_t kids4[2];
        int ok_fork = 1;
        for (int r = 0; r < 2; r++) {
            pid_t pid = fork();
            if (pid == 0) child_tp(r, teps, sh);
            if (pid < 0) { ok_fork = 0; break; }
            kids4[r] = pid;
        }
        check(ok_fork, "tensor-parallel ranks forked");
        int exit_ok = 1;
        for (int r = 0; r < 2; r++) {
            int st = 0;
            if (waitpid(kids4[r], &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st) != 0) exit_ok = 0;
        }
        check(exit_ok, "tensor-parallel ranks exited cleanly");
        {
            enum { M = 4, K = 6, N = 5 };
            double a[M * K], w[K * N], ref[M * N];
            for (int i = 0; i < M * K; i++) a[i] = 0.1 * (double)(i + 1) - 0.4;
            for (int i = 0; i < K * N; i++) w[i] = 0.2 - 0.03 * (double)i;
            kernel_matmul(ref, a, w, M, K, N);
            int same = 1;
            for (int r = 0; r < 2; r++)
                for (int i = 0; i < M * N; i++)
                    if (sh->tp[r][i] != ref[i]) same = 0;
            check(same, "tensor-parallel matmul equals the serial matmul exactly");
        }
    }

    /* Environment plumbing for multi-process launches. */
    {
        char portbuf[16];
        snprintf(portbuf, sizeof(portbuf), "%d", pick_free_port());
        setenv("LANCIUS_RANK", "0", 1);
        setenv("LANCIUS_WORLD", "1", 1);
        setenv("LANCIUS_HOSTS", "127.0.0.1", 1);
        setenv("LANCIUS_PORTS", portbuf, 1);
        lancius_dist* d = lancius_dist_from_env();
        check(d != NULL, "dist_from_env builds a world-1 ring");
        if (d) { check(lancius_dist_world_size(d) == 1, "env ring reports world 1"); lancius_dist_destroy(d); }
        unsetenv("LANCIUS_PORTS");
        unsetenv("LANCIUS_PORT_BASE");
        lancius_clear_error();
        check(lancius_dist_from_env() == NULL, "missing port in the env is rejected");
        check(lancius_get_error() == LANCIUS_ERROR_INVALID_SHAPE,
              "missing env port error is INVALID_SHAPE");
        unsetenv("LANCIUS_RANK");
        unsetenv("LANCIUS_WORLD");
        unsetenv("LANCIUS_HOSTS");
    }

    munmap(sh, sizeof(shared_t));
    printf("================================================================\n");
    printf("  DISTRIBUTED AUDIT COMPLETE: %d checks, %d failures\n", g_checks, g_fails);
    printf("================================================================\n");
    return g_fails == 0 ? 0 : 1;
}
