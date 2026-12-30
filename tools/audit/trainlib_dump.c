/* Bottom-up audit, layer 1: the four train-lib entry points that section 17
 * never checked against a primary source (sgd_step, sgdm_step, clip_grad_norm,
 * lr_warmup_cosine). Emits results for tools/audit/trainlib_oracle.py to check
 * against torch and HuggingFace, neither of which links or imports Lancius.
 */
#include <lancius.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* Run a forward graph and copy `n` outputs into vals before the arena is
 * released.  Inputs stay bound by the caller; every internal node's runtime
 * pointer is reset first so a second evaluation reuses the same graph. */
static int rl_eval(lancius_graph* g, lancius_node* out, double* vals, size_t n) {
    if (!g || !out || !vals || n == 0) return -1;
    lancius_schedule* s = lancius_ir_schedule(g);
    if (!s) return -1;
    lancius_arena* a = lancius_arena_create(8u * 1024u * 1024u);
    if (!a) { lancius_schedule_destroy(s); return -1; }
    for (uint32_t w = 0; w < s->wave_count; w++)
        for (uint32_t k = 0; k < s->waves[w].node_count; k++) {
            lancius_node* nd = s->waves[w].nodes[k];
            if (nd->op != LANCIUS_OP_INPUT && nd->op != LANCIUS_OP_CONST) nd->rt->buffer = NULL;
        }
    lancius_clear_error();
    lancius_schedule_execute(s, a);
    int ok = 0;
    if (lancius_get_error() == LANCIUS_ERROR_OK && out->rt->buffer) {
        size_t oe = 1;
        for (uint8_t d = 0; d < out->ndim; d++) oe *= out->shape[d];
        if (oe >= n) {
            for (size_t i = 0; i < n; i++) vals[i] = out->rt->buffer[i];
            ok = 1;
        }
    }
    lancius_arena_destroy(a);
    lancius_schedule_destroy(s);
    return ok ? 0 : -1;
}

int main(int argc, char** argv) {
    const char* out = argc > 1 ? argv[1] : "temp/scratch/trainlib";
    char p[512];
    snprintf(p, sizeof p, "%s.meta", out);
    FILE* m = fopen(p, "w"); if (!m) { fprintf(stderr, "cannot write %s\n", p); return 2; }
    fprintf(m, "cases 1\n");

    /* --- SGD: plain and momentum, over a fixed gradient sweep --- */
    {
        snprintf(p, sizeof p, "%s.sgd.w", out);
        FILE* f = fopen(p, "w");
        enum { N = 6, T = 8 };
        double w0[N] = {0.5, -1.25, 3.0, 0.0, -0.75, 2.5};
        const double LRS[3] = {0.1, 0.01, 1.0};
        const double MOMS[3] = {0.0, 0.9, 0.99};
        for (int li = 0; li < 3; li++) {
          for (int mi = 0; mi < 3; mi++) {
                double lr = LRS[li], mom = MOMS[mi];
                double w[N], buf[N];
                for (int i = 0; i < N; i++) { w[i] = w0[i]; buf[i] = 0.0; }
                for (int t = 0; t < T; t++) {
                    double g[N];
                    for (int i = 0; i < N; i++)
                        g[i] = sin(1.7 * (i + 1) + 0.3 * t) * (1.0 + 0.1 * i);
                    if (mom == 0.0) lancius_sgd_step(w, g, N, lr);
                    else            lancius_sgdm_step(w, buf, g, N, lr, mom);
                }
                /* emit the ELEMENT INDEX too: the first version wrote all N
                 * elements without it and the oracle compared every row
                 * against element N-1, which manufactured large fake failures
                 * for the configs whose weights diverge fastest. */
                for (int i = 0; i < N; i++)
                    fprintf(f, "%.17g %.17g %.17g %d %d %d\n", lr, mom, w[i],
                            (int)(lr * 100), (int)(mom * 100), i);
          }
        }
        fclose(f);
    }

    /* --- clip_grad_norm: sweep gradients across the max_norm boundary --- */
    {
        snprintf(p, sizeof p, "%s.clip", out);
        FILE* f = fopen(p, "w");
        enum { CN = 5, CT = 12 };
        for (int t = 0; t < CT; t++) {
            double g[CN]; double pre = 0.0;
            /* sweep the pre-clip norm across max_norm so the boundary is hit */
            double scale = pow(10.0, -1.0 + 0.2 * t);
            for (int i = 0; i < CN; i++) {
                g[i] = scale * cos(2.3 * (i + 1) + 0.7 * t);
                pre += g[i] * g[i];
            }
            pre = sqrt(pre);
            double max_norm = 1.0;
            /* lancius_clip_grad_norm clips IN PLACE, so keep a pre-clip copy.
             * Without this the dump reports pre-clip norms alongside post-clip
             * gradients, and an external oracle handed those gradients would
             * compare the wrong quantity -- my first version did exactly that
             * and produced four large, entirely fictional failures. */
            double g0[CN];
            for (int i = 0; i < CN; i++) g0[i] = g[i];
            double returned = lancius_clip_grad_norm(g, CN, max_norm);
            double post = 0.0;
            for (int i = 0; i < CN; i++) post += g[i] * g[i];
            post = sqrt(post);
            fprintf(f, "%.17g %.17g %.17g %d\n", pre, returned, post, t);
            for (int i = 0; i < CN; i++) fprintf(f, "g%d %.17g\n", i, g0[i]);
        }
        fclose(f);
    }

    /* --- lr_warmup_cosine: dense sweep, two lr_min settings --- */
    {
        snprintf(p, sizeof p, "%s.lr", out);
        FILE* f = fopen(p, "w");
        enum { warmup = 5, total = 20 };
        const double lrmax = 1e-3, lrmin = 1e-5;
        for (int step = 0; step <= total + 2; step++)
            fprintf(f, "%d %.17g\n", step,
                    lancius_lr_warmup_cosine(step, warmup, total, lrmax, lrmin));
        /* lr_min == 0 is the common case and the one HF's default matches */
        for (int step = 0; step <= total + 2; step++)
            fprintf(f, "z%d %.17g\n", step,
                    lancius_lr_warmup_cosine(step, warmup, total, lrmax, 0.0));
        fclose(f);
    }
    /* --- RL / policy losses (losses.h) ---
     * Emits `tag index value` lines; trainlib_oracle.py recomputes every one
     * from the definitions in NumPy, so these functions have an independent
     * oracle and not only the in-tree known-answer audit. */
    {
        snprintf(p, sizeof p, "%s.rl", out);
        FILE* f = fopen(p, "w");
        if (!f) { fprintf(stderr, "cannot write %s\n", p); return 2; }
        double vals[8];

        /* KL rows over [3,4] logits; row 0 has a 2000-logit gap. */
        {
            enum { R = 3, V = 4 };
            double pd[R * V] = {0.0, 1000.0, -1000.0, 2.0,
                                3.0, 1.0, -1.0, 0.0,
                                500.0, 500.0, 499.0, 1.0};
            double qd[R * V] = {0.0, -1000.0, 1000.0, -2.0,
                                -1.0, 2.0, 0.0, 3.0,
                                -500.0, 1.0, 0.0, -499.0};
            lancius_graph* g = lancius_graph_create();
            lancius_node* P = lancius_input(g, R, V);
            lancius_node* Q = lancius_input(g, R, V);
            lancius_node* kl = lancius_kl_rows(g, P, Q);
            P->rt->buffer = pd;
            Q->rt->buffer = qd;
            if (rl_eval(g, kl, vals, R) != 0) { fprintf(stderr, "rl kl failed\n"); return 2; }
            for (int r = 0; r < R; r++) fprintf(f, "kl %d %.17g\n", r, vals[r]);
            lancius_graph_destroy(g);
        }

        /* advantage-CE and GRPO (tame logits; KL is exercised above). */
        {
            enum { R = 3, V = 4 };
            double lg[R * V] = {0.5, -0.2, 1.0, 0.3,
                                -0.7, 0.4, 0.2, 0.9,
                                1.2, -0.5, 0.1, 0.0};
            double rf[R * V] = {0.1, 0.3, -0.4, 0.8,
                                0.6, -0.5, 0.2, 0.0,
                                0.2, 0.1, 0.4, -0.3};
            double ids[R] = {1.0, 3.0, 0.0};
            double adv[R] = {0.8, -0.4, 0.25};
            lancius_graph* g = lancius_graph_create();
            lancius_node* L = lancius_input(g, R, V);
            lancius_node* RF = lancius_input(g, R, V);
            lancius_node* ID = lancius_input(g, R, 1);
            lancius_node* AD = lancius_input(g, R, 1);
            lancius_node* ace = lancius_advantage_ce(g, L, ID, AD, -1.0);
            lancius_node* grpo = lancius_grpo_loss(g, L, ID, AD, RF, 0.3, -1.0);
            L->rt->buffer = lg;
            RF->rt->buffer = rf;
            ID->rt->buffer = ids;
            AD->rt->buffer = adv;
            if (rl_eval(g, ace, vals, 1) != 0) { fprintf(stderr, "rl ace failed\n"); return 2; }
            fprintf(f, "advantage_ce -1 %.17g\n", vals[0]);
            if (rl_eval(g, grpo, vals, 1) != 0) { fprintf(stderr, "rl grpo failed\n"); return 2; }
            fprintf(f, "grpo -1 %.17g\n", vals[0]);
            lancius_graph_destroy(g);
        }

        /* PPO clipped surrogate: in-range, upper-clipped and lower-clipped rows. */
        {
            enum { R = 3, V = 4 };
            double lg[R * V] = {0.5, -0.2, 1.0, 0.3,
                                -0.7, 0.4, 0.2, 0.9,
                                1.2, -0.5, 0.1, 0.0};
            double ids[R] = {1.0, 3.0, 0.0};
            double old_nll[R] = {1.2, 0.7, -1.0};
            double adv[R] = {0.8, -0.4, 0.25};
            lancius_graph* g = lancius_graph_create();
            lancius_node* L = lancius_input(g, R, V);
            lancius_node* ID = lancius_input(g, R, 1);
            lancius_node* OLD = lancius_input(g, R, 1);
            lancius_node* AD = lancius_input(g, R, 1);
            lancius_node* ppo = lancius_ppo_loss(g, L, ID, OLD, AD, 0.2, -1.0);
            L->rt->buffer = lg;
            ID->rt->buffer = ids;
            OLD->rt->buffer = old_nll;
            AD->rt->buffer = adv;
            if (rl_eval(g, ppo, vals, 1) != 0) { fprintf(stderr, "rl ppo failed\n"); return 2; }
            fprintf(f, "ppo -1 %.17g\n", vals[0]);
            lancius_graph_destroy(g);
        }

        /* DPO pairwise preference loss. */
        {
            enum { R = 2, V = 4 };
            double pc[R * V] = {0.5, -0.2, 1.0, 0.3, -0.7, 0.4, 0.2, 0.9};
            double pr[R * V] = {0.1, 0.3, -0.4, 0.8, 0.6, -0.5, 0.2, 0.0};
            double rc[R * V] = {0.2, 0.1, 0.5, -0.1, -0.3, 0.2, 0.1, 0.4};
            double rr[R * V] = {0.0, 0.2, -0.1, 0.3, 0.4, -0.2, 0.0, 0.1};
            double cid[R] = {1.0, 3.0};
            double rid[R] = {2.0, 0.0};
            lancius_graph* g = lancius_graph_create();
            lancius_node* PC = lancius_input(g, R, V);
            lancius_node* PR = lancius_input(g, R, V);
            lancius_node* RC = lancius_input(g, R, V);
            lancius_node* RR = lancius_input(g, R, V);
            lancius_node* CID = lancius_input(g, R, 1);
            lancius_node* RID = lancius_input(g, R, 1);
            lancius_node* dpo = lancius_dpo_loss(g, PC, PR, RC, RR, CID, RID, 0.1, -1.0);
            PC->rt->buffer = pc;
            PR->rt->buffer = pr;
            RC->rt->buffer = rc;
            RR->rt->buffer = rr;
            CID->rt->buffer = cid;
            RID->rt->buffer = rid;
            if (rl_eval(g, dpo, vals, 1) != 0) { fprintf(stderr, "rl dpo failed\n"); return 2; }
            fprintf(f, "dpo -1 %.17g\n", vals[0]);
            lancius_graph_destroy(g);
        }

        /* Clipped value loss: outside the clip (row 0, row 1) and inside (row 2). */
        {
            enum { R = 3 };
            double vd[R] = {0.5, -0.6, 0.2};
            double od[R] = {0.1, -0.2, 0.9};
            double rd[R] = {0.5, 0.3, 0.0};
            lancius_graph* g = lancius_graph_create();
            lancius_node* Vn = lancius_input(g, R, 1);
            lancius_node* On = lancius_input(g, R, 1);
            lancius_node* Rn = lancius_input(g, R, 1);
            lancius_node* vl = lancius_ppo_value_loss(g, Vn, On, Rn, 0.2);
            Vn->rt->buffer = vd;
            On->rt->buffer = od;
            Rn->rt->buffer = rd;
            if (rl_eval(g, vl, vals, 1) != 0) { fprintf(stderr, "rl value failed\n"); return 2; }
            fprintf(f, "value -1 %.17g\n", vals[0]);
            lancius_graph_destroy(g);
        }

        /* GAE (host-side, closed form). */
        {
            const double rewards[4] = {1.0, 0.5, -0.2, 2.0};
            const double values[4] = {0.3, -0.1, 0.4, 0.2};
            double adv[4], ret[4];
            if (lancius_gae(rewards, values, 4, 0.9, 0.8, adv, ret) != 0) {
                fprintf(stderr, "rl gae failed\n"); return 2;
            }
            for (int i = 0; i < 4; i++) {
                fprintf(f, "gae_adv %d %.17g\n", i, adv[i]);
                fprintf(f, "gae_ret %d %.17g\n", i, ret[i]);
            }
        }
        fclose(f);
    }

    fclose(m);
    printf("trainlib dump written to %s\n", out);
    return 0;
}