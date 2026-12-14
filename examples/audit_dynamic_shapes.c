/*
 * audit_dynamic_shapes: respecialize one graph to new INPUT shapes.
 *
 * The oracle is the builder itself: a graph built at shape A is
 * respecialized to shape B, and every node's shape must equal the same
 * builder's output when called directly at shape B. Then both graphs run on
 * the same values and must produce bit-identical outputs.
 *
 * Also checked: literal-attribute ops reject incompatible respecialization,
 * unsupported ops fail loud, and the input-shape setter validates its input.
 *
 * Exit 0 iff every check passes.
 */
#include <lancius.h>
#include <lancius/lancius_serialize_v2.h>
#include <lancius/lancius_shape_cache.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static int g_checks = 0;
static int g_fails = 0;

static void check(int cond, const char* what) {
    g_checks++;
    if (!cond) { g_fails++; printf("  FAIL: %s\n", what); }
}

typedef struct {
    lancius_graph* g;
    lancius_node* out;
    lancius_node** inputs; /* INPUT nodes in graph order */
    size_t n_inputs;
} built_t;

static int finalize(built_t* b) {
    if (!b->g || !b->out) return -1;
    b->inputs = (lancius_node**)malloc(b->g->node_count * sizeof(lancius_node*));
    if (!b->inputs) return -1;
    b->n_inputs = 0;
    for (uint32_t i = 0; i < b->g->node_count; i++)
        if (b->g->nodes[i]->op == LANCIUS_OP_INPUT) b->inputs[b->n_inputs++] = b->g->nodes[i];
    return 0;
}

static int fill_graph_inputs(built_t* b);
static void free_graph_inputs(built_t* b);

static void destroy_built(built_t* b) {
    free(b->inputs);
    if (b->g) lancius_graph_destroy(b->g);
    memset(b, 0, sizeof(*b));
}

/* ---------------- scenarios ---------------- */

/* Attention block: Q/K/V [S,H,D] + mask [S,S] -> masked ATTENTION ->
 * RMSNORM -> SWIGLU. Varies the sequence axis only (the fused op is 3D). */
static int scen_attention(built_t* b, size_t unused, size_t S) {
    enum { H = 2, D = 4 };
    (void)unused;
    memset(b, 0, sizeof(*b));
    b->g = lancius_graph_create();
    if (!b->g) return -1;
    lancius_node* q = lancius_input_3d(b->g, S, H, D);
    lancius_node* k = lancius_input_3d(b->g, S, H, D);
    lancius_node* v = lancius_input_3d(b->g, S, H, D);
    lancius_node* m = lancius_input(b->g, S, S);
    lancius_node* gamma = lancius_input(b->g, 1, H * D);
    if (!q || !k || !v || !m || !gamma) return -1;
    lancius_node* a = lancius_attention_masked(b->g, q, k, v, m);
    lancius_node* norm = a ? lancius_rmsnorm(b->g, a, gamma) : NULL;
    lancius_node* sw = norm ? lancius_swiglu(b->g, norm, norm) : NULL;
    b->out = sw;
    return finalize(b);
}

/* Elementwise/broadcast + concat + slice + softmax + sum_axis_nd. */
static int scen_mix(built_t* b, size_t B, size_t S) {
    memset(b, 0, sizeof(*b));
    b->g = lancius_graph_create();
    if (!b->g) return -1;
    lancius_node* a = lancius_input(b->g, B, 1);
    lancius_node* c = lancius_input(b->g, 1, S);
    if (!a || !c) return -1;
    lancius_node* sum = lancius_add(b->g, a, c);        /* [B,S] */
    lancius_node* prod = sum ? lancius_mul(b->g, sum, c) : NULL;
    const lancius_node* cat_ins[2] = {prod, prod};
    lancius_node* cat = prod ? lancius_concat(b->g, cat_ins, 2, 1) : NULL; /* [B,2S] */
    lancius_node* sl = cat ? lancius_slice(b->g, cat, 1, 1, 2) : NULL;   /* [B,2], spec is shape-independent */
    lancius_node* sm = sl ? lancius_softmax(b->g, sl) : NULL;
    lancius_node* nd = sm ? lancius_sum_axis_nd(b->g, sm, 1) : NULL;    /* [B,1] */
    b->out = nd;
    return finalize(b);
}

/* Matmul + sparse CE: logits [R,8] from X [R,4] @ W [4,8], ids [R,1]. */
static int scen_ce(built_t* b, size_t R, size_t unused) {
    (void)unused;
    memset(b, 0, sizeof(*b));
    b->g = lancius_graph_create();
    if (!b->g) return -1;
    lancius_node* x = lancius_input(b->g, R, 4);
    lancius_node* w = lancius_input(b->g, 4, 8);
    lancius_node* ids = lancius_input(b->g, R, 1);
    lancius_node* lg = (x && w) ? lancius_matmul(b->g, x, w) : NULL;
    b->out = (lg && ids) ? lancius_cross_entropy_tokens(b->g, lg, ids, -1.0) : NULL;
    return finalize(b);
}

/* LM head: X [B,S,D] -> reshape_infer [0,D] = [B*S,D] -> matmul -> CE.
 * The flatten's leading dim is inferred, so S and B can change. */
static int scen_lm_head(built_t* b, size_t B, size_t S) {
    enum { D = 4, V = 8 };
    memset(b, 0, sizeof(*b));
    b->g = lancius_graph_create();
    if (!b->g) return -1;
    lancius_node* x = lancius_input_3d(b->g, B, S, D);
    lancius_node* w = lancius_input(b->g, D, V);
    lancius_node* ids = lancius_input(b->g, B * S, 1);
    lancius_node* flat = x ? lancius_reshape_infer(b->g, x, 2, 0, D, 1, 1) : NULL;
    lancius_node* lg = (flat && w) ? lancius_matmul(b->g, flat, w) : NULL;
    b->out = (lg && ids) ? lancius_cross_entropy_tokens(b->g, lg, ids, -1.0) : NULL;
    return finalize(b);
}

/* Vision: conv (stride 1, pad 1) -> maxpool -> flatten, dynamic H/W. */
static int scen_conv(built_t* b, size_t unused, size_t HW) {
    (void)unused;
    memset(b, 0, sizeof(*b));
    b->g = lancius_graph_create();
    if (!b->g) return -1;
    lancius_node* x = lancius_input_4d(b->g, 2, 3, HW, HW);
    lancius_node* w = lancius_input_4d(b->g, 4, 3, 3, 3);
    lancius_node* c = (x && w) ? lancius_conv2d(b->g, x, w, 1, 1) : NULL;
    lancius_node* mp = c ? lancius_maxpool2d(b->g, c, 2, 2) : NULL;
    b->out = mp ? lancius_flatten(b->g, mp) : NULL;
    return finalize(b);
}

/* ---------------- training-graph respecialization ---------------- */

/* A tiny LM: tok/pos embeddings -> rmsnorm -> reshape_infer flatten ->
 * matmul head -> sparse CE. Returns the graph, output and inputs. */
static int scen_train(built_t* b, size_t B, size_t S) {
    enum { V = 8, D = 4, P = 8 };
    memset(b, 0, sizeof(*b));
    b->g = lancius_graph_create();
    if (!b->g) return -1;
    lancius_node* tok = lancius_input(b->g, B, S);
    lancius_node* pos = lancius_input(b->g, 1, S);
    lancius_node* ids = lancius_input(b->g, B * S, 1);
    lancius_node* embW = lancius_input(b->g, V, D);
    lancius_node* posW = lancius_input(b->g, P, D);
    lancius_node* gamma = lancius_input(b->g, 1, D);
    lancius_node* headW = lancius_input(b->g, D, V);
    if (!tok || !pos || !ids || !embW || !posW || !gamma || !headW) return -1;
    lancius_node* e1 = lancius_embedding(b->g, tok, embW);   /* [B,S,D] */
    lancius_node* e2 = lancius_embedding(b->g, pos, posW);   /* [1,S,D] */
    lancius_node* x = (e1 && e2) ? lancius_add(b->g, e1, e2) : NULL;
    lancius_node* h = x ? lancius_rmsnorm(b->g, x, gamma) : NULL;
    lancius_node* flat = h ? lancius_reshape_infer(b->g, h, 2, 0, D, 1, 1) : NULL; /* [B*S,D] */
    lancius_node* lg = (flat && headW) ? lancius_matmul(b->g, flat, headW) : NULL;
    b->out = (lg && ids) ? lancius_cross_entropy_tokens(b->g, lg, ids, -1.0) : NULL;
    return finalize(b);
}

/* Execute a backward schedule with fresh arena buffers. */
static int run_backward(lancius_training_graph* tg, lancius_arena* ar) {
    lancius_schedule* s = lancius_ir_schedule(tg->graph);
    if (!s) return -1;
    for (uint32_t w = 0; w < s->wave_count; w++)
        for (uint32_t i = 0; i < s->waves[w].node_count; i++) {
            lancius_node* n = s->waves[w].nodes[i];
            if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) { n->runtime_data = NULL; n->runtime_data_f32 = NULL; }
        }
    lancius_clear_error();
    lancius_schedule_execute(s, ar);
    int ok = lancius_get_error() == LANCIUS_ERROR_OK;
    lancius_schedule_destroy(s);
    return ok ? 0 : -1;
}

static void audit_train_respecialize(void) {
    enum { B = 2, S0 = 4, S1 = 6 };
    built_t A, C;
    if (scen_train(&A, B, S0) != 0 || scen_train(&C, B, S1) != 0) {
        check(0, "training scenarios build");
        destroy_built(&A);
        destroy_built(&C);
        return;
    }
    int set_ok = 1;
    for (size_t i = 0; i < A.n_inputs; i++)
        if (lancius_node_set_input_shape(A.inputs[i], C.inputs[i]->ndim, C.inputs[i]->shape) != 0) set_ok = 0;
    check(set_ok, "training inputs respecialize");
    check(lancius_graph_propagate_shapes(A.g) == 0, "training graph propagates");
    {
        int same = (A.g->node_count == C.g->node_count);
        for (uint32_t i = 0; same && i < A.g->node_count; i++) {
            lancius_node* na = A.g->nodes[i];
            lancius_node* nc = C.g->nodes[i];
            if (na->op != nc->op || na->ndim != nc->ndim) same = 0;
            else for (uint8_t d = 0; d < 4; d++) if (na->shape[d] != nc->shape[d]) same = 0;
            if (!same) printf("        node %u differs: op %d/%d\n", i, (int)na->op, (int)nc->op);
        }
        check(same, "every training-graph node shape matches the fresh build");
    }

    /* Autodiff snapshots INPUT data pointers at build time, so bind values
     * before differentiating (the same contract as training examples). */
    check(fill_graph_inputs(&A) == 0 && fill_graph_inputs(&C) == 0, "training values bound");
    lancius_training_graph* tgA = lancius_ir_autodiff(A.g, A.out);
    lancius_training_graph* tgC = lancius_ir_autodiff(C.g, C.out);
    check(tgA != NULL && tgC != NULL, "autodiff rebuilds on both graphs");
    if (tgA && tgC) {
        lancius_arena* ar = lancius_arena_create(64 * 1024 * 1024);
        check(ar != NULL, "training arena allocates");
        if (ar) {
            int ra = run_backward(tgA, ar);
            double lossA = ra == 0 && tgA->loss_node->runtime_data ? tgA->loss_node->runtime_data[0] : NAN;
            int rc = run_backward(tgC, ar);
            double lossC = rc == 0 && tgC->loss_node->runtime_data ? tgC->loss_node->runtime_data[0] : NAN;
            check(ra == 0 && rc == 0, "both training graphs execute");
            check(lossA == lossC, "respecialized loss is bit-identical");
            int grads = 1;
            double worst_grad = 0.0;
            for (size_t i = 0; i < A.n_inputs; i++) {
                lancius_node* ga = tgA->grad_nodes[A.inputs[i]->id];
                lancius_node* gc = tgC->grad_nodes[C.inputs[i]->id];
                /* Integer id inputs carry no gradient in either graph. */
                if (!ga && !gc) continue;
                if (!ga || !gc || !ga->runtime_data || !gc->runtime_data) { grads = 0; continue; }
                size_t ne = 0;
                (void)lancius_node_elements_checked(A.inputs[i], &ne);
                if (ne == 0) { grads = 0; continue; }
                for (size_t k = 0; k < ne; k++) {
                    double a = ga->runtime_data[k], c = gc->runtime_data[k];
                    double rel = fabs(a - c) / (fabs(a) + fabs(c) + 1e-30);
                    if (rel > worst_grad) worst_grad = rel;
                }
            }
            /* Norm-gamma backward accumulates per-thread partials under a
             * critical section, so its last bits depend on thread order;
             * everything else is exactly reproducible. */
            check(grads && worst_grad < 1e-12, "respecialized gradients match a fresh build");
            if (worst_grad >= 1e-12) printf("        worst grad rel diff %.3e\n", worst_grad);
            lancius_arena_destroy(ar);
        }
        free_graph_inputs(&A);
        free_graph_inputs(&C);
    }
    if (tgA) lancius_training_graph_destroy(tgA);
    if (tgC) lancius_training_graph_destroy(tgC);
    destroy_built(&A);
    destroy_built(&C);
}

/* ---------------- driver ---------------- */

static int fill_graph_inputs(built_t* b) {
    for (size_t i = 0; i < b->n_inputs; i++) {
        lancius_node* n = b->inputs[i];
        size_t elems = 0;
        if (!lancius_node_elements_checked(n, &elems) || elems == 0) return -1;
        n->runtime_data = (double*)malloc(elems * sizeof(double));
        if (!n->runtime_data) return -1;
        /* Small integers: valid token ids for CE, harmless elsewhere. */
        for (size_t k = 0; k < elems; k++)
            n->runtime_data[k] = (double)((k + i * 3) % 8);
    }
    return 0;
}

static void free_graph_inputs(built_t* b) {
    for (size_t i = 0; i < b->n_inputs; i++) { free(b->inputs[i]->runtime_data); b->inputs[i]->runtime_data = NULL; }
}

static int run_graph(built_t* b, double** out_data) {
    lancius_schedule* s = lancius_ir_schedule(b->g);
    lancius_arena* ar = lancius_arena_create(32 * 1024 * 1024);
    if (!s || !ar) { if (s) lancius_schedule_destroy(s); if (ar) lancius_arena_destroy(ar); return -1; }
    for (uint32_t w = 0; w < s->wave_count; w++)
        for (uint32_t i = 0; i < s->waves[w].node_count; i++) {
            lancius_node* n = s->waves[w].nodes[i];
            if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) { n->runtime_data = NULL; n->runtime_data_f32 = NULL; }
        }
    lancius_clear_error();
    lancius_schedule_execute(s, ar);
    int ok = lancius_get_error() == LANCIUS_ERROR_OK && b->out->runtime_data != NULL;
    size_t elems = 0;
    if (ok && (!lancius_node_elements_checked(b->out, &elems) || elems == 0)) ok = 0;
    if (ok) {
        *out_data = (double*)malloc(elems * sizeof(double));
        if (!*out_data) ok = 0;
        else memcpy(*out_data, b->out->runtime_data, elems * sizeof(double));
    }
    lancius_schedule_destroy(s);
    lancius_arena_destroy(ar);
    return ok ? 0 : -1;
}

typedef int (*scen_fn)(built_t* b, size_t d0, size_t d1);

static void audit_scenario(const char* name, scen_fn fn, size_t a0, size_t a1,
                           size_t b0, size_t b1) {
    built_t A, B;
    if (fn(&A, a0, a1) != 0 || fn(&B, b0, b1) != 0) {
        check(0, "scenario builds");
        destroy_built(&A);
        destroy_built(&B);
        return;
    }
    /* Apply B's input shapes to A, then propagate. */
    int set_ok = 1;
    for (size_t i = 0; i < A.n_inputs && i < B.n_inputs; i++) {
        if (lancius_node_set_input_shape(A.inputs[i], B.inputs[i]->ndim, B.inputs[i]->shape) != 0) set_ok = 0;
    }
    check(set_ok && A.n_inputs == B.n_inputs, "input shapes are assigned");
    check(lancius_graph_propagate_shapes(A.g) == 0, "shape propagation succeeds");

    int same = (A.g->node_count == B.g->node_count);
    size_t worst = 0;
    for (uint32_t i = 0; same && i < A.g->node_count; i++) {
        lancius_node* na = A.g->nodes[i];
        lancius_node* nb = B.g->nodes[i];
        if (na->op != nb->op || na->ndim != nb->ndim) { same = 0; break; }
        for (uint8_t d = 0; d < 4; d++) {
            size_t da = na->shape[d], db = nb->shape[d];
            size_t diff = da > db ? da - db : db - da;
            if (diff > worst) worst = diff;
            if (diff != 0) same = 0;
        }
    }
    check(same, "every propagated shape equals the builder at the new shape");
    if (!same) printf("        (%s) worst dim difference %zu\n", name, worst);

    /* Execution equality on the same values. */
    int ok = fill_graph_inputs(&A) == 0 && fill_graph_inputs(&B) == 0;
    check(ok, "input values are bound");
    if (ok) {
        double* oa = NULL;
        double* ob = NULL;
        int ra = run_graph(&A, &oa);
        int rb = run_graph(&B, &ob);
        check(ra == 0 && rb == 0, name);
        if (ra == 0 && rb == 0) {
            size_t elems = 0;
            (void)lancius_node_elements_checked(A.out, &elems);
            check(memcmp(oa, ob, elems * sizeof(double)) == 0,
                  "respecialized output is bit-identical to the fresh build");
            free(oa);
            free(ob);
        }
    }
    free_graph_inputs(&A);
    free_graph_inputs(&B);
    destroy_built(&A);
    destroy_built(&B);
}

/* Per-shape plan cache: hits, eviction, and a static execution driven by a
 * cached plan that must match a fresh build. */
static void audit_shape_cache(void) {
    built_t a, b, cc;
    if (scen_attention(&a, 0, 5) != 0 || scen_attention(&b, 0, 7) != 0 || scen_attention(&cc, 0, 3) != 0) {
        check(0, "shape-cache scenarios build");
        destroy_built(&a); destroy_built(&b); destroy_built(&cc);
        return;
    }
    lancius_schedule* sched = lancius_ir_schedule(a.g);
    check(sched != NULL, "shape-cache schedule builds");
    lancius_shape_cache* cache = sched ? lancius_shape_cache_create(a.g, sched, 2) : NULL;
    check(cache != NULL, "shape cache creates");
    if (cache) {
        const size_t* sb[8];
        const size_t* sc[8];
        uint8_t nb[8], nc[8];
        for (size_t i = 0; i < b.n_inputs; i++) { nb[i] = b.inputs[i]->ndim; sb[i] = b.inputs[i]->shape; }
        for (size_t i = 0; i < cc.n_inputs; i++) { nc[i] = cc.inputs[i]->ndim; sc[i] = cc.inputs[i]->shape; }

        lancius_memory_plan* p1 = lancius_shape_cache_get(cache, sb, nb, b.n_inputs);
        check(p1 != NULL, "plan for the first shape");
        check(lancius_shape_cache_get(cache, sb, nb, b.n_inputs) == p1, "same shape is a cache hit");
        lancius_memory_plan* ref = lancius_build_memory_plan(sched, a.g);
        check(ref && p1 && ref->peak_memory == p1->peak_memory, "cached plan peak matches a fresh plan");
        if (ref) lancius_memory_plan_destroy(ref);

        lancius_memory_plan* p2 = lancius_shape_cache_get(cache, sc, nc, cc.n_inputs);
        check(p2 != NULL && p2 != p1, "a different shape gets a different plan");
        check(lancius_shape_cache_get(cache, sb, nb, b.n_inputs) == p1, "a recent entry survives");
        check(lancius_shape_cache_hits(cache) == 2 && lancius_shape_cache_misses(cache) == 2,
              "hit/miss counters");

        /* Static execution at S=7 with the cached plan must equal a fresh
         * build executed through the arena. */
        size_t peak = p1->peak_memory;
        void* pool = peak ? aligned_alloc(32, (peak + 31) & ~(size_t)31) : NULL;
        check(peak > 0 && pool != NULL, "static pool allocates");
        if (pool) {
            if (fill_graph_inputs(&a) == 0) {
                lancius_schedule_attach_pool(sched, pool, p1);
                for (uint32_t w = 0; w < sched->wave_count; w++)
                    for (uint32_t i = 0; i < sched->waves[w].node_count; i++) {
                        lancius_node* n = sched->waves[w].nodes[i];
                        if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) { n->runtime_data = NULL; n->runtime_data_f32 = NULL; }
                    }
                lancius_clear_error();
                lancius_schedule_execute_static(sched, pool);
                check(lancius_get_error() == LANCIUS_ERROR_OK, "static execution with the cached plan runs");
                lancius_schedule_attach_pool(sched, NULL, NULL);
                if (fill_graph_inputs(&b) == 0) {
                    lancius_schedule* sb2 = lancius_ir_schedule(b.g);
                    lancius_arena* ab = lancius_arena_create(32 * 1024 * 1024);
                    if (sb2 && ab) {
                        lancius_clear_error();
                        lancius_schedule_execute(sb2, ab);
                        size_t ne = 0;
                        (void)lancius_node_elements_checked(a.out, &ne);
                        check(lancius_get_error() == LANCIUS_ERROR_OK &&
                              a.out->runtime_data && b.out->runtime_data &&
                              memcmp(a.out->runtime_data, b.out->runtime_data, ne * sizeof(double)) == 0,
                              "static cached-plan output is bit-identical to a fresh build");
                    }
                    if (sb2) lancius_schedule_destroy(sb2);
                    if (ab) lancius_arena_destroy(ab);
                }
                free_graph_inputs(&b);
            }
            free_graph_inputs(&a);
            free(pool);
        }

        /* Eviction: capacity 2 holds {S7, S3}; a third shape drops the oldest. */
        check(lancius_shape_cache_get(cache, sb, nb, b.n_inputs) == p1, "hit before eviction");
        built_t d;
        if (scen_attention(&d, 0, 6) == 0) {
            const size_t* sd[8];
            uint8_t nd[8];
            for (size_t i = 0; i < d.n_inputs; i++) { nd[i] = d.inputs[i]->ndim; sd[i] = d.inputs[i]->shape; }
            check(lancius_shape_cache_get(cache, sd, nd, d.n_inputs) != NULL, "a third shape plans");
            size_t before = lancius_shape_cache_misses(cache);
            check(lancius_shape_cache_get(cache, sc, nc, cc.n_inputs) != NULL &&
                  lancius_shape_cache_misses(cache) == before + 1,
                  "the least recently used entry was evicted");
            destroy_built(&d);
        }
        lancius_shape_cache_destroy(cache);
    }
    if (sched) lancius_schedule_destroy(sched);
    destroy_built(&a);
    destroy_built(&b);
    destroy_built(&cc);
}

/* Named symbolic dims rebound through propagation, with rollback. */
static void audit_symbols(void) {
    built_t A, C;
    if (scen_attention(&A, 0, 5) != 0 || scen_attention(&C, 0, 7) != 0) {
        check(0, "symbol scenarios build");
        destroy_built(&A); destroy_built(&C);
        return;
    }
    /* scen_attention inputs: q, k, v, mask, gamma */
    check(lancius_graph_declare_symbol(A.g, 0, 0, "S", 5) == 0, "declare S on q");
    check(lancius_graph_declare_symbol(A.g, 1, 0, "S", 5) == 0, "declare S on k");
    check(lancius_graph_declare_symbol(A.g, 2, 0, "S", 5) == 0, "declare S on v");
    check(lancius_graph_declare_symbol(A.g, 3, 0, "S", 5) == 0, "declare S on mask rows");
    check(lancius_graph_declare_symbol(A.g, 3, 1, "S", 5) == 0, "declare S on mask cols");
    int found = 0;
    check(lancius_graph_symbol(A.g, "S", &found) == 5 && found, "symbol value is readable");
    check(lancius_graph_set_symbol(A.g, "S", 7) == 0, "symbol rebinds to 7");
    {
        int same = (A.g->node_count == C.g->node_count);
        for (uint32_t i = 0; same && i < A.g->node_count; i++) {
            lancius_node* na = A.g->nodes[i];
            lancius_node* nc = C.g->nodes[i];
            if (na->op != nc->op || na->ndim != nc->ndim) same = 0;
            else for (uint8_t d = 0; d < 4; d++) if (na->shape[d] != nc->shape[d]) same = 0;
        }
        check(same, "rebinding the symbol equals a fresh build at the new value");
    }
    lancius_clear_error();
    check(lancius_graph_set_symbol(A.g, "nope", 3) != 0, "unknown symbol is rejected");
    destroy_built(&A);
    destroy_built(&C);

    /* Rollback: R is declared on X only, so R=10 breaks the CE pairing. */
    built_t E;
    if (scen_ce(&E, 6, 0) == 0) {
        check(lancius_graph_declare_symbol(E.g, 0, 0, "R", 6) == 0, "declare R on the CE logits");
        lancius_clear_error();
        check(lancius_graph_set_symbol(E.g, "R", 10) != 0, "an inconsistent value is rejected");
        int f2 = 0;
        check(lancius_graph_symbol(E.g, "R", &f2) == 6 && f2, "the symbol value rolls back");
        check(E.g->nodes[0]->shape[0] == 6, "the input shape rolls back");
        /* Once the target ids track R too, the larger value is consistent. */
        check(lancius_graph_declare_symbol(E.g, 2, 0, "R", 6) == 0, "declare R on the CE ids");
        check(lancius_graph_set_symbol(E.g, "R", 8) == 0, "a consistent value applies");
        check(E.g->nodes[0]->shape[0] == 8 && E.g->nodes[2]->shape[0] == 8,
              "both declared inputs follow the symbol");
        destroy_built(&E);
    } else {
        check(0, "rollback scenario builds");
    }
}

int main(void) {
    printf("================================================================\n");
    printf("  Lancius dynamic-shape audit\n");
    printf("================================================================\n");

    audit_scenario("attention S shrink", scen_attention, 0, 5, 0, 3);
    audit_scenario("attention S grow", scen_attention, 0, 3, 0, 7);
    audit_scenario("mix S grow", scen_mix, 3, 4, 3, 9);
    audit_scenario("mix batch shrink", scen_mix, 6, 5, 2, 5);
    audit_scenario("ce rows grow", scen_ce, 6, 0, 10, 0);
    audit_scenario("lm head S grow", scen_lm_head, 2, 3, 2, 6);
    audit_scenario("lm head B shrink", scen_lm_head, 4, 5, 1, 5);
    audit_scenario("conv/pool HW grow", scen_conv, 0, 6, 0, 9);
    audit_train_respecialize();
    audit_shape_cache();
    audit_symbols();

    /* Literal-attribute rejection: a reshape spec pinned to the old size. */
    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* x = lancius_input(g, 3, 4);
        lancius_node* r = x ? lancius_reshape(g, x, 2, 12, 1, 1, 1) : NULL;
        check(r != NULL, "reshape graph builds");
        if (r) {
            size_t ns[2] = {3, 5};
            check(lancius_node_set_input_shape(x, 2, ns) == 0, "reshape input respecializes");
            lancius_clear_error();
            check(lancius_graph_propagate_shapes(g) != 0, "incompatible reshape is rejected");
            check(lancius_get_error() == LANCIUS_ERROR_RESHAPE_MISMATCH,
                  "reshape mismatch error is RESHAPE_MISMATCH");
        }
        lancius_graph_destroy(g);
    }

    /* Inferred reshape: one sentinel, divisibility, and spec survival. */
    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* x = lancius_input(g, 2, 6);
        lancius_node* r = x ? lancius_reshape_infer(g, x, 3, 2, 0, 3, 1) : NULL;
        check(r != NULL && r->ndim == 3 && r->shape[0] == 2 && r->shape[1] == 2 && r->shape[2] == 3,
              "reshape_infer computes the sentinel dim (12 -> [2,2,3])");
        check(r && r->axes[0] == 2 && r->axes[1] == 0 && r->axes[2] == 3,
              "reshape_infer keeps the sentinel spec");
        lancius_clear_error();
        check(lancius_reshape_infer(g, x, 2, 0, 0, 1, 1) == NULL, "two sentinels are rejected");
        check(lancius_get_error() == LANCIUS_ERROR_INVALID_SHAPE, "two-sentinel error is INVALID_SHAPE");
        lancius_clear_error();
        check(lancius_reshape_infer(g, x, 2, 5, 0, 1, 1) == NULL, "non-divisible sentinel is rejected");
        check(lancius_get_error() == LANCIUS_ERROR_RESHAPE_MISMATCH, "non-divisible error is RESHAPE_MISMATCH");
        lancius_graph_destroy(g);
    }

    /* The inferred spec survives v2 save/load: the loaded graph can still
     * respecialize. */
    {
        const char* path = "/tmp/audit_dynshape_roundtrip.lancius";
        lancius_graph* g = lancius_graph_create();
        lancius_node* x = lancius_input_3d(g, 2, 3, 4);
        lancius_node* r = x ? lancius_reshape_infer(g, x, 2, 0, 4, 1, 1) : NULL;
        check(r != NULL && lancius_graph_save_v2(g, path) == 0, "dynamic graph saves");
        lancius_graph* lg = lancius_graph_load_v2(path);
        check(lg != NULL, "dynamic graph loads");
        if (lg) {
            lancius_node* lx = NULL;
            for (uint32_t i = 0; i < lg->node_count; i++)
                if (lg->nodes[i]->op == LANCIUS_OP_INPUT && lg->nodes[i]->ndim == 3) { lx = lg->nodes[i]; break; }
            size_t ns[3] = {2, 5, 4};
            check(lx && lancius_node_set_input_shape(lx, 3, ns) == 0, "loaded input respecializes");
            check(lancius_graph_propagate_shapes(lg) == 0, "loaded inferred reshape re-derives");
            lancius_node* lr = NULL;
            for (uint32_t i = 0; i < lg->node_count; i++)
                if (lg->nodes[i]->op == LANCIUS_OP_RESHAPE) { lr = lg->nodes[i]; break; }
            check(lr && lr->shape[0] == 10 && lr->shape[1] == 4, "loaded sentinel gives [10,4]");
            lancius_graph_destroy(lg);
        }
        remove(path);
        lancius_graph_destroy(g);
    }

    /* Matmul inner-dim mismatch is rejected by propagation. */
    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* x = lancius_input(g, 3, 4);
        lancius_node* w = lancius_input(g, 4, 2);
        lancius_node* m = (x && w) ? lancius_matmul(g, x, w) : NULL;
        check(m != NULL, "matmul graph builds");
        if (m) {
            size_t ns[2] = {3, 5};
            check(lancius_node_set_input_shape(x, 2, ns) == 0, "matmul input respecializes");
            lancius_clear_error();
            check(lancius_graph_propagate_shapes(g) != 0, "matmul inner mismatch is rejected");
            check(lancius_get_error() == LANCIUS_ERROR_SHAPE_MISMATCH,
                  "matmul mismatch error is SHAPE_MISMATCH");
        }
        lancius_graph_destroy(g);
    }

    /* Unsupported op (a backward artifact) fails loud. */
    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* a = lancius_input(g, 2, 2);
        lancius_node* b = a ? lancius_relu(g, a) : NULL;
        lancius_node* c = (b && a) ? lancius_relu_bwd(g, b, a) : NULL;
        check(c != NULL, "backward-op graph builds");
        if (c) {
            lancius_clear_error();
            check(lancius_graph_propagate_shapes(g) != 0, "backward artifacts are rejected");
            check(lancius_get_error() == LANCIUS_ERROR_UNSUPPORTED_OP,
                  "backward artifact error is UNSUPPORTED_OP");
        }
        lancius_graph_destroy(g);
    }

    /* Input-shape setter contracts. */
    {
        lancius_graph* g = lancius_graph_create();
        lancius_node* x = lancius_input(g, 2, 3);
        lancius_node* y = x ? lancius_relu(g, x) : NULL;
        size_t bad[1] = {0};
        check(lancius_node_set_input_shape(x, 2, (size_t[]){4, 2}) == 0, "setter accepts a new shape");
        check(x->shape[0] == 4 && x->shape[1] == 2, "setter wrote the shape");
        lancius_clear_error();
        check(lancius_node_set_input_shape(x, 2, bad) != 0, "setter rejects a zero dim");
        check(lancius_get_error() == LANCIUS_ERROR_INVALID_SHAPE, "zero dim error is INVALID_SHAPE");
        lancius_clear_error();
        check(lancius_node_set_input_shape(x, 5, (size_t[]){1, 1, 1, 1, 1}) != 0, "setter rejects rank 5");
        check(lancius_get_error() == LANCIUS_ERROR_INVALID_RANK, "rank 5 error is INVALID_RANK");
        lancius_clear_error();
        check(y && lancius_node_set_input_shape(y, 1, (size_t[]){1}) != 0, "setter rejects non-input");
        check(lancius_get_error() == LANCIUS_ERROR_GRAPH_INVALID, "non-input error is GRAPH_INVALID");
        lancius_graph_destroy(g);
    }

    printf("================================================================\n");
    printf("  DYNAMIC SHAPE AUDIT COMPLETE: %d checks, %d failures\n", g_checks, g_fails);
    printf("================================================================\n");
    return g_fails == 0 ? 0 : 1;
}
