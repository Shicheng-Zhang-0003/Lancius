#include "lancius/lancius_ir.h"
#include "lancius/lancius_error.h"
#include "lancius/lancius_checked.h"

#include <string.h>
#include <stdint.h>

/*
 * Dynamic-shape propagation.
 *
 * Given freshly assigned INPUT shapes, every node's shape is re-derived from
 * its inputs in topological (insertion) order, using the same rules the
 * builders apply. Ops with literal shape attributes (BROADCAST target,
 * SLICE length, RESHAPE spec in axes[]) keep their attribute and are only
 * accepted if it remains compatible with the new input.
 *
 * The switch covers the forward op set used by training/eval graphs. Ops
 * without a rule (and every *_BWD artifact -- rebuild autodiff per shape
 * instead) fail loud with UNSUPPORTED_OP.
 */

static int checked_prod(const size_t* s, uint8_t nd, size_t* out) {
    size_t p = 1;
    for (uint8_t i = 0; i < nd; i++) {
        if (s[i] == 0 || p > SIZE_MAX / s[i]) return -1;
        p *= s[i];
    }
    *out = p;
    return 0;
}

static void set_shape(lancius_node* n, uint8_t nd, const size_t* s) {
    n->ndim = nd;
    for (uint8_t i = 0; i < 4; i++) n->shape[i] = i < nd ? s[i] : 0;
}

static int same_as_input(lancius_node* n, const lancius_node* in) {
    if (!in) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    set_shape(n, in->ndim, in->shape);
    return 0;
}

/* NumPy trailing-rank broadcast of two shapes. */
static int broadcast_pair(lancius_node* n, const lancius_node* a, const lancius_node* b) {
    if (!a || !b) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    uint8_t nd = a->ndim > b->ndim ? a->ndim : b->ndim;
    if (nd > 4) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
    size_t out[4] = {1, 1, 1, 1};
    for (uint8_t i = 0; i < nd; i++) {
        size_t da = (i + a->ndim >= nd) ? a->shape[i - (nd - a->ndim)] : 1;
        size_t db = (i + b->ndim >= nd) ? b->shape[i - (nd - b->ndim)] : 1;
        if (da != db && da != 1 && db != 1) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
        out[i] = da > db ? da : db;
    }
    set_shape(n, nd, out);
    return 0;
}

static int infer_node(lancius_node* n) {
    if (!n) return -1;
    if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST || n->op == LANCIUS_OP_NOP) return 0;
    const lancius_node* in0 = (n->input_count > 0 && n->inputs) ? n->inputs[0] : NULL;
    const lancius_node* in1 = (n->input_count > 1 && n->inputs) ? n->inputs[1] : NULL;
    const lancius_node* in2 = (n->input_count > 2 && n->inputs) ? n->inputs[2] : NULL;

    switch (n->op) {
        /* elementwise, same shape as input 0 */
        case LANCIUS_OP_RELU: case LANCIUS_OP_GELU: case LANCIUS_OP_EXP:
        case LANCIUS_OP_LOG: case LANCIUS_OP_SIGMOID: case LANCIUS_OP_TANH:
        case LANCIUS_OP_SOFTMAX: case LANCIUS_OP_DROPOUT: case LANCIUS_OP_ROPE:
        case LANCIUS_OP_LOG_SOFTMAX:
            return same_as_input(n, in0);

        case LANCIUS_OP_ADD: case LANCIUS_OP_SUB: case LANCIUS_OP_MUL:
            return broadcast_pair(n, in0, in1);

        case LANCIUS_OP_DIV:
            if (!in0 || !in1 || in0->ndim != in1->ndim) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
            for (uint8_t i = 0; i < in0->ndim; i++)
                if (in0->shape[i] != in1->shape[i]) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
            return same_as_input(n, in0);

        case LANCIUS_OP_MATMUL: {
            if (!in0 || !in1 || in0->ndim != 2 || in1->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
            if (in0->shape[1] != in1->shape[0]) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
            size_t s[2] = {in0->shape[0], in1->shape[1]};
            set_shape(n, 2, s);
            return 0;
        }

        case LANCIUS_OP_MATMUL_BATCHED: {
            if (!in0 || !in1 || in0->ndim != 3 || in1->ndim != 3) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
            if (in0->shape[0] != in1->shape[0] || in0->shape[2] != in1->shape[1]) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
            size_t s[3] = {in0->shape[0], in0->shape[1], in1->shape[2]};
            set_shape(n, 3, s);
            return 0;
        }

        case LANCIUS_OP_TRANSPOSE: {
            if (!in0 || in0->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
            size_t s[2] = {in0->shape[1], in0->shape[0]};
            set_shape(n, 2, s);
            return 0;
        }

        case LANCIUS_OP_TRANSPOSE_BATCHED: {
            if (!in0 || in0->ndim != 3) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
            size_t s[3] = {in0->shape[0], in0->shape[2], in0->shape[1]};
            set_shape(n, 3, s);
            return 0;
        }

        case LANCIUS_OP_PERMUTE: {
            if (!in0 || in0->ndim != 4) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
            for (int i = 0; i < 4; i++) if (n->axes[i] >= 4) { lancius_set_error(LANCIUS_ERROR_INVALID_PERMUTATION); return -1; }
            size_t s[4];
            for (int i = 0; i < 4; i++) s[i] = in0->shape[n->axes[i]];
            set_shape(n, 4, s);
            return 0;
        }

        case LANCIUS_OP_SUM:
            if (!in0) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
            n->ndim = 2;
            n->shape[0] = 1;
            n->shape[1] = 1;
            n->shape[2] = n->shape[3] = 0;
            return 0;

        case LANCIUS_OP_SUM_AXIS0:
        case LANCIUS_OP_SUM_AXIS1: {
            if (!in0 || in0->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
            size_t s[2] = {n->op == LANCIUS_OP_SUM_AXIS0 ? 1 : in0->shape[0],
                           n->op == LANCIUS_OP_SUM_AXIS0 ? in0->shape[1] : 1};
            set_shape(n, 2, s);
            return 0;
        }

        case LANCIUS_OP_SUM_AXIS_ND: {
            if (!in0) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
            if (n->axes[0] >= in0->ndim) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
            size_t s[4];
            for (uint8_t i = 0; i < in0->ndim; i++) s[i] = in0->shape[i];
            s[n->axes[0]] = 1;
            set_shape(n, in0->ndim, s);
            return 0;
        }

        case LANCIUS_OP_BROADCAST: {
            /* The target is a literal attribute: keep it, but it must still
             * accept the input (trailing-rank, dims equal or 1). */
            if (!in0) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
            if (in0->ndim > 2 && !(in0->ndim == n->ndim)) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
            uint8_t nd = n->ndim;
            size_t out[4];
            for (uint8_t i = 0; i < nd; i++) out[i] = n->shape[i];
            for (uint8_t i = 0; i < nd; i++) {
                size_t di = (i + in0->ndim >= nd) ? in0->shape[i - (nd - in0->ndim)] : 1;
                if (di != out[i] && di != 1) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
            }
            set_shape(n, nd, out);
            return 0;
        }

        case LANCIUS_OP_RESHAPE: {
            if (!in0) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
            size_t in_elems = 0;
            if (!lancius_node_elements_checked(in0, &in_elems)) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
            size_t spec[4] = {1, 1, 1, 1};
            int zeros = 0, zero_at = -1;
            size_t known = 1;
            for (uint8_t i = 0; i < n->ndim; i++) {
                spec[i] = n->axes[i];
                if (spec[i] == 0) { zeros++; zero_at = i; continue; }
                if (known > SIZE_MAX / spec[i]) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
                known *= spec[i];
            }
            if (zeros > 1 || known == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
            if (zeros == 1) {
                if (in_elems % known != 0) { lancius_set_error(LANCIUS_ERROR_RESHAPE_MISMATCH); return -1; }
                spec[zero_at] = in_elems / known;
                if (spec[zero_at] == 0) { lancius_set_error(LANCIUS_ERROR_RESHAPE_MISMATCH); return -1; }
            } else if (known != in_elems) {
                lancius_set_error(LANCIUS_ERROR_RESHAPE_MISMATCH);
                return -1;
            }
            set_shape(n, n->ndim, spec);
            return 0;
        }

        case LANCIUS_OP_CONV2D:
        case LANCIUS_OP_CONV2D_RELU_FUSED: {
            if (!in0 || !in1 || in0->ndim != 4 || in1->ndim != 4) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
            size_t N = in0->shape[0], Ci = in0->shape[1], H = in0->shape[2], W = in0->shape[3];
            size_t Co = in1->shape[0], Kh = in1->shape[2], Kw = in1->shape[3];
            size_t stride = n->stride, pad = n->pad;
            if (in1->shape[1] != Ci || stride == 0 || Kh == 0 || Kw == 0) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
            if (pad > (SIZE_MAX - H) / 2 || pad > (SIZE_MAX - W) / 2 ||
                H + 2 * pad < Kh || W + 2 * pad < Kw) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
            size_t Ho = (H + 2 * pad - Kh) / stride + 1;
            size_t Wo = (W + 2 * pad - Kw) / stride + 1;
            size_t sh[4] = {N, Co, Ho, Wo};
            set_shape(n, 4, sh);
            return 0;
        }

        case LANCIUS_OP_MAXPOOL2D: {
            if (!in0 || in0->ndim != 4) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
            size_t N = in0->shape[0], C = in0->shape[1], H = in0->shape[2], W = in0->shape[3];
            size_t kernel = n->kernel_h, stride = n->stride;
            if (kernel == 0 || stride == 0 || H < kernel || W < kernel) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
            size_t sh[4] = {N, C, (H - kernel) / stride + 1, (W - kernel) / stride + 1};
            set_shape(n, 4, sh);
            return 0;
        }

        case LANCIUS_OP_SLICE: {
            if (!in0) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
            uint32_t axis = n->axes[0], start = n->axes[1], len = n->axes[2];
            if (axis >= in0->ndim || len == 0 || start > in0->shape[axis] || len > in0->shape[axis] - start) {
                lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH);
                return -1;
            }
            size_t s[4];
            for (uint8_t i = 0; i < in0->ndim; i++) s[i] = in0->shape[i];
            s[axis] = len;
            set_shape(n, in0->ndim, s);
            return 0;
        }

        case LANCIUS_OP_CONCAT: {
            if (!in0 || n->input_count == 0 || n->axes[0] >= in0->ndim) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
            uint32_t axis = n->axes[0];
            size_t s[4];
            for (uint8_t i = 0; i < in0->ndim; i++) s[i] = in0->shape[i];
            s[axis] = 0;
            for (uint32_t j = 0; j < n->input_count; j++) {
                const lancius_node* in = n->inputs ? n->inputs[j] : NULL;
                if (!in || in->ndim != in0->ndim) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
                for (uint8_t i = 0; i < in0->ndim; i++)
                    if (i != axis && in->shape[i] != in0->shape[i]) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
                if (s[axis] > SIZE_MAX - in->shape[axis]) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return -1; }
                s[axis] += in->shape[axis];
            }
            set_shape(n, in0->ndim, s);
            return 0;
        }

        case LANCIUS_OP_EMBEDDING: {
            if (!in0 || !in1 || in0->ndim != 2 || in1->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
            size_t s[3] = {in0->shape[0], in0->shape[1], in1->shape[1]};
            set_shape(n, 3, s);
            return 0;
        }

        case LANCIUS_OP_LAYERNORM:
        case LANCIUS_OP_RMSNORM: {
            /* The builder's rule: the input's element count must divide
             * evenly by the gamma (and beta) element count. */
            if (!in0 || !in1 || (n->op == LANCIUS_OP_LAYERNORM && !in2)) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
            size_t total = 0, ge = 0, be = 0;
            if (!lancius_node_elements_checked(in0, &total) || !lancius_node_elements_checked(in1, &ge) ||
                ge == 0 || total % ge != 0) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
            if (n->op == LANCIUS_OP_LAYERNORM) {
                if (!lancius_node_elements_checked(in2, &be) || be != ge) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
            }
            return same_as_input(n, in0);
        }

        case LANCIUS_OP_SWIGLU: {
            if (!in0 || !in1 || in0->ndim != in1->ndim) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
            for (uint8_t i = 0; i < in0->ndim; i++)
                if (in0->shape[i] != in1->shape[i]) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
            return same_as_input(n, in0);
        }

        case LANCIUS_OP_ATTENTION: {
            if (!in0 || !in1 || !in2) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
            if (in0->ndim != 3 || in1->ndim != 3 || in2->ndim != 3) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
            if (in1->shape[0] != in0->shape[0] || in2->shape[0] != in0->shape[0] ||
                in1->shape[1] != in0->shape[1] || in2->shape[1] != in0->shape[1] ||
                in1->shape[2] != in0->shape[2] || in2->shape[2] != in0->shape[2]) {
                lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH);
                return -1;
            }
            if (n->input_count >= 4) {
                const lancius_node* m = n->inputs ? n->inputs[3] : NULL;
                if (!m || m->ndim != 2 || m->shape[0] != in0->shape[0] || m->shape[1] != in0->shape[0]) {
                    lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH);
                    return -1;
                }
            }
            return same_as_input(n, in0);
        }

        case LANCIUS_OP_GQA: {
            if (!in0 || !in1 || !in2) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
            if (in0->ndim != 3 || in1->ndim != 3 || in2->ndim != 3) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
            if (in0->shape[0] != in1->shape[0] || in0->shape[0] != in2->shape[0] ||
                in1->shape[1] != n->kernel_w || in2->shape[1] != n->kernel_w ||
                in0->shape[1] != n->kernel_h ||
                in0->shape[2] != in1->shape[2] || in0->shape[2] != in2->shape[2]) {
                lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH);
                return -1;
            }
            return same_as_input(n, in0);
        }

        case LANCIUS_OP_WHERE: {
            if (!in0 || !in1 || !in2) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
            if (in0->ndim != in1->ndim || in0->ndim != in2->ndim) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
            for (uint8_t i = 0; i < in0->ndim; i++)
                if (in0->shape[i] != in1->shape[i] || in0->shape[i] != in2->shape[i]) {
                    lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1;
                }
            return same_as_input(n, in0);
        }

        case LANCIUS_OP_MSE: {
            if (!in0 || !in1 || in0->ndim != in1->ndim) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
            for (uint8_t i = 0; i < in0->ndim; i++)
                if (in0->shape[i] != in1->shape[i]) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
            n->ndim = 2;
            n->shape[0] = 1;
            n->shape[1] = 1;
            n->shape[2] = n->shape[3] = 0;
            return 0;
        }

        case LANCIUS_OP_CE_TOKENS:
        case LANCIUS_OP_CE_TOKENS_ROWS: {
            if (!in0 || !in1 || in0->ndim != 2 || in1->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
            if (in1->shape[0] != in0->shape[0] || in1->shape[1] != 1) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
            n->ndim = 2;
            n->shape[0] = n->op == LANCIUS_OP_CE_TOKENS_ROWS ? in0->shape[0] : 1;
            n->shape[1] = 1;
            n->shape[2] = n->shape[3] = 0;
            return 0;
        }

        case LANCIUS_OP_CROSS_ENTROPY: {
            if (!in0 || !in1 || in0->ndim != 2 || in1->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
            if (in0->shape[0] != in1->shape[0] || in0->shape[1] != in1->shape[1]) { lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1; }
            n->ndim = 2;
            n->shape[0] = 1;
            n->shape[1] = 1;
            n->shape[2] = n->shape[3] = 0;
            return 0;
        }

        case LANCIUS_OP_LINEAR_TANH:
        case LANCIUS_OP_LINEAR_GELU: {
            if (!in0 || !in1 || !in2 || in0->ndim != 2 || in1->ndim != 2 || in2->ndim != 2) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
            if (in0->shape[1] != in1->shape[0] || in2->shape[0] != 1 || in2->shape[1] != in1->shape[1]) {
                lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH); return -1;
            }
            size_t s[2] = {in0->shape[0], in1->shape[1]};
            set_shape(n, 2, s);
            return 0;
        }

        case LANCIUS_OP_FLATTEN: {
            if (!in0 || in0->ndim != 4) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
            size_t flat_dims[3] = {in0->shape[1], in0->shape[2], in0->shape[3]};
            size_t flat = 0;
            if (!lancius_checked_product_shape(flat_dims, 3, &flat)) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
            size_t s[2] = {in0->shape[0], flat};
            set_shape(n, 2, s);
            return 0;
        }

        default:
            lancius_set_error(LANCIUS_ERROR_UNSUPPORTED_OP);
            return -1;
    }
}

int lancius_node_set_input_shape(lancius_node* n, uint8_t ndim, const size_t* shape) {
    if (!n || !shape) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (n->op != LANCIUS_OP_INPUT) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); return -1; }
    if (ndim == 0 || ndim > 4) { lancius_set_error(LANCIUS_ERROR_INVALID_RANK); return -1; }
    size_t elems = 0;
    if (checked_prod(shape, ndim, &elems) != 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    if (elems > LANCIUS_MAX_TENSOR_ELEMS) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
    set_shape(n, ndim, shape);
    return 0;
}

int lancius_graph_propagate_shapes(lancius_graph* g) {
    if (!g) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    for (uint32_t i = 0; i < g->node_count; i++) {
        lancius_node* n = g->nodes[i];
        if (!n) continue;
        if (infer_node(n) != 0) return -1;
        size_t elems = 0;
        if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST &&
            !lancius_node_elements_checked(n, &elems)) {
            lancius_set_error(LANCIUS_ERROR_LIMIT);
            return -1;
        }
    }
    return 0;
}

/* ---------------- symbolic dimensions ---------------- */

#define SYM_MAX 64
#define SYM_AXES_MAX 256

typedef struct {
    char name[32];
    size_t value;
} sym_entry;

typedef struct {
    size_t input_index;
    uint8_t axis;
    size_t sym;
} sym_axis;

struct lancius_shape_spec {
    sym_entry syms[SYM_MAX];
    size_t nsyms;
    sym_axis axes[SYM_AXES_MAX];
    size_t naxes;
};

static lancius_node* input_by_index(lancius_graph* g, size_t index) {
    size_t at = 0;
    for (uint32_t i = 0; i < g->node_count; i++) {
        lancius_node* n = g->nodes[i];
        if (!n || n->op != LANCIUS_OP_INPUT) continue;
        if (at == index) return n;
        at++;
    }
    return NULL;
}

int lancius_graph_declare_symbol(lancius_graph* g, size_t input_index, uint8_t axis,
                                 const char* name, size_t nominal) {
    if (!g || !name) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (nominal == 0 || strlen(name) >= 32) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    lancius_node* in = input_by_index(g, input_index);
    if (!in || axis >= in->ndim) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    if (!g->shape_spec) {
        g->shape_spec = (struct lancius_shape_spec*)calloc(1, sizeof(struct lancius_shape_spec));
        if (!g->shape_spec) { lancius_set_error(LANCIUS_ERROR_OOM); return -1; }
    }
    struct lancius_shape_spec* spec = g->shape_spec;

    size_t sym = spec->nsyms;
    for (size_t i = 0; i < spec->nsyms; i++)
        if (strcmp(spec->syms[i].name, name) == 0) { sym = i; break; }
    if (sym == spec->nsyms) {
        if (spec->nsyms == SYM_MAX) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
        snprintf(spec->syms[sym].name, sizeof(spec->syms[sym].name), "%s", name);
        spec->syms[sym].value = nominal;
        spec->nsyms++;
    }

    size_t ax = spec->naxes;
    for (size_t i = 0; i < spec->naxes; i++)
        if (spec->axes[i].input_index == input_index && spec->axes[i].axis == axis) { ax = i; break; }
    if (ax == spec->naxes) {
        if (spec->naxes == SYM_AXES_MAX) { lancius_set_error(LANCIUS_ERROR_LIMIT); return -1; }
        spec->naxes++;
    }
    spec->axes[ax].input_index = input_index;
    spec->axes[ax].axis = axis;
    spec->axes[ax].sym = sym;

    in->shape[axis] = spec->syms[sym].value;
    return lancius_graph_propagate_shapes(g);
}

size_t lancius_graph_symbol(const lancius_graph* g, const char* name, int* found) {
    if (found) *found = 0;
    if (!g || !name || !g->shape_spec) return 0;
    const struct lancius_shape_spec* spec = g->shape_spec;
    for (size_t i = 0; i < spec->nsyms; i++)
        if (strcmp(spec->syms[i].name, name) == 0) {
            if (found) *found = 1;
            return spec->syms[i].value;
        }
    return 0;
}

int lancius_graph_set_symbol(lancius_graph* g, const char* name, size_t value) {
    if (!g || !name) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return -1; }
    if (value == 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return -1; }
    if (!g->shape_spec) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }
    struct lancius_shape_spec* spec = g->shape_spec;
    size_t sym = spec->nsyms;
    for (size_t i = 0; i < spec->nsyms; i++)
        if (strcmp(spec->syms[i].name, name) == 0) { sym = i; break; }
    if (sym == spec->nsyms) { lancius_set_error(LANCIUS_ERROR_INVALID_MODEL); return -1; }

    size_t old = spec->syms[sym].value;
    if (old == value) return 0;
    spec->syms[sym].value = value;
    for (size_t i = 0; i < spec->naxes; i++) {
        if (spec->axes[i].sym != sym) continue;
        lancius_node* in = input_by_index(g, spec->axes[i].input_index);
        if (in) in->shape[spec->axes[i].axis] = value;
    }
    if (lancius_graph_propagate_shapes(g) != 0) {
        /* Roll back so the graph stays consistent. */
        spec->syms[sym].value = old;
        for (size_t i = 0; i < spec->naxes; i++) {
            if (spec->axes[i].sym != sym) continue;
            lancius_node* in = input_by_index(g, spec->axes[i].input_index);
            if (in) in->shape[spec->axes[i].axis] = old;
        }
        lancius_clear_error();
        lancius_graph_propagate_shapes(g);
        lancius_set_error(LANCIUS_ERROR_SHAPE_MISMATCH);
        return -1;
    }
    return 0;
}

void lancius_shape_spec_destroy(struct lancius_shape_spec* spec) {
    free(spec);
}
