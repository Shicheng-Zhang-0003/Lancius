#include "lancius/lancius_ir.h"
#include "lancius/lancius_error.h"
#include <string.h>
#include "lancius/lancius_arena.h"

static int count_consumers(lancius_graph* g, const lancius_node* target) {
    int count = 0;
    uint32_t i, j;
    if (!g || !g->nodes || !target) return 0;
    for (i = 0; i < g->node_count; i++) {
        lancius_node* n = g->nodes[i];
        if (!n || !n->inputs) continue;
        for (j = 0; j < n->input_count; j++) {
            if (n->inputs[j] == target) count++;
        }
    }
    return count;
}


static lancius_node* resolve_node(lancius_graph* g, const lancius_node* target) {
    if (!g || !target) return NULL;
    for (uint32_t k = 0; k < g->node_count; k++)
        if (g->nodes[k] == target) return g->nodes[k];
    return NULL;
}

void lancius_optimize_fusion(lancius_graph* g) {
    if (!g || !g->nodes) return;
    for (int i = (int)g->node_count - 1; i >= 0; i--) {
        lancius_node* n = g->nodes[i];
        if (!n) continue;
        if (n->op == LANCIUS_OP_RELU && n->input_count > 0 && n->inputs && n->inputs[0] && n->inputs[0]->op == LANCIUS_OP_CONV2D) {
            /* v12R1 fix: n->inputs is const-qualified — do not cast away const.
             * Fusion mutates the conv node, so resolve the non-const handle
             * through the graph's node array. */
            lancius_node* conv = NULL;
            for (uint32_t k = 0; k < g->node_count; k++) {
                if (g->nodes[k] == n->inputs[0]) { conv = g->nodes[k]; break; }
            }
            if (!conv) continue;
            /* Despot truth: stolen inputs array must hold 2 entries (was: OOB
             * read when conv had <2 inputs). */
            if (!conv->inputs || conv->input_count != 2 || !conv->inputs[0] || !conv->inputs[1]) continue;
            if (conv->ndim != 4 || n->ndim != 4) continue;
            /* Despot V6 truth: shapes must match (was silent overwrite). */
            if (memcmp(conv->shape, n->shape, 4 * sizeof(size_t)) != 0) continue;
            if (count_consumers(g, conv) == 1) {
                n->op = LANCIUS_OP_CONV2D_RELU_FUSED;
                // V10S FIX: Steal the Conv2D's inputs array directly to avoid arena OOB write!
                n->inputs = conv->inputs;
                n->input_count = 2;
                n->kernel_h = conv->kernel_h;
                n->kernel_w = conv->kernel_w;
                n->stride = conv->stride;
                n->pad = conv->pad;
                for(int d=0; d<4; d++) n->shape[d] = conv->shape[d];
                n->ndim = 4;
                conv->op = LANCIUS_OP_NOP;
                conv->input_count = 0;
                conv->inputs = NULL;
            }
        }
    }
    /* Linear+bias+activation fusion: MATMUL -> ADD(bias) -> TANH|GELU
     * with single consumers collapses into LINEAR_TANH/LINEAR_GELU.
     * Autodiff decomposes the fused op back to primitives in the
     * training clone, so gradients are unaffected. */
    for (int i = (int)g->node_count - 1; i >= 0; i--) {
        lancius_node* n = g->nodes[i];
        if (!n || (n->op != LANCIUS_OP_TANH && n->op != LANCIUS_OP_GELU)) continue;
        if (!n->inputs || n->input_count != 1 || !n->inputs[0]) continue;
        lancius_node* add = resolve_node(g, n->inputs[0]);
        if (!add || add->op != LANCIUS_OP_ADD || add->input_count != 2) continue;
        if (add->ndim != 2 || n->ndim != 2) continue;
        lancius_node* mm = NULL;
        const lancius_node* bias = NULL;
        for (uint32_t k = 0; k < 2; k++) {
            const lancius_node* in = add->inputs[k];
            if (!in) { mm = NULL; break; }
            if (in->op == LANCIUS_OP_MATMUL) { if (mm) { mm = NULL; break; } mm = resolve_node(g, in); }
            else if (!bias) bias = in;
            else { mm = NULL; break; }
        }
        if (!mm || !bias) continue;
        if (mm->ndim != 2 || bias->ndim != 2) continue;
        if (bias->shape[0] != 1 || bias->shape[1] != mm->shape[1]) continue;
        if (n->shape[0] != mm->shape[0] || n->shape[1] != mm->shape[1]) continue;
        if (count_consumers(g, mm) != 1 || count_consumers(g, add) != 1) continue;
        lancius_node** ni = (lancius_node**)lancius_arena_alloc(g->arena, 3 * sizeof(lancius_node*), 8);
        if (!ni) continue;
        ni[0] = (lancius_node*)mm->inputs[0]; ni[1] = (lancius_node*)mm->inputs[1]; ni[2] = (lancius_node*)bias;
        n->op = (n->op == LANCIUS_OP_TANH) ? LANCIUS_OP_LINEAR_TANH : LANCIUS_OP_LINEAR_GELU;
        n->inputs = (const lancius_node**)ni;
        n->input_count = 3;
        n->kernel_h = n->kernel_w = n->stride = n->pad = 0;
        mm->op = LANCIUS_OP_NOP; mm->input_count = 0; mm->inputs = NULL;
        add->op = LANCIUS_OP_NOP; add->input_count = 0; add->inputs = NULL;
    }
    /* Despot truth: do NOT clear errors on success — a prior sticky error
     * from a failed build must not be masked by a successful optimize pass. */
}
