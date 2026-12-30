#include "lancius/lancius_scheduler.h"
#include "lancius_scheduler_internal.h"
#include "lancius/lancius_profiler.h"
#include "lancius/lancius_op_registry.h"
#include "lancius/lancius_memory_planner.h"
#include "lancius/lancius_transformer.h"
#include "lancius/lancius_vision_ops.h"
#include "lancius/lancius_kernels.h"
#include "lancius/lancius_validate.h"
#include "lancius/lancius_checked.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <stdbool.h>

static _Thread_local lancius_profiler* tls_profiler;
static _Thread_local FILE* tls_anomaly_err;
static _Thread_local uint64_t tls_profile_start;


static int plan_pool_offset(lancius_schedule* schedule, const lancius_node* n, size_t nbytes, size_t* out_off) {
    if (!schedule || !schedule->plan || !n || !out_off) return 0;
    lancius_memory_plan* plan = schedule->plan;
    if (!plan->offsets || !plan->is_pooled) return 0;
    if (n->id >= plan->max_id) return 0;
    if (!plan->is_pooled[n->id]) return 0;
    if (!schedule->static_pool) return 0;
    size_t off = plan->offsets[n->id];
    if (off > plan->peak_memory) return 0;
    if (nbytes > plan->peak_memory - off) return 0;
    *out_off = off;
    return 1;
}

static void lancius_schedule_prepare_buffers(lancius_schedule* schedule) {
    if (!schedule) return;

    /*
     * v11A2 Section 9:
     *
     * Execution must be repeatable without requiring callers to manually
     * null intermediate tensors.
     *
     * Rules:
     *   - external buffers are preserved
     *   - owned heap buffers are preserved
     *   - arena-owned buffers are invalidated before execution
     *   - pool-owned buffers are rebound when a valid plan is attached
     */
    for (uint32_t w = 0; w < schedule->wave_count; w++) {
        lancius_wave* wave = &schedule->waves[w];

        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_node* n = wave->nodes[i];
            if (!n || !n->rt) continue;

            size_t nbytes = 0;
            if (lancius_node_bytes_checked(n, &nbytes) && nbytes > 0) {
                size_t off = 0;
                if (plan_pool_offset(schedule, n, nbytes, &off)) {
                    /* Despot truth: FP32 nodes own f32 buffers (was: FP64
                     * pointer set for every dtype, confusing later checks). */
                    if (n->dtype == LANCIUS_DTYPE_FP32) {
                        n->rt->buffer = NULL;
                        n->rt->buffer_f32 = (float*)(uintptr_t)((uint8_t*)schedule->static_pool + off);
                        n->rt->f32_owner = LANCIUS_MEMORY_POOL;
                    } else {
                        n->rt->buffer = (double*)(uintptr_t)((uint8_t*)schedule->static_pool + off);
                        n->rt->buffer_owner = LANCIUS_MEMORY_POOL;
                    }
                    n->rt->offset = off;
                    n->rt->owner = LANCIUS_MEMORY_POOL;
                    continue;
                }
            } else if (schedule->plan && schedule->static_pool) {
                /* Plan attached but size invalid: do not trust pool, fall through to invalidate. */
                lancius_set_error(LANCIUS_ERROR_LIMIT);
            }

            if (n->rt->buffer_owner == LANCIUS_MEMORY_ARENA ||
                n->rt->buffer_owner == LANCIUS_MEMORY_POOL) {
                n->rt->buffer = NULL;
                n->rt->buffer_owner = LANCIUS_MEMORY_EXTERNAL;
                n->rt->offset = 0;
            }
            if (n->rt->f32_owner == LANCIUS_MEMORY_ARENA ||
                n->rt->f32_owner == LANCIUS_MEMORY_POOL) {
                n->rt->buffer_f32 = NULL;
                n->rt->f32_owner = LANCIUS_MEMORY_EXTERNAL;
                n->rt->offset = 0;
            }
            if (n->rt->bf16_owner == LANCIUS_MEMORY_ARENA) {
                n->rt->buffer_bf16 = NULL;
                n->rt->bf16_owner = LANCIUS_MEMORY_EXTERNAL;
            }
            if (n->rt->fp16_owner == LANCIUS_MEMORY_ARENA) {
                n->rt->buffer_fp16 = NULL;
                n->rt->fp16_owner = LANCIUS_MEMORY_EXTERNAL;
            }
        }
    }
}

void lancius_schedule_execute(lancius_schedule* schedule, lancius_arena* scratch) {
    if (!schedule) return;

    /* A1: mirror legacy runtime pointers into runtime state before execution */
    for (uint32_t w = 0; w < schedule->wave_count; w++) {
        lancius_wave* wave = &schedule->waves[w];
        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_runtime_sync_from_legacy(wave->nodes[i]);
        }
    }

    lancius_schedule_prepare_buffers(schedule);

    for (uint32_t w = 0; w < schedule->wave_count; w++) {
        lancius_wave* wave = &schedule->waves[w];
        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_node* n = wave->nodes[i];
            /* Despot truth: never abort on corrupt shapes on hot path. */
            size_t elements = 0;
            size_t nbytes_checked = 0;
            if (!lancius_node_elements_checked(n, &elements)) { lancius_set_error(LANCIUS_ERROR_LIMIT); continue; }
            if (!lancius_node_bytes_checked(n, &nbytes_checked)) { lancius_set_error(LANCIUS_ERROR_LIMIT); continue; }

            if (n->op == LANCIUS_OP_INPUT) continue;
            if (n->op == LANCIUS_OP_NOP) continue; // V9 Fix: Skip neutralized nodes
            if (n->op == LANCIUS_OP_CONST) {
                if(!n->rt->buffer) {
                    if (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) {
                        n->rt->buffer = (double*)(uintptr_t)((uint8_t*)schedule->static_pool + schedule->plan->offsets[n->id]);
                    } else {
                        n->rt->buffer = (double*)lancius_arena_alloc(scratch, nbytes_checked, 32); /* A3 */
                    }
                    /* A2: record buffer ownership */
                    lancius_node_set_owner(n, (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) ? LANCIUS_MEMORY_POOL : LANCIUS_MEMORY_ARENA);
                    if (!n->rt->buffer) { lancius_set_error(LANCIUS_ERROR_OOM); }
                    else for(size_t k=0; k<elements; k++) n->rt->buffer[k] = n->attr_val;
                }
                continue;
            }

            if (n->dtype == LANCIUS_DTYPE_BF16) {
                if (!n->rt->buffer_bf16) {
                    uint16_t* buf_bf = (uint16_t*)lancius_arena_alloc(scratch, nbytes_checked, 32);
                    n->rt->buffer_bf16 = buf_bf;
                    if (n->rt) { n->rt->buffer_bf16 = buf_bf; n->rt->bf16_owner = LANCIUS_MEMORY_ARENA; }
                    if (!buf_bf) { lancius_set_error(LANCIUS_ERROR_OOM); continue; }
                }
            } else if (n->dtype == LANCIUS_DTYPE_FP16) {
                if (!n->rt->buffer_fp16) {
                    uint16_t* buf_fp = (uint16_t*)lancius_arena_alloc(scratch, nbytes_checked, 32);
                    n->rt->buffer_fp16 = buf_fp;
                    if (n->rt) { n->rt->buffer_fp16 = buf_fp; n->rt->fp16_owner = LANCIUS_MEMORY_ARENA; }
                    if (!buf_fp) { lancius_set_error(LANCIUS_ERROR_OOM); continue; }
                }
            } else if (n->dtype == LANCIUS_DTYPE_FP32) {
                if (!n->rt->buffer_f32) {
                    float* buf_f32 = NULL;

                    if (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) {
                        buf_f32 = (float*)(uintptr_t)((uint8_t*)schedule->static_pool + schedule->plan->offsets[n->id]);
                    } else {
                        buf_f32 = (float*)lancius_arena_alloc(scratch, nbytes_checked, 32);
                    }

                    n->rt->buffer_f32 = buf_f32;
                    if (n->rt) n->rt->buffer_f32 = buf_f32;

                    lancius_node_set_owner(n, (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) ? LANCIUS_MEMORY_POOL : LANCIUS_MEMORY_ARENA);

                    if (!buf_f32) {
                        lancius_set_error(LANCIUS_ERROR_OOM);
                        continue;
                    }
                }
            } else if (!n->rt->buffer) {
                if (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) {
                        n->rt->buffer = (double*)(uintptr_t)((uint8_t*)schedule->static_pool + schedule->plan->offsets[n->id]);
                    } else {
                        n->rt->buffer = (double*)lancius_arena_alloc(scratch, nbytes_checked, 32); /* A3 */
                    }
                /* A2: record buffer ownership */
                lancius_node_set_owner(n, (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) ? LANCIUS_MEMORY_POOL : LANCIUS_MEMORY_ARENA);
                if (!n->rt->buffer) {
                    lancius_set_error(LANCIUS_ERROR_OOM); /* A4 OOM */
                    continue;
                }
            }

            if (tls_profiler) tls_profile_start = profile_clock_ns();
            execute_node_math(n);
            if (tls_profiler) lancius_profiler_record(tls_profiler, n->op, profile_clock_ns() - tls_profile_start);
            if (tls_anomaly_err) {
                size_t elems = 0;
                if (lancius_node_elements_checked(n, &elems)) {
                    const double* data = n->rt->buffer;
                    for (size_t e = 0; e < elems; e++) {
                        if (data && !isfinite(data[e])) {
                            fprintf(tls_anomaly_err, "anomaly: node %u (%s) element %zu = %g\n",
                                    n->id, lancius_op_name(n->op), e, data[e]);
                            lancius_set_error(LANCIUS_ERROR_NUMERICAL);
                            return;
                        }
                    }
                }
            }
        }
    }
}

typedef struct {
    lancius_node* node;
    lancius_error error;
} lancius_parallel_task;

static void execute_node_math_trampoline(void* arg) {
    lancius_parallel_task* task = (lancius_parallel_task*)arg;
    execute_node_math(task->node);
    task->error = lancius_get_error();
}

void lancius_schedule_execute_parallel(lancius_schedule* schedule, lancius_arena* scratch, lancius_pool* pool) {
    if (!schedule || !pool) return;

    /* A1: mirror legacy runtime pointers into runtime state before parallel execution */
    for (uint32_t w = 0; w < schedule->wave_count; w++) {
        lancius_wave* wave = &schedule->waves[w];
        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_runtime_sync_from_legacy(wave->nodes[i]);
        }
    }

    lancius_schedule_prepare_buffers(schedule);

    for (uint32_t w = 0; w < schedule->wave_count; w++) {
        lancius_wave* wave = &schedule->waves[w];
        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_node* n = wave->nodes[i];
            /* Despot truth: never abort on corrupt shapes on hot path. */
            size_t elements = 0;
            size_t nbytes_checked = 0;
            if (!lancius_node_elements_checked(n, &elements)) { lancius_set_error(LANCIUS_ERROR_LIMIT); continue; }
            if (!lancius_node_bytes_checked(n, &nbytes_checked)) { lancius_set_error(LANCIUS_ERROR_LIMIT); continue; }
            if (n->op == LANCIUS_OP_INPUT) continue;
            if (n->op == LANCIUS_OP_NOP) continue; // V9 Fix: Skip neutralized nodes
            if (n->op == LANCIUS_OP_CONST) {
                if(!n->rt->buffer) {
                    if (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) {
                        n->rt->buffer = (double*)(uintptr_t)((uint8_t*)schedule->static_pool + schedule->plan->offsets[n->id]);
                    } else {
                        n->rt->buffer = (double*)lancius_arena_alloc(scratch, nbytes_checked, 32); /* A3 */
                    }
                    /* A2: record buffer ownership */
                    lancius_node_set_owner(n, (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) ? LANCIUS_MEMORY_POOL : LANCIUS_MEMORY_ARENA);
                    if (!n->rt->buffer) { lancius_set_error(LANCIUS_ERROR_OOM); }
                    else for(size_t k=0; k<elements; k++) n->rt->buffer[k] = n->attr_val;
                }
                continue;
            }
            if (n->dtype == LANCIUS_DTYPE_BF16) {
                if (!n->rt->buffer_bf16) {
                    uint16_t* buf_bf = (uint16_t*)lancius_arena_alloc(scratch, nbytes_checked, 32);
                    n->rt->buffer_bf16 = buf_bf;
                    if (n->rt) { n->rt->buffer_bf16 = buf_bf; n->rt->bf16_owner = LANCIUS_MEMORY_ARENA; }
                    if (!buf_bf) { lancius_set_error(LANCIUS_ERROR_OOM); continue; }
                }
            } else if (n->dtype == LANCIUS_DTYPE_FP16) {
                if (!n->rt->buffer_fp16) {
                    uint16_t* buf_fp = (uint16_t*)lancius_arena_alloc(scratch, nbytes_checked, 32);
                    n->rt->buffer_fp16 = buf_fp;
                    if (n->rt) { n->rt->buffer_fp16 = buf_fp; n->rt->fp16_owner = LANCIUS_MEMORY_ARENA; }
                    if (!buf_fp) { lancius_set_error(LANCIUS_ERROR_OOM); continue; }
                }
            } else if (n->dtype == LANCIUS_DTYPE_FP32) {
                if (!n->rt->buffer_f32) {
                    float* buf_f32 = NULL;

                    if (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) {
                        buf_f32 = (float*)(uintptr_t)((uint8_t*)schedule->static_pool + schedule->plan->offsets[n->id]);
                    } else {
                        buf_f32 = (float*)lancius_arena_alloc(scratch, nbytes_checked, 32);
                    }

                    n->rt->buffer_f32 = buf_f32;
                    if (n->rt) n->rt->buffer_f32 = buf_f32;

                    lancius_node_set_owner(n, (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) ? LANCIUS_MEMORY_POOL : LANCIUS_MEMORY_ARENA);

                    if (!buf_f32) {
                        lancius_set_error(LANCIUS_ERROR_OOM);
                        continue;
                    }
                }
            } else if (!n->rt->buffer) {
                if (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) {
                        n->rt->buffer = (double*)(uintptr_t)((uint8_t*)schedule->static_pool + schedule->plan->offsets[n->id]);
                    } else {
                        n->rt->buffer = (double*)lancius_arena_alloc(scratch, nbytes_checked, 32); /* A3 */
                    }
                /* A2: record buffer ownership */
                lancius_node_set_owner(n, (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled && n->id < schedule->plan->max_id && schedule->plan->is_pooled[n->id] && schedule->static_pool) ? LANCIUS_MEMORY_POOL : LANCIUS_MEMORY_ARENA);
                if (!n->rt->buffer) {
                    lancius_set_error(LANCIUS_ERROR_OOM);
                    continue;
                }
            }
        }

        uint32_t task_count = 0;
        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_node* n = wave->nodes[i];
            if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST) continue;
            if (n->dtype == LANCIUS_DTYPE_FP32) {
                if (!n->rt->buffer_f32) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); continue; }
            } else {
                if (!n->rt->buffer) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); continue; }
            }
            task_count++;
        }

        if (task_count == 0) { lancius_pool_wait(pool, 0); continue; }

        lancius_parallel_task* tasks = (lancius_parallel_task*)malloc(sizeof(lancius_parallel_task) * task_count);
        if (!tasks) { lancius_set_error(LANCIUS_ERROR_OOM); return; }

        uint32_t t = 0;
        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_node* n = wave->nodes[i];
            if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST) continue;
            if (n->dtype == LANCIUS_DTYPE_FP32) {
                if (!n->rt->buffer_f32) continue;
            } else {
                if (!n->rt->buffer) continue;
            }
            /* Buffers verified above; missing here means OOM path already set error. */
            tasks[t].node = n;
            tasks[t].error = LANCIUS_ERROR_OK;
            lancius_pool_submit(pool, execute_node_math_trampoline, &tasks[t]);
            t++;
        }
        lancius_pool_wait(pool, 0);

        for (uint32_t i = 0; i < task_count; i++) {
            if (tasks[i].error != LANCIUS_ERROR_OK) {
                lancius_set_error(tasks[i].error);
                break;
            }
        }
        free(tasks);
    }
}


void lancius_schedule_attach_pool(lancius_schedule* schedule, void* flat_buffer, lancius_memory_plan* plan) {
    if (!schedule) return;
    schedule->static_pool = flat_buffer;
    schedule->plan = plan;
}

void lancius_schedule_destroy(lancius_schedule* schedule) {
    if (!schedule) return;
    for (uint32_t w = 0; w < schedule->wave_count; w++) free(schedule->waves[w].nodes);
    free(schedule->waves); free(schedule);
}

size_t lancius_schedule_peak_memory(lancius_schedule* schedule) {
    if (!schedule) return 0;
    size_t peak = 0;
    for (uint32_t w = 0; w < schedule->wave_count; w++) {
        size_t wave_mem = 0;
        lancius_wave* wave = &schedule->waves[w];
        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_node* n = wave->nodes[i];
            if (!n) continue;
            if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) {
                size_t b = 0;
                /* Despot truth: 0 meant both corrupt and empty; set error so
                 * execute_static_bounded cannot treat it as "any buffer fits". */
                if (!lancius_node_bytes_checked(n, &b)) { lancius_set_error(LANCIUS_ERROR_LIMIT); return 0; }
                if (wave_mem > SIZE_MAX - b) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return 0; }
                wave_mem += b;
            }
        }
        if (wave_mem > peak) peak = wave_mem;
    }
    return peak;
}

// =====================================================================
// PREP FOR PHASE 3: STATIC MEMORY LIVENESS ANALYZER
// =====================================================================
lancius_liveness_profile lancius_analyze_liveness(const lancius_graph* g) {
    lancius_liveness_profile profile = {0, 0, 0};
    if (!g) return profile;

    lancius_schedule* sched = lancius_ir_schedule(g);
    if (!sched) return profile;

    for(uint32_t w=0; w<sched->wave_count; w++) {
        size_t wave_mem = 0;
        for(uint32_t i=0; i<sched->waves[w].node_count; i++) {
            lancius_node* n = sched->waves[w].nodes[i];
            if (n->op != LANCIUS_OP_INPUT && n->op != LANCIUS_OP_CONST) {
                size_t b = 0;
                if (!lancius_node_bytes_checked(n, &b)) { lancius_set_error(LANCIUS_ERROR_LIMIT); lancius_schedule_destroy(sched); return profile; }
                if (b > SIZE_MAX - wave_mem) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); lancius_schedule_destroy(sched); return profile; }
                wave_mem += b;
                profile.tensor_count++;
            }
        }
        if (wave_mem > profile.peak_memory_bytes) profile.peak_memory_bytes = wave_mem;
        profile.total_allocs += sched->waves[w].node_count;
    }
    lancius_schedule_destroy(sched);
    return profile;
}

// =====================================================================
// V9C STATIC FLAT BUFFER EXECUTOR (Microcontroller Mandate)
// =====================================================================
void lancius_schedule_execute_static(lancius_schedule* schedule, void* flat_buffer) {
    if (!schedule || !flat_buffer) return;
    /* Despot V6 truth: 32B AVX2 alignment. Plan path requires aligned base
     * (offsets are 32-aligned); bump path aligns start internally. */
    uintptr_t _base = (uintptr_t)flat_buffer;
    size_t _base_pad = (32u - (_base & 31u)) & 31u;

    /* v11A1 Task 8: use attached memory plan when available. */
    if (schedule->plan && schedule->plan->offsets && schedule->plan->is_pooled) {
        if (_base_pad != 0) { lancius_set_error(LANCIUS_ERROR_INVALID_SHAPE); return; }
        for (uint32_t w = 0; w < schedule->wave_count; w++) {
            lancius_wave* wave = &schedule->waves[w];

            for (uint32_t i = 0; i < wave->node_count; i++) {
                lancius_node* n = wave->nodes[i];
                if (!n) continue;
                if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST || n->op == LANCIUS_OP_NOP) continue;
                if (n->id >= schedule->plan->max_id) { lancius_set_error(LANCIUS_ERROR_GRAPH_INVALID); continue; }
                if (!schedule->plan->is_pooled[n->id]) continue;
                size_t nbytes = 0;
                if (!lancius_node_bytes_checked(n, &nbytes)) { lancius_set_error(LANCIUS_ERROR_LIMIT); continue; }
                size_t off = schedule->plan->offsets[n->id];
                if (off > schedule->plan->peak_memory || nbytes > schedule->plan->peak_memory - off) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); continue; }
                if (n->dtype == LANCIUS_DTYPE_FP32) {
                    n->rt->buffer_f32 = (float*)(uintptr_t)((uint8_t*)flat_buffer + off);
                } else {
                    n->rt->buffer = (double*)(uintptr_t)((uint8_t*)flat_buffer + off);
                }
                lancius_node_set_owner(n, LANCIUS_MEMORY_POOL);
                lancius_runtime_sync_from_legacy(n);
            }

            for (uint32_t i = 0; i < wave->node_count; i++) {
                lancius_node* n = wave->nodes[i];
                if (!n) continue;
                if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST || n->op == LANCIUS_OP_NOP) continue;
                if (n->id >= schedule->plan->max_id) continue;
                if (!schedule->plan->is_pooled[n->id]) continue;
                /* Despot truth: never execute a node whose pool assignment
                 * failed above (stale/NULL buffer). */
                if (n->dtype == LANCIUS_DTYPE_FP32) { if (!n->rt->buffer_f32) continue; }
                else { if (!n->rt->buffer) continue; }
                execute_node_math(n);
            }
        }
    return;
    }


    // Simple bump pointer over the flat buffer
    // Despot V6: start at aligned delta so (base+offset) stays 32B-aligned.
    size_t offset = _base_pad;

    for (uint32_t w = 0; w < schedule->wave_count; w++) {
        lancius_wave* wave = &schedule->waves[w];

        // 1. Assign memory to all intermediate nodes in this wave
        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_node* n = wave->nodes[i];
            if (!n) continue;
            if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST || n->op == LANCIUS_OP_NOP) continue;

            size_t size = 0;
            if (!lancius_node_bytes_checked(n, &size)) { lancius_set_error(LANCIUS_ERROR_LIMIT); return; }

            // Align to 32 bytes for AVX2/SIMD
            size_t aligned = (offset + 31) & ~(size_t)31;
            if (aligned < offset) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }
            offset = aligned;
            if (size > SIZE_MAX - offset) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return; }

            // Assign the flat buffer pointer directly to the node
            if (n->dtype == LANCIUS_DTYPE_FP32) {
                n->rt->buffer_f32 = (float*)(uintptr_t)((char*)flat_buffer + offset);
                n->rt->buffer = NULL;
            } else {
                n->rt->buffer = (double*)(uintptr_t)((char*)flat_buffer + offset);
            }

                /* A1: mirror static pool buffer into runtime state */
                if (n->rt) {
                    if (n->dtype == LANCIUS_DTYPE_FP32) n->rt->buffer = NULL;
                    n->rt->offset = offset;
                }
                lancius_node_set_owner(n, LANCIUS_MEMORY_POOL); /* A2 static */

                offset += size;
        }

        // 2. Execute the math for the wave
        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_node* n = wave->nodes[i];
            if (!n) continue;
            if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST || n->op == LANCIUS_OP_NOP) continue;
            if (n->dtype == LANCIUS_DTYPE_FP32) { if (!n->rt->buffer_f32) continue; }
            else { if (!n->rt->buffer) continue; }

            // Reuse the exact same math router from the standard executor
            execute_node_math(n);
        }
    }
}

/* v11S H2 fix: bounded static executor validates buffer size */
void lancius_schedule_execute_static_bounded(lancius_schedule* schedule, void* flat_buffer, size_t buffer_size) {
    if (!schedule || !flat_buffer) { lancius_set_error(LANCIUS_ERROR_NULL_PTR); return; }
    size_t required = lancius_schedule_static_memory_required(schedule);
    /* Despot truth: required==0 with sticky error means sizing failed;
     * executing anyway would under-alloc and OOB. */
    if (lancius_get_error() != LANCIUS_ERROR_OK) return;
    if (buffer_size < required) {
        lancius_set_error(LANCIUS_ERROR_OVERFLOW);
        return;
    }
    lancius_schedule_execute_static(schedule, flat_buffer);
}

size_t lancius_schedule_static_memory_required(lancius_schedule* schedule) {
    if (!schedule) return 0;

    size_t offset = 0;

    for (uint32_t w = 0; w < schedule->wave_count; w++) {
        lancius_wave* wave = &schedule->waves[w];

        for (uint32_t i = 0; i < wave->node_count; i++) {
            lancius_node* n = wave->nodes[i];
            if (!n) continue;

            if (n->op == LANCIUS_OP_INPUT || n->op == LANCIUS_OP_CONST || n->op == LANCIUS_OP_NOP) {
                continue;
            }

            size_t bytes = 0;
            /* Despot truth: 0 is ambiguous (corrupt vs empty); set error so
             * bounded executor cannot treat it as "any buffer fits". */
            if (!lancius_node_bytes_checked(n, &bytes)) { lancius_set_error(LANCIUS_ERROR_LIMIT); return 0; }

            if (offset > SIZE_MAX - 31) { lancius_set_error(LANCIUS_ERROR_OVERFLOW); return 0; }
            offset = (offset + 31) & ~(size_t)31;

            if (bytes > SIZE_MAX - offset) {
                lancius_set_error(LANCIUS_ERROR_OVERFLOW);
                return 0;
            }

            offset += bytes;
        }
    }

    return offset;
}

void lancius_schedule_execute_profiled(lancius_schedule* schedule,
                                       lancius_arena* scratch,
                                       lancius_profiler* p) {
    if (!schedule) return;
    lancius_profiler* saved = tls_profiler;
    tls_profiler = p;
    lancius_schedule_execute(schedule, scratch);
    tls_profiler = saved;
}

void lancius_schedule_execute_anomaly(lancius_schedule* schedule, lancius_arena* scratch,
                                      FILE* err) {
    if (!schedule) return;
    FILE* saved = tls_anomaly_err;
    tls_anomaly_err = err ? err : stderr;
    lancius_schedule_execute(schedule, scratch);
    tls_anomaly_err = saved;
}
