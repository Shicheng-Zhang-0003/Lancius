/**
 * @file lancius.h
 * @brief Umbrella Header: Includes all core subsystems for native C development.
 */
#ifndef LANCIUS_UMBRELLA_H
#define LANCIUS_UMBRELLA_H

/*
 * LANCIUS: Bare-Metal AI Compiler & Runtime
 */

#include "lancius/lancius_version.h"
#include "lancius/lancius_arena.h"
#include "lancius/lancius_ir.h"
#include "lancius/lancius_scheduler.h"
#include "lancius/lancius_autodiff.h"
#include "lancius/lancius_bytecode.h"
#include "lancius/lancius_kernels.h"
#include "lancius/lancius_threadpool.h"
#include "lancius/lancius_vision_ops.h"
#include "lancius/lancius_transformer.h"
#include "lancius/lancius_sampling.h"
#include "lancius/lancius_decode.h"
#include "lancius/lancius_tokenizer.h"
#include "lancius/lancius_safetensors.h"
#include "lancius/lancius_losses.h"
#include "lancius/lancius_distributed.h"
#include "lancius/lancius_grammar.h"
#include "lancius/lancius_layers.h"
#include "lancius/lancius_shape_cache.h"
#include "lancius/lancius_profiler.h"
#include "lancius/lancius_metrics.h"
#include "lancius/lancius_train.h"
#include "lancius/lancius_sandbox.h"

#endif // LANCIUS_UMBRELLA_H
