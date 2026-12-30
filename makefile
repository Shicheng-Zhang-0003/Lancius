# Lancius build system.
#
# ONE build tree: every compiled thing lands under build/, mirrored by what
# it is. The repository root is for sources, corpora and docs only — a clean
# `ls` at the root shows what the project IS, not what you last compiled.
#
#   build/lib/          liblancius.a              (the library; consumers link this path)
#   build/bin/          lancius CLI + every example, trainer and audit binary
#   build/obj/          object files + .d depfiles, mirroring src/
#   build/san/          check-sanitizers workspace (instrumented lib + audits)
#   temp/               gate scratch + probe outputs (transient)
#
# `make help` prints the map. `make env` prints an eval-able PATH addition.
# CMake builds land in build/ as well, so both build systems agree on one
# output convention.

CC = gcc
# -mavx2/-mfma are x86-only. Derive from the compiler's TARGET (not `uname -m`)
# so `make CC=aarch64-linux-gnu-gcc` cross-builds cleanly; CMake does the same.
TARGET_ARCH := $(shell $(CC) -dumpmachine 2>/dev/null | cut -d- -f1)
SIMD_FLAGS :=
ifneq (,$(filter x86_64 amd64 i686 i386 i586,$(TARGET_ARCH)))
SIMD_FLAGS += -mavx2 -mfma
endif
CFLAGS = -Wall -Wextra -g -Werror -O3 $(SIMD_FLAGS) -fopenmp -std=c11 -I./include -fPIC
LDFLAGS = -lm

BUILD  = build
BIN    = $(BUILD)/bin
LIBD   = $(BUILD)/lib
OBJD   = $(BUILD)/obj
LIB    = $(LIBD)/liblancius.a

SRCS = src/core/lancius_arena.c \
       src/core/lancius_serialize.c \
       src/core/lancius_serialize_v2.c \
       src/core/lancius_safetensors.c \
       src/core/lancius_stable_api.c \
       src/core/lancius_error.c \
       src/ir/lancius_ir.c \
       src/ir/lancius_op_registry.c \
       src/ir/lancius_shape_infer.c \
       src/ir/lancius_layers.c \
       src/ir/lancius_shape_cache.c \
       src/runtime/lancius_scheduler.c \
       src/runtime/lancius_scheduler_waves.c \
       src/runtime/lancius_scheduler_dispatch.c \
       src/runtime/lancius_memory_planner.c \
       src/math/lancius_autodiff.c \
       src/math/lancius_kernels.c \
       src/runtime/lancius_threadpool.c \
       src/runtime/lancius_transformer.c \
       src/runtime/lancius_sampling.c \
       src/runtime/lancius_decode.c \
       src/runtime/lancius_tokenizer.c \
       src/runtime/lancius_vision_ops.c \
       src/compiler/lancius_bytecode.c \
       src/compiler/lancius_optimizer.c \
       src/core/lancius_checked.c \
       src/core/lancius_validate.c \
       src/compiler/lancius_quantize.c \
       src/train/lancius_train.c \
       src/train/lancius_losses.c \
       src/train/lancius_framework.c \
       src/train/lancius_exact.c \
       src/runtime/lancius_sandbox.c \
       src/runtime/lancius_distributed.c \
       src/runtime/lancius_grammar.c \
       src/runtime/lancius_profiler.c \
       src/core/lancius_metrics.c

OBJS = $(SRCS:%.c=$(OBJD)/%.o)

# ---- link rules, table-driven so 40 targets stay one rule each ----------
# $(1) = binary name, $(2) = its single .c source, $(3) = extra libs.
# LINK          : bare                    (none needed)
# LINK_PTHREAD  : + -fopenmp -lpthread    (normal OpenMP programs)
# LINK_OMP      : + -fopenmp only         (program opens its own pool)
define LINK
$$(BIN)/$(1): $(2) $(LIB) | $$(BIN)
	$$(CC) $$(CFLAGS) -o $$@ $$< $$(LIB) $$(LDFLAGS) $(3)
endef
$(eval $(call LINK,lancius,examples/lancius_cli.c,-fopenmp -lpthread))
$(eval $(call LINK,train_mnist,examples/train_mnist.c,-fopenmp -lpthread))
$(eval $(call LINK,train_verifier,examples/train_verifier.c,-fopenmp -lpthread))
$(eval $(call LINK,train_cifar10,examples/train_cifar10.c,-fopenmp -lpthread))
$(eval $(call LINK,train_micromodel,examples/train_micromodel.c,-fopenmp -lpthread))
$(eval $(call LINK,train_i3,examples/train_i3.c,-fopenmp -lpthread))
$(eval $(call LINK,train_i4,examples/train_i4.c,-fopenmp -lpthread))
$(eval $(call LINK,train_i5,examples/train_i5.c,-fopenmp -lpthread))
$(eval $(call LINK,train_i6,examples/train_i6.c,-fopenmp -lpthread))
$(eval $(call LINK,train_create,examples/train_create.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_embedding_bwd,examples/audit_embedding_bwd.c,-fopenmp -lpthread))
$(eval $(call LINK,train_unified,examples/train_unified.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_avx_dot,examples/audit_avx_dot.c,-fopenmp -lpthread))
$(eval $(call LINK,eval_batch,examples/eval_batch.c,-ldl))
$(eval $(call LINK,batch_verdicts,examples/batch_verdicts.c,-ldl))
$(eval $(call LINK,eval_verifier,examples/eval_verifier.c,-fopenmp -lpthread))
$(eval $(call LINK,train_verifier_head,examples/train_verifier_head.c,-fopenmp -lpthread))
$(eval $(call LINK,fuzz_lancius,examples/fuzz_lancius.c,-fopenmp))
$(eval $(call LINK,soak_fuzz,examples/soak_fuzz.c,-fopenmp))
$(eval $(call LINK,test_path_bg,examples/test_path_bg.c,))
$(eval $(call LINK,run_edge,examples/run_edge.c,))
$(eval $(call LINK,test_grad_check,examples/test_grad_check.c,))
$(eval $(call LINK,test_torture,examples/test_torture.c,))
$(eval $(call LINK,stress_test,examples/stress_test.c,))
$(eval $(call LINK,audit_internals,examples/audit_internals.c,))
$(eval $(call LINK,audit_memory_pool,examples/audit_memory_pool.c,))
$(eval $(call LINK,audit_ffi,examples/audit_ffi.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_stable_lifetime,examples/audit_stable_lifetime.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_flash_attention,examples/audit_flash_attention.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_modern_llm,examples/audit_modern_llm.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_threadpool_parity,examples/audit_threadpool_parity.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_nan_injection,examples/audit_nan_injection.c,-fopenmp -lpthread))
$(eval $(call LINK,parity_runner,examples/parity_runner.c,-fopenmp -lpthread))
$(eval $(call LINK,run_trained_batch,examples/run_trained_batch.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_known_answer,examples/audit_known_answer.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_regression_13c,examples/audit_regression_13c.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_transformer_known_answer,examples/audit_transformer_known_answer.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_fp32_path,examples/audit_fp32_path.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_fault_injection,examples/audit_fault_injection.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_despot_probe,examples/audit_despot_probe.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_train_lib,examples/audit_train_lib.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_train_framework,examples/audit_train_framework.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_exact_train,examples/audit_exact_train.c,-fopenmp -lpthread))
$(eval $(call LINK,train_exact6,examples/train_exact6.c,-fopenmp -lpthread))
$(eval $(call LINK,train_seq_copy,examples/train_seq_copy.c,-fopenmp -lpthread))
$(eval $(call LINK,trainlib_dump,tools/audit/trainlib_dump.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_sandbox,examples/audit_sandbox.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_sum_axis_nd,examples/audit_sum_axis_nd.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_v7_hardening,examples/audit_v7_hardening.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_creation_ops,examples/audit_creation_ops.c,-fopenmp -lpthread))
$(eval $(call LINK,train_generate,examples/train_generate.c,-fopenmp -lpthread))
$(eval $(call LINK,train_text_lm,examples/train_text_lm.c,-fopenmp -lpthread))
$(eval $(call LINK,train_create_judge,examples/train_create_judge.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_mixed_precision,examples/audit_mixed_precision.c,-fopenmp -lpthread))
$(eval $(call LINK,serve_lancius,examples/serve_lancius.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_checkpointing,examples/audit_checkpointing.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_distributed,examples/audit_distributed.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_dynamic_shapes,examples/audit_dynamic_shapes.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_layers,examples/audit_layers.c,-fopenmp -lpthread))
$(eval $(call LINK,train_grpo,examples/train_grpo.c,-fopenmp -lpthread))
$(eval $(call LINK,train_dpo,examples/train_dpo.c,-fopenmp -lpthread))
$(eval $(call LINK,train_ppo,examples/train_ppo.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_profiler,examples/audit_profiler.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_metrics,examples/audit_metrics.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_train_bwd,examples/audit_train_bwd.c,-fopenmp -lpthread))
$(eval $(call LINK,audit_train_converge,examples/audit_train_converge.c,-fopenmp -lpthread))
$(eval $(call LINK,bench_kernels,examples/bench_kernels.c,-fopenmp -lpthread))

# distill_prm800k is the one standalone gate binary: no liblancius.a (whole
# point of V9 gate truth: it must not link so it cannot inherit a defect).
$(BIN)/distill_prm800k: examples/distill_prm800k.c | $(BIN)
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

# Standalone tools/ pipeline binaries (C replacements for the Python
# corpus tools; byte-identical outputs pinned by
# tools/audit/test_prm_extract_equiv.py).
$(BIN)/prm_extract_c: tools/prm/prm_extract.c | $(BIN)
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

$(BIN)/make_synthetic_corpus_c: tools/make_synthetic_corpus.c | $(BIN)
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

$(BIN)/compact_corpus: tools/prm/compact_corpus.c | $(BIN)
	$(CC) $(CFLAGS) -Wno-format-truncation -o $@ $< $(LDFLAGS)

# test_diamond_memory is its own sanitizer build: ASan by construction, not
# reached through the combined gate flags.
$(BIN)/test_diamond_memory: examples/test_diamond_memory.c $(LIB) | $(BIN)
	$(CC) -Wall -Wextra -fsanitize=address -fno-omit-frame-pointer -g -I./include -fopenmp -o $@ $< $(LIB) $(LDFLAGS) -fsanitize=address

$(LIB): $(OBJS) | $(LIBD)
	ar rcs $@ $(OBJS)

$(BIN) $(LIBD):
	@mkdir -p $@

$(OBJD)/%.o: %.c
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -MMD -MP -c $< -o $@

# Default goal must precede any -include: depfiles define %-targets that
# would otherwise hijack the default goal.
.DEFAULT_GOAL := all

# ---- the old root-level target names stay typed the same way; their
# products simply moved into build/bin. Scripts and docs that reference the
# products point at build/ now. ------------------------------------------
BINS = $(addprefix $(BIN)/,lancius train_mnist train_cifar10 fuzz_lancius \
        test_path_bg run_edge test_grad_check test_torture stress_test \
        audit_internals audit_memory_pool audit_ffi audit_stable_lifetime \
        audit_flash_attention \
        audit_modern_llm audit_threadpool_parity audit_nan_injection \
        test_diamond_memory soak_fuzz parity_runner run_trained_batch \
        audit_known_answer audit_regression_13c \
        audit_transformer_known_answer audit_fp32_path \
        audit_fault_injection audit_despot_probe train_verifier_head \
        distill_prm800k audit_train_lib audit_train_framework audit_exact_train train_exact6 train_seq_copy trainlib_dump audit_sandbox \
        train_micromodel eval_verifier audit_sum_axis_nd audit_train_bwd \
        audit_train_converge audit_v7_hardening train_i3 train_i4 train_i5 train_i6 train_verifier train_create audit_embedding_bwd train_unified audit_avx_dot eval_batch batch_verdicts prm_extract_c make_synthetic_corpus_c compact_corpus audit_creation_ops train_generate train_text_lm train_create_judge audit_mixed_precision serve_lancius audit_checkpointing audit_distributed audit_dynamic_shapes audit_layers train_grpo train_dpo train_ppo audit_profiler audit_metrics)

all: $(LIB) $(BINS)
	@echo "build ready."
	@echo "  library : $(LIB)"
	@echo "  binaries: $(BIN)/  ($$(ls $(BIN) | wc -l) binaries — 'make help' for the map)"

clean:
	rm -rf $(BUILD)
	# legacy root-level products from before the build/ tree existed; a
	# clean tree should not half-remember them.
	rm -f $(notdir $(BINS))
	rm -f test_model.lancius regression_roundtrip.lancius regression_bad_*.lancius \
	      regression_trunc_*.lancius regression_huge_*.lancius temp/mutation/_t
	rm -f *.o *.d bench_kernels liblancius.a
	rm -rf build-debug stress-logs temp/phys temp/audit/physics
	rm -f temp/audit/physics_probe_out.txt
	@echo "build tree, legacy root binaries and gate scratch removed."

.PHONY: all clean help env check check-code check-train check-long check-sanitizers \
        check-oracle check-2mc check-mutation \
        check-ubstrict check-physics bench_kernels install uninstall

# ---- terminal friendliness: know where things are without searching -----
help:
	@echo "Lancius V1.3-RC1 — outputs all live under build/ ($(BUILD)/bin, $(BUILD)/lib, $(BUILD)/obj)"
	@echo
	@echo "  make               build everything (library + all binaries)"
	@echo '  make env           print eval-able:  eval $$(make env)'
	@echo "  make help          this map"
	@echo
	@echo "run:"
	@echo "  lancius                        the CLI: build/bin/lancius run|info|eval|generate <model>"
	@echo "  train_verifier                 unified verifier trainer (CE, persistent graph)"
	@echo "  train_mnist train_cifar10 train_micromodel train_verifier_head"
	@echo "  train_i3 train_i4 train_i5 train_i6            cell-year decision-surface trainers"
	@echo "  train_create                                   creation trainer (MSE generation/autoencode)"
	@echo "  train_generate train_text_lm                   sparse-CE LM trainers + decode export"
	@echo "  train_unified                                  joint judgement+creation trainer (on-policy)"
	@echo "  eval_verifier                  score a .lancius verifier"
	@echo "  distill_prm800k                standalone PRM distiller (links nothing)"
	@echo
	@echo "language gates:"
	@echo "  make check                     full suite + CLI self-test"
	@echo "  make check-code                code/contract gate only (no trainer convergence)"
	@echo "  make check-train               trainer convergence + training audits"
	@echo "  make check-long                + soak_fuzz, fuzz_lancius"
	@echo "  make check-sanitizers          instrumented lib + all audits under ASan/UBSan/LSan"
	@echo "  make check-ubstrict            strict UBSan sweep (abort on first finding)"
	@echo "  make check-oracle              external NumPy/torch oracle"
	@echo "  make check-2mc                 2MC series gate (2MC contract + 2MC5 + 2MC6 exact primitives)"
	@echo "  make check-physics             independent IEEE/libm/CRC reference"
	@echo "  make check-mutation            injects defects, demands red"
	@echo
	@echo "measurement (never a gate):"
	@echo "  make bench_kernels             build/bin/bench_kernels"
	@echo
	@echo "install:"
	@echo "  make install [PREFIX=/usr/local]   headers + lib + CLI"
	@echo "  make uninstall"
	@echo
	@echo "consumers link: $(LIB)"
	@echo "examples compile: gcc -I./include your.c $(LIB) -fopenmp -lpthread -lm"

env:
	@echo 'export PATH="$(CURDIR)/$(BIN):$${PATH}"'

install: $(LIB) $(BIN)/lancius
	@mkdir -p $(PREFIX)/include/lancius $(PREFIX)/lib $(PREFIX)/bin
	@cp -r include/lancius/*.h $(PREFIX)/include/lancius/
	@cp include/lancius.h $(PREFIX)/include/ 2>/dev/null || true
	@cp $(LIB) $(PREFIX)/lib/
	@cp $(BIN)/lancius $(PREFIX)/bin/
	@echo "installed: $(PREFIX)/include/lancius, $(PREFIX)/lib/liblancius.a, $(PREFIX)/bin/lancius"

uninstall:
	@rm -rf $(PREFIX)/include/lancius
	@rm -f $(PREFIX)/include/lancius.h
	@rm -f $(PREFIX)/lib/liblancius.a
	@rm -f $(PREFIX)/bin/lancius
	@echo "Lancius uninstalled from $(PREFIX)."

# Dependency tracking (must trail all explicit targets so included
# depfiles never become the default goal).
-include $(OBJS:.o=.d)

# ---- v10S Adversarial Alpha: sanitizer gauntlet entry points -------------
test_asan: CFLAGS := -Wall -Wextra -g -O0 -fsanitize=address -fno-omit-frame-pointer -fopenmp -std=c11 -I./include -fPIC
test_asan: LDFLAGS := -fsanitize=address -fopenmp -lm -lpthread
test_asan: stress_test test_torture fuzz_lancius
	@echo "✅ ASan Build Complete — binaries in $(BUILD)/bin/"

test_ubsan: CFLAGS := -Wall -Wextra -g -O0 -fsanitize=undefined -fopenmp -std=c11 -I./include -fPIC
test_ubsan: LDFLAGS := -fsanitize=undefined -fopenmp -lm -lpthread
test_ubsan: stress_test test_torture fuzz_lancius
	@echo "✅ UBSan Build Complete — binaries in $(BUILD)/bin/"

# stress_test/test_torture/fuzz_lancius keep their bare names callable from
# the targets above; they are aliases onto the build/bin products.
stress_test fuzz_lancius test_torture soak_fuzz: %: $(BIN)/%
	@true

check-code: all
	$(BIN)/stress_test
	$(BIN)/test_torture
	$(BIN)/test_path_bg
	$(BIN)/test_grad_check
	$(BIN)/audit_internals
	$(BIN)/audit_ffi
	$(BIN)/audit_stable_lifetime
	$(BIN)/audit_threadpool_parity
	$(BIN)/audit_nan_injection
	$(BIN)/audit_memory_pool
	$(BIN)/test_diamond_memory
	$(BIN)/audit_flash_attention
	$(BIN)/audit_modern_llm
	$(BIN)/audit_known_answer
	$(BIN)/audit_regression_13c
	$(BIN)/audit_transformer_known_answer
	$(BIN)/audit_fp32_path
	$(BIN)/audit_mixed_precision
	$(BIN)/audit_checkpointing
	$(BIN)/audit_distributed
	$(BIN)/audit_dynamic_shapes
	$(BIN)/audit_layers
	$(BIN)/audit_profiler
	$(BIN)/audit_metrics
	$(BIN)/audit_fault_injection
	$(BIN)/audit_despot_probe
	$(BIN)/audit_sum_axis_nd
	$(BIN)/audit_train_bwd
	$(BIN)/audit_train_converge
	$(BIN)/audit_sandbox
	$(BIN)/audit_v7_hardening
	$(BIN)/audit_creation_ops
	python3 tools/audit/audit_text_pipeline.py
	python3 tools/audit/audit_abi.py
	python3 tools/audit/audit_binding_smoke.py
	python3 tools/audit/audit_op_registry.py
	python3 tools/audit/test_2mc_contract.py
	python3 tools/audit/test_2mc5_contract.py
	python3 tools/audit/test_2mc6_contract.py
	python3 tools/audit/audit_safetensors.py
	python3 tools/audit/audit_serve.py
	tools/audit/audit_cli_generate.sh
	$(BIN)/lancius info test_model.lancius
	$(BIN)/lancius run test_model.lancius --mode static --fill zero
	$(BIN)/lancius eval test_model.lancius --mode static
	@echo "code check complete."

check-train: all
	$(BIN)/train_verifier_head
	$(BIN)/distill_prm800k --selftest
	$(BIN)/audit_train_lib
	$(BIN)/audit_train_framework
	$(BIN)/audit_exact_train
	$(BIN)/train_exact6
	$(BIN)/train_generate
	$(BIN)/train_text_lm
	$(BIN)/train_create_judge
	$(BIN)/train_grpo
	$(BIN)/train_dpo
	$(BIN)/train_ppo
	$(BIN)/train_micromodel
	$(BIN)/eval_verifier
	@echo "training check complete."

check: check-code check-train
	@echo "check complete."

check-long: check
	$(BIN)/soak_fuzz
	$(BIN)/fuzz_lancius 12345
	@echo "V1.3-RC1 long check complete."

# --- v11A1 Task 13b/c (known-answer + regression audits) live in the LINK
# table above; the following is the V7 truth block on sanitizers. ---
SAN_FLAGS = -fsanitize=address,undefined -fno-omit-frame-pointer
SAN_CFLAGS = -Wall -Wextra -g -O1 $(SAN_FLAGS) -fopenmp -std=c11 -I./include -fPIC
SAN_LDFLAGS = $(SAN_FLAGS) -fopenmp -lm -lpthread
SAN_DIR = $(BUILD)/san
SAN_AUDITS = stress_test test_torture fuzz_lancius test_path_bg test_grad_check \
             audit_internals audit_ffi audit_stable_lifetime audit_threadpool_parity audit_nan_injection \
             audit_memory_pool test_diamond_memory audit_flash_attention audit_modern_llm \
             audit_known_answer audit_regression_13c \
             audit_transformer_known_answer audit_fp32_path audit_mixed_precision audit_checkpointing audit_distributed audit_dynamic_shapes audit_layers audit_profiler audit_metrics \
             audit_fault_injection audit_despot_probe audit_train_lib \
             audit_exact_train audit_sum_axis_nd audit_train_bwd audit_train_converge \
             audit_sandbox audit_v7_hardening train_micromodel eval_verifier \
             train_verifier_head audit_creation_ops train_text_lm train_create_judge train_grpo train_dpo train_ppo
# Despot V9: distill_prm800k is standalone (no liblancius.a) so it is not part
# of the instrumented-library gate; it runs under --selftest in make check.

check-sanitizers:
	@mkdir -p $(SAN_DIR)/obj $(SAN_DIR)/logs
	@echo "--- instrumenting the library (this is the part the old gate skipped) ---"
	@for f in src/*/*.c; do \
	    $(CC) $(SAN_CFLAGS) -c $$f -o $(SAN_DIR)/obj/`basename $$f .c`.o || exit 1; \
	 done
	@ar rcs $(SAN_DIR)/liblancius_san.a $(SAN_DIR)/obj/*.o
	@echo "--- building every audit against the instrumented library ---"
	@for a in $(SAN_AUDITS); do \
	    $(CC) $(SAN_CFLAGS) -o $(SAN_DIR)/$$a examples/$$a.c $(SAN_DIR)/liblancius_san.a $(SAN_LDFLAGS) \
	      || { echo "BUILD FAILED: $$a"; exit 1; }; \
	 done
	@echo "--- running every audit under ASan+UBSan+LSan ---"
	@fails=0; for a in $(SAN_AUDITS); do \
	    ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1 \
	      ./$(SAN_DIR)/$$a > $(SAN_DIR)/logs/$$a.run 2>&1; rc=$$?; \
	    if grep -qE "runtime error:|ERROR: (AddressSanitizer|LeakSanitizer)" $(SAN_DIR)/logs/$$a.run; then \
	      echo "SANITIZER FINDING in $$a:"; \
	      grep -E "runtime error:|ERROR: (AddressSanitizer|LeakSanitizer)" $(SAN_DIR)/logs/$$a.run | head -4; \
	      fails=$$((fails+1)); \
	    fi; \
	    if [ $$rc -ne 0 ]; then echo "EXIT NONZERO: $$a (rc=$$rc)"; fails=$$((fails+1)); fi; \
	 done; \
	 if [ $$fails -ne 0 ]; then echo "sanitizer gate FAILED ($$fails findings) in $(SAN_DIR)/logs"; exit 1; fi
	@echo "Sanitizer gate: all $(words $(SAN_AUDITS)) audits clean under ASan+UBSan+LSan."
	@echo "Restoring normal build (removing sanitizer instrumentation)..."
	$(MAKE) -B all
	@echo "Normal build restored. Safe to run 'make check' now."

# --- V7: strict UBSan pass (aborts on the first UB, incl. signed overflow
# and float-cast-overflow, which the combined gate does not fail on) ---
check-ubstrict:
	@./tools/audit/ubstrict_sweep.sh

# --- V7: external-oracle gate. Recomputes every kernel and graph-level op in
# NumPy/PyTorch/closed form and compares. Fails nonzero on any divergence. ---
check-oracle:
	@./tools/audit/oracle_gate.sh

# --- 2MC contract gate: checker semantics (nonzero components, projective
# distinctness), wild prompt audit, expert-seed validity, GRPO policy-gradient
# sign vs finite differences (incl. KL), conformal calibration, 2MC4 oracle;
# 2MC5 language/checkers/policies; 2MC6 exact-structure primitives ---
check-2mc:
	@python3 tools/audit/test_2mc_contract.py
	@python3 tools/audit/test_2mc5_contract.py
	@python3 tools/audit/test_2mc6_contract.py

# --- V7: mutation gate. Injects real defects and requires the gate to go red.
# A gate that cannot fail is decoration; this proves it can. ---
check-mutation:
	@./tools/audit/mutation_test.sh

# --- V12R2: physics gate. Pins IEEE 754, libm, GELU/attention/RoPE constants,
# FMA-contraction behaviour, kernel/scheduler determinism, the pool thread
# budget, and the v2 model CRC against an independent reference (ISO decimal
# arithmetic + zlib + the source papers) that never executes Lancius. ---
check-physics:
	@./tools/audit/physics_gate.sh

# --- measurement (never a gate): build then run the kernel bench. STATUS.md
# and HOW_IT_WORKS.md document this verb; the binary alone is build/bin/bench_kernels. ---
bench_kernels: $(BIN)/bench_kernels
	$(BIN)/bench_kernels

PREFIX ?= /usr/local
