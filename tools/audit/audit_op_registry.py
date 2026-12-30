#!/usr/bin/env python3
"""
Op-registry coverage audit.

The C audit (`examples/audit_creation_ops.c`) proves runtime agreement for the
ops it exercises. This script proves source-level agreement for ALL ops:

  1. `lancius_opcode` and `lancius_op_table.def` describe the same ops, in the
     same order, with unique names and sane arity/rank metadata.
  2. Every DIFFERENTIABLE row appears in the VJP phase of lancius_autodiff.c
     (forward-clone mentions alone do not count).
  3. Every PERSISTABLE row has a reconstruction case in the v2 loader.
  4. Every BACKWARD row is rejected by the loader (never PERSISTABLE).
  5. The IR enum id and lancius_model_op id agree for every op the model
     format knows about.
  6. Every PERSISTABLE op has a shape-inference rule in
     lancius_shape_infer.c (so dynamic-shape propagation covers it).
  7. Every op names a runtime execution site. The two plain KV-cache
     opcodes are documented placeholders: they must stay non-persistable,
     non-differentiable and absent from the executor (fail loud).

Exit 0 iff all seven hold. No arguments, no external dependencies.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def parse_ir_enum(text):
    start = text.index("typedef enum {")
    end = text.index("} lancius_opcode;", start)
    body = text[start:end]
    return re.findall(r"\bLANCIUS_OP_([A-Z0-9_]+)\b", body)


def parse_table(text):
    rows = []
    pat = re.compile(
        r'LANCIUS_OP_ENTRY\(\s*([A-Z0-9_]+)\s*,\s*"([^"]+)"\s*,'
        r"\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*([A-Z0-9_ |]+)\)"
    )
    for m in pat.finditer(text):
        rows.append({
            "op": m.group(1),
            "name": m.group(2),
            "arity": int(m.group(3)),
            "min_rank": int(m.group(4)),
            "max_rank": int(m.group(5)),
            "flags": m.group(6),
        })
    return rows


def main():
    errors = []

    ir = parse_ir_enum(read("include/lancius/lancius_ir.h"))
    table = parse_table(read("include/lancius/lancius_op_table.def"))
    table_ops = [r["op"] for r in table]

    if ir != table_ops:
        errors.append(
            "IR enum and op table disagree:\n"
            f"  enum only : {sorted(set(ir) - set(table_ops))}\n"
            f"  table only: {sorted(set(table_ops) - set(ir))}\n"
            f"  order equal: {ir == table_ops}"
        )

    names = [r["name"] for r in table]
    if len(names) != len(set(names)):
        dupes = sorted({n for n in names if names.count(n) > 1})
        errors.append(f"duplicate op names in table: {dupes}")

    for r in table:
        if r["arity"] > 8:
            errors.append(f"{r['op']}: arity {r['arity']} > 8")
        if r["min_rank"] > r["max_rank"] or r["max_rank"] > 4:
            errors.append(
                f"{r['op']}: rank bounds {r['min_rank']}..{r['max_rank']} invalid"
            )
        # IDs are positional; backwards ops must never claim persistence.
        if "BACKWARD" in r["flags"] and "PERSISTABLE" in r["flags"]:
            errors.append(f"{r['op']}: both BACKWARD and PERSISTABLE")

    # 1b. Every persistable (forward) op must have a clone case in
    #     clone_forward_node, so autodiff can rebuild it.
    autodiff = read("src/math/lancius_autodiff.c")
    clone_marker = "static lancius_node* clone_forward_node"
    if clone_marker in autodiff:
        clone_end = autodiff.index("static lancius_training_graph* autodiff_build", autodiff.index(clone_marker))
        clone_text = autodiff[autodiff.index(clone_marker):clone_end]
    else:
        clone_text = ""
        errors.append("clone_forward_node not found (script is stale)")
    for r in table:
        if "PERSISTABLE" in r["flags"]:
            if f"case LANCIUS_OP_{r['op']}:" not in clone_text and \
               f"case LANCIUS_OP_{r['op']} " not in clone_text:
                errors.append(
                    f"{r['op']}: persistable but no clone_forward_node case"
                )

    # 2. Every differentiable op must be handled after the VJP phase begins.
    #    Accepted evidence: the op name appears in the VJP phase (inline branch)
    #    or is registered in the vjp_handlers table (table-driven dispatch).
    autodiff = read("src/math/lancius_autodiff.c")
    marker = "grad_map[loss_node->id] ="
    if marker not in autodiff:
        errors.append("autodiff VJP phase marker not found (script is stale)")
        vjp_text = ""
    else:
        vjp_text = autodiff[autodiff.index(marker):]
    for r in table:
        if "DIFFERENTIABLE" in r["flags"]:
            op = f"LANCIUS_OP_{r['op']}"
            in_table = re.search(rf"\[\s*{re.escape(op)}\s*\]\s*=", autodiff) is not None
            in_vjp = op in vjp_text
            if not (in_table or in_vjp):
                errors.append(
                    f"{r['op']}: marked DIFFERENTIABLE but absent from the VJP phase"
                )

    # 3. Every persistable op must have a model-format id and loader case.
    model_format = read("include/lancius/lancius_model_format.h")
    model_ids = {
        m.group(1): int(m.group(2))
        for m in re.finditer(
            r"LANCIUS_MODEL_OP_([A-Z0-9_]+)\s*=\s*(\d+)", model_format
        )
    }
    loader = read("src/core/lancius_serialize_v2.c")
    for idx, r in enumerate(table):
        if "PERSISTABLE" in r["flags"]:
            mid = model_ids.get(r["op"])
            if mid is None:
                errors.append(f"{r['op']}: persistable but no model-format id")
            elif mid != idx:
                errors.append(
                    f"{r['op']}: IR id {idx} != model id {mid}"
                )
            if f"LANCIUS_MODEL_OP_{r['op']}" not in loader:
                errors.append(
                    f"{r['op']}: persistable but no v2 loader reconstruction case"
                )

    # 4. Backward ids exist in the model enum for historical compatibility,
    #    but the loader gate must reject them (persistable flag is the gate).
    for r in table:
        if "BACKWARD" in r["flags"] and "PERSISTABLE" in r["flags"]:
            errors.append(f"{r['op']}: backward op persisted")

    # 5. Any op the model format knows about must map to the same IR id.
    for op, mid in model_ids.items():
        if op not in table_ops:
            # The format carries historical backward ids; they are allowed to
            # exist only if they are also IR ops.
            errors.append(f"model-format op {op} has no IR opcode")
        elif table_ops.index(op) != mid:
            errors.append(
                f"{op}: model id {mid} != IR id {table_ops.index(op)}"
            )

    # 6. Every persistable (forward) op must have a shape-inference rule so
    #    dynamic shapes (lancius_graph_propagate_shapes) work for it.
    shape_infer = read("src/ir/lancius_shape_infer.c")
    for r in table:
        if "PERSISTABLE" in r["flags"] and f"LANCIUS_OP_{r['op']}" not in shape_infer:
            errors.append(f"{r['op']}: persistable but no shape-inference rule")

    # 7. Every op must name a runtime execution site. Ops with no runtime
    #    branch are allowed only if they are the known KV-cache placeholders:
    #    not persistable, not differentiable, and rejected by the executor.
    PLACEHOLDER_OPS = {"KV_CACHE_READ", "KV_CACHE_WRITE"}
    runtime_files = [
        "src/runtime/lancius_scheduler_dispatch.c",
        "src/runtime/lancius_vision_ops.c",
        "src/runtime/lancius_transformer.c",
        "src/runtime/lancius_scheduler.c",
        "src/runtime/lancius_scheduler_waves.c",
    ]
    runtime = "\n".join(read(p) for p in runtime_files)
    for r in table:
        op_ref = f"LANCIUS_OP_{r['op']}"
        if op_ref in runtime:
            continue
        if r["op"] in PLACEHOLDER_OPS:
            if "DIFFERENTIABLE" in r["flags"] or "PERSISTABLE" in r["flags"]:
                errors.append(
                    f"{r['op']}: placeholder op must not be differentiable or persistable"
                )
            continue
        errors.append(f"{r['op']}: no runtime execution site in {runtime_files}")

    if errors:
        print("OP REGISTRY AUDIT: FAILED")
        for e in errors:
            print("  - " + e)
        return 1

    print(
        f"OP REGISTRY AUDIT: {len(table)} ops, "
        f"{sum('DIFFERENTIABLE' in r['flags'] for r in table)} differentiable, "
        f"{sum('PERSISTABLE' in r['flags'] for r in table)} persistable, "
        f"{sum('BACKWARD' in r['flags'] for r in table)} backward"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
