# Model format and interoperability

The v2 on-disk format and the ONNX paths in and out.

> Part of the V1.3-RC1 documentation set. The hub is the repository [README](../../README.md);
> the binding contract remains [KNOWN_LIMITATIONS.md](../../KNOWN_LIMITATIONS.md).

## Model Format

The active model format is **v2** (frozen since v11S; binary compatibility
guaranteed for v2 models written by v11S+; CRC32 integrity required by
default). The contract — magic, versions, flags, loader defenses,
legacy opt-in — is stated once in **`MANIFEST.md`**; the historical
direction note is `docs/v11A1_MODEL_FORMAT.md`.

## ONNX Interoperability

Lancius includes an experimental ONNX conversion workflow.

The current path is:

```text
PyTorch / ONNX model
        ↓
ONNX export (static batch)
        ↓
tools/onnx/onnx_to_lancius.py (strict)
        ↓
Lancius binary model
        ↓
Lancius C runtime execution
```

This workflow is intended for validation and interoperability testing.

It is not a general-purpose ONNX runtime.

Support is experimental and strict (violations raise; LeNet-class only;
converter writes v2 models). Operator scope and boundaries are stated once
in **`KNOWN_LIMITATIONS.md`**; the strictness record is `CHANGELOG.md`.

### Optional Python Dependencies

Core Lancius does not require Python.

Python is only needed for ONNX conversion and parity validation:

```bash
python3 -m pip install onnx onnxruntime numpy
```

PyTorch-based workflows additionally require PyTorch and torchvision.

### Example Workflow

Generate a pure ONNX model:

```bash
python3 tools/onnx/build_pure_onnx.py
```

or export a PyTorch LeNet-style model (static batch):

```bash
python3 tools/onnx/export_pytorch_onnx.py
```

Convert the ONNX model to a Lancius binary:

```bash
python3 tools/onnx/onnx_to_lancius.py datasets/samples/pytorch_lenet.onnx datasets/samples/pytorch_lenet.lancius
```

Run parity validation against ONNX Runtime (fails non-zero on divergence):

```bash
python3 tools/audit/audit_pytorch_parity.py
```

## safetensors Interoperability

`lancius_safetensors.h` (new in V1.3-RC1) reads and writes the standard
safetensors container — F64/F32/F16/BF16 and integer/bool dtypes — with
strict header validation (duplicate names, overlapping or out-of-bounds
ranges, unknown dtypes and size mismatches fail loud), and can bind a named
tensor straight into a graph INPUT node (`lancius_safetensors_bind_node`), so
pretrained weights need no Lancius-specific conversion step.

It is conversion-only: every tensor is read into a fresh FP64 buffer, so
there is no zero-copy view and no mmap of huge checkpoints. It moves
weights, not architectures — you still build the graph yourself. Boundaries:
`KNOWN_LIMITATIONS.md`.

