#!/usr/bin/env python3
"""Cross-language safetensors check.

The C audit proves the reader/writer against itself and hostile headers.
This script proves agreement with an INDEPENDENT implementation: it builds
a safetensors file from NumPy arrays with struct+json only (no Lancius code,
no third-party safetensors package), asks the C binary to read it, and
compares. Then it has C write a file and parses it back here.

Exit 0 iff both directions agree.
"""
import json
import os
import struct
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BIN = os.path.join(ROOT, "build", "bin", "audit_creation_ops")
OUT = os.path.join(ROOT, "temp", "audit", "safetensors")

DTYPES = {
    "F64": ("<f8", np.float64),
    "F32": ("<f4", np.float32),
    "F16": ("<f2", np.float16),
    "I64": ("<i8", np.int64),
    "I32": ("<i4", np.int32),
    "I16": ("<i2", np.int16),
    "I8": ("<i1", np.int8),
    "U8": ("<u1", np.uint8),
    "BOOL": ("|b1", np.bool_),
}


def to_f64(name, raw):
    """Independent conversion to float64, including BF16 (top 16 bits of F32)."""
    if name == "BF16":
        bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return bits.view(np.float32).astype(np.float64)
    dt, _ = DTYPES[name]
    return np.frombuffer(raw, dtype=dt).astype(np.float64)


def write_reference(path, tensors):
    """tensors: list of (name, dtype_name, np array). safetensors = 8-byte LE
    header length, JSON header, raw little-endian data."""
    header = {}
    payload = b""
    for name, dtype, arr in tensors:
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {
            "dtype": dtype,
            "shape": list(arr.shape),
            "data_offsets": [len(payload), len(payload) + len(raw)],
        }
        payload += raw
    js = json.dumps(header, separators=(",", ":")).encode()
    js += b" " * ((8 - len(js) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(js)))
        f.write(js)
        f.write(payload)


def parse_file(path):
    with open(path, "rb") as f:
        blob = f.read()
    (hlen,) = struct.unpack("<Q", blob[:8])
    header = json.loads(blob[8:8 + hlen])
    data = blob[8 + hlen:]
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        b, e = info["data_offsets"]
        out[name] = (info["dtype"], tuple(info["shape"]), data[b:e])
    return out


def main():
    if not os.path.exists(BIN):
        print(f"SAFETENSORS AUDIT: FAIL: missing {BIN} (run make)")
        return 1
    os.makedirs(OUT, exist_ok=True)
    fails = 0
    checks = 0

    def check(ok, what, detail=""):
        nonlocal fails, checks
        checks += 1
        if not ok:
            fails += 1
            print(f"  FAIL: {what} [{detail}]")

    rng = np.random.default_rng(20261210)
    f16vals = np.array([1.0, -2.0, 0.5, 2.0 ** -24, 65504.0], dtype=np.float16)
    tensors = [
        ("w_f64", "F64", rng.standard_normal((2, 3))),
        ("w_f32", "F32", rng.standard_normal(4).astype(np.float32)),
        ("w_f16", "F16", f16vals),
        ("ids", "I64", np.array([3, -7, 1 << 40], dtype=np.int64)),
        ("mask", "BOOL", np.array([True, False, True, True])),
    ]
    # BF16 has no NumPy dtype: emit the raw 16-bit patterns for 1.0, -2.0, 0.5.
    bf_bits = np.array([0x3F80, 0xC000, 0x3F00], dtype=np.uint16)
    ref = os.path.join(OUT, "reference.safetensors")
    write_reference(ref, tensors)
    # Append BF16 by hand (the helper above only writes NumPy dtypes).
    with open(ref, "rb") as f:
        blob = f.read()
    (hlen,) = struct.unpack("<Q", blob[:8])
    header = json.loads(blob[8:8 + hlen])
    payload = blob[8 + hlen:]
    header["w_bf16"] = {
        "dtype": "BF16",
        "shape": [3],
        "data_offsets": [len(payload), len(payload) + bf_bits.nbytes],
    }
    payload += bf_bits.tobytes()
    js = json.dumps(header, separators=(",", ":")).encode()
    js += b" " * ((8 - len(js) % 8) % 8)
    with open(ref, "wb") as f:
        f.write(struct.pack("<Q", len(js)))
        f.write(js)
        f.write(payload)

    proc = subprocess.run([BIN, "--read-safetensors", ref], capture_output=True, text=True)
    check(proc.returncode == 0, "C reads the NumPy-written file", proc.stderr.strip())
    got = {}
    for line in proc.stdout.splitlines():
        parts = line.split()
        if not parts or parts[0] != "TENSOR":
            continue
        name, dtype, rank = parts[1], parts[2], int(parts[3])
        shape = tuple(int(x) for x in parts[4:4 + rank])
        vals = np.array([float(x) for x in parts[4 + rank:]], dtype=np.float64)
        got[name] = (dtype, shape, vals)

    all_entries = [(n, d, np.asarray(a)) for n, d, a in tensors]
    for name, dtype, arr in all_entries:
        if name not in got:
            check(False, f"C returned {name}")
            continue
        gd, gs, gv = got[name]
        want = np.asarray(arr, dtype=np.float64).ravel()
        check(gd == dtype, f"{name} dtype", f"{gd} != {dtype}")
        check(gs == tuple(arr.shape), f"{name} shape", f"{gs} != {tuple(arr.shape)}")
        check(np.array_equal(gv, want), f"{name} values",
              f"{gv[:4]} != {want[:4]}")
    gd, gs, gv = got.get("w_bf16", ("", (), np.zeros(0)))
    want_bf = np.array([1.0, -2.0, 0.5])
    check(gd == "BF16" and gs == (3,) and np.array_equal(gv, want_bf),
          "BF16 read matches the bit pattern", f"{gd} {gs} {gv}")

    # Reverse direction: C writes, Python parses.
    cfile = os.path.join(OUT, "from_c.safetensors")
    proc = subprocess.run([BIN, "--write-safetensors-fixture", cfile],
                          capture_output=True, text=True)
    check(proc.returncode == 0, "C writes a fixture", proc.stderr.strip())
    if proc.returncode == 0:
        parsed = parse_file(cfile)
        expect = {
            "a": ("F64", (2, 2), np.array([1.5, -2.25, 3.0, 0.125])),
            "b": ("F32", (3,), np.array([0.5, -1.0, 2.0], dtype=np.float32)),
            "c": ("I32", (2,), np.array([7, -3], dtype=np.int32)),
            "d": ("U8", (4,), np.array([0, 1, 254, 255], dtype=np.uint8)),
        }
        check(set(parsed) == set(expect), "C file has exactly the fixture tensors",
              f"{sorted(parsed)}")
        for name, (dtype, shape, arr) in expect.items():
            if name not in parsed:
                continue
            gd, gs, raw = parsed[name]
            check(gd == dtype and gs == shape, f"C-written {name} dtype/shape",
                  f"{gd} {gs} != {dtype} {shape}")
            check(np.array_equal(to_f64(dtype, raw), arr.astype(np.float64)),
                  f"C-written {name} values")

    print(f"SAFETENSORS AUDIT: {checks} checks, {fails} failures")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
