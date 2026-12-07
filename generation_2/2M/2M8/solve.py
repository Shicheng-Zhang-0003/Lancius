#!/usr/bin/env python3
"""
2M8 — FORCED FDE cycle on the 2M6 dual-model chatbot. NO AFDE.

Hard modification of 2M6: the Asymmetric FDE gate (2M4/2M5: confidence
+ verdict fast-path that skips the revision loop) is REMOVED, and the
CU-discretion [VERIFY] tag flow (2M3/2M6) is REMOVED with it. Every
mathematical turn runs the old full FDE cycle, forced by the system:

    FETCH    CU draft answer (no tags; system extracts the claim)
    EXECUTE  ALU ensemble verdict + creation consistency — ALWAYS
    DECODE   accept iff verdict >= conformal sound threshold on a
             verifiable row; unverifiable fails closed after the
             single forced check
    WRITEBACK forced revision prompt (verdict + creation label +
             graph hint); loop, bounded, with cycle detection

Generative mode forces every candidate through the ALUs each round.
Judge-verified answers append to chat_verified.jsonl (2M3 store).
Creation is advisory (oracle label in revision prompts; MSE never
selects) — measured by scripts/stress_creation_alus_2m8.py before
this cycle was built around it.

Usage:
    python3 generation_2/2M/2M8/solve.py --chat
    python3 generation_2/2M/2M8/solve.py --chat --generate
    python3 generation_2/2M/2M8/solve.py --problem "gcd of 84 and 30?"
    python3 generation_2/2M/2M8/solve.py --problem "gcd of 84 and 30?" --generate
    python3 generation_2/2M/2M8/solve.py --list-algos

Chat commands: /help /quit /verify /create /generate /candidates /rounds
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
GEN2 = os.path.dirname(HERE)

sys.path.insert(0, os.path.join(GEN2, "2M1"))

from feature_extractor import (  # noqa: E402
    KNOWN_PROBLEMS, MU, SD, claimed_final_number, extract_features,
    match_algorithm, save_vector,
)

MODELS_DIR = os.path.join(HERE, "models")
ALU_PLUGIN = os.path.join(HERE, "plugin", "alu_verify_inprocess.so")
CREATE_PLUGIN = os.path.join(HERE, "plugin", "create_bridge.so")
GRAPH3D_PLUGIN = os.path.join(HERE, "plugin", "graph3d.so")
CPU_BIN = os.path.join(GEN2, "2M2", "bin", "cpu")
CREATE_MASK_COORDS = (53, 57, 61)

SOUND = 0.8
DEFAULT_OLLAMA_HOST = "localhost"
DEFAULT_OLLAMA_PORT = 11434
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"

# Canonical I7 corpus order == coord-58 id == bridge routing index.
FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]
FAMILY_ID = {name: i for i, name in enumerate(FAMILIES)}

ALGO_FAMILY = {
    "chain_rule": "calculus",
    "definite_integral": "calculus",
    "power_rule": "calculus",
    "product_rule": "calculus",
    "quotient_rule": "calculus",
    "arithmetic": "algebra",
    "arithmetic_series": "algebra",
    "binomial_expand": "algebra",
    "difference_of_squares": "algebra",
    "linear_solve": "algebra",
    "perfect_square_trinomial": "algebra",
    "quadratic_formula": "algebra",
    "sum_of_cubes": "algebra",
    "slope_from_points": "algebra",
    "substitution_system": "algebra",
    "poly_vector_zero": "algebra",
    "dot_product_3d": "linear_algebra",
    "gauss_2x2": "linear_algebra",
    "matrix_det_2x2": "linear_algebra",
    "euclid_gcd": "number_theory",
    "mod_pow_fast": "number_theory",
}

_CONFORMAL: dict = {}
try:
    with open(os.path.join(HERE, "conformal.json")) as _fh:
        _CONFORMAL = json.load(_fh)
except Exception:  # noqa: BLE001
    _CONFORMAL = {}


def sound_threshold(family: Optional[str] = None) -> float:
    per = _CONFORMAL.get("per_family", {}) if isinstance(_CONFORMAL, dict) else {}
    if family is not None and family in per:
        return float(per[family])
    if isinstance(_CONFORMAL, dict) and "global" in _CONFORMAL:
        return float(_CONFORMAL["global"])
    return SOUND


CU_SYSTEM = (
    "You are the Control Unit (CU) of a 2M8 von Neumann CPU running a "
    "FORCED FDE cycle. You draft answers; the system ALWAYS routes every "
    "mathematical claim through Lancius judgement ALUs (8 families x 8 "
    "clones) plus creation models that recreate masked answer predicates, "
    "and returns a verdict after every draft. Verification is not "
    "optional and not yours to schedule: never ask for it, never emit "
    "verification tags. Just answer briefly and correctly; the cycle "
    "will judge you and send you back to revise when you are wrong.\n"
    "\n"
    "YOUR RESPONSIBILITIES:\n"
    "1. Solve math problems when asked, briefly (about 150 words max).\n"
    "2. End EVERY mathematical reply with exactly one line:\n"
    "       Final answer: <value>\n"
    "   then stop. The system extracts that claimed value and forces it "
    "through the ALUs.\n"
    "3. If a reply revises an earlier answer, change the derivation or "
    "the value — do not repeat a rejected answer unchanged.\n"
    "4. The verdict scale is [-1, 1]: +1 = fully valid, 0 = uncertain, "
    "-1 = invalid. Acceptance needs the conformal sound threshold.\n"
    "\n"
    "CREATION:\n"
    "- When asked to create an object with a prescribed root, zero or "
    "value, build it in factored form so the property holds by "
    "construction — e.g. a factor (t - t0) forces a zero at t=t0 — then "
    "check by substitution. Never reuse components that do not satisfy "
    "the constraint.\n"
    "- End creation answers with 'Final answer: <the created object or "
    "its defining value>' so the cycle can judge the claim.\n"
    "\n"
    "Example of correct behavior:\n"
    "  User: Solve 2x + 3 = 7\n"
    "  Qwen: 2x = 4, so x = 2.\n"
    "          Final answer: 2\n"
    "  (System returns the ALU verdict and, if invalid, sends Qwen back "
    "to revise. If the verdict says unverifiable, no verifier covers "
    "that problem type — keep a sound answer; revise only for a real "
    "error you find.)\n"
    "\n"
    "Be conversational for non-math chat. For mathematics: brief "
    "derivation, one Final answer line, stop — the FDE cycle does the "
    "rest."
)

# ---------------------------------------------------------------------------
# Ollama client (2M3 protocol)
# ---------------------------------------------------------------------------

class OllamaClient:
    def __init__(self, host: str = DEFAULT_OLLAMA_HOST,
                 port: int = DEFAULT_OLLAMA_PORT,
                 model: str = DEFAULT_OLLAMA_MODEL):
        self.host = host
        self.port = port
        self.model = model
        self.base = f"http://{host}:{port}"

    def available(self) -> tuple[bool, list[str]]:
        try:
            req = urllib.request.Request(f"{self.base}/api/tags")
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read())
            models = [m.get("name", "") for m in data.get("models", [])]
            return self.model in models, models
        except Exception:
            return False, []

    def generate(self, messages: list[dict], max_tokens: int = 512,
                 temperature: float = 0.0) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": temperature},
        }
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"{self.base}/api/chat", data=data,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                result = json.loads(resp.read())
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot connect to Ollama at {self.base}. "
                f"Is Ollama running? Try: ollama serve\nUnderlying error: {exc}"
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Ollama request failed: {exc}") from exc
        return result.get("message", {}).get("content", "") or ""


# ---------------------------------------------------------------------------
# Judgement ensemble (2M5 in-process bridge) + creation bridge
# ---------------------------------------------------------------------------

@dataclass
class AluResult:
    family: str
    verdict: Optional[float]
    verdicts: list[float] = field(default_factory=list)
    probs: list = field(default_factory=list)  # per-clone [5] class probs when bridge supports
    confidence: float = 0.0
    ms: float = 0.0
    mode: str = "inprocess"
    create_mse: Optional[float] = None
    create_label: Optional[int] = None


def clones_are_aliases(models_dir: str) -> bool:
    for fam in FAMILIES:
        seen = set()
        for c in range(1, 9):
            path = os.path.join(models_dir, f"alu_{fam}_clone{c}.lancius")
            if not os.path.exists(path):
                return False
            seen.add(os.path.realpath(path))
        if len(seen) != 1:
            return False
    return True


def combine_logopinion(verdicts: list[float], median_fallback: float) -> float:
    if not verdicts or max(verdicts) - min(verdicts) < 1e-9:
        return median_fallback
    logits = []
    for v in verdicts:
        p = min(max((float(v) + 1.0) / 2.0, 1e-6), 1.0 - 1e-6)
        logits.append(float(np.log(p / (1.0 - p))))
    p = 1.0 / (1.0 + float(np.exp(-np.mean(logits))))
    return 2.0 * p - 1.0


def fisher_rao_distance(p, q) -> float:
    """Fisher-Rao distance between two class-posterior vectors on the
    probability simplex: d = (2/pi) arccos(sum sqrt(p_i q_i))."""
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, None)
    q = np.clip(np.asarray(q, dtype=np.float64), 0.0, None)
    bc = float(np.sum(np.sqrt(p * q)))
    return (2.0 / np.pi) * float(np.arccos(min(1.0, max(0.0, bc))))


class AluEnsemble:
    """2M5 judgement clones via the in-process bridge (alias-aware)."""

    def __init__(self, models_dir: str = MODELS_DIR,
                 plugin_path: str = ALU_PLUGIN,
                 shared_clones: Optional[bool] = None, verbose: bool = True):
        self.models_dir = models_dir
        self.lib = None
        self.mode = "inprocess"
        if shared_clones is None:
            shared_clones = clones_are_aliases(models_dir)
        self.shared_clones = shared_clones
        lib = ctypes.CDLL(plugin_path)
        lib.lancius_verify_one.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float)]
        lib.lancius_verify_one.restype = ctypes.c_int
        lib.lancius_verify_ensemble.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_float)]
        lib.lancius_verify_ensemble.restype = ctypes.c_int
        if hasattr(lib, "lancius_verify_ensemble_probs"):
            lib.lancius_verify_ensemble_probs.argtypes = [
                ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int,
                ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.lancius_verify_ensemble_probs.restype = ctypes.c_int
        lib.lancius_verify_cleanup.argtypes = []
        lib.lancius_verify_cleanup.restype = None
        init = lib.lancius_verify_init_shared if shared_clones else lib.lancius_verify_init
        init.argtypes = [ctypes.c_char_p]
        init.restype = ctypes.c_int
        t0 = time.time()
        rc = init(models_dir.encode("utf-8"))
        if rc != 0:
            raise RuntimeError(
                f"lancius_verify_init({models_dir}) returned {rc}; "
                f"run scripts/prepare_2m6.sh")
        self.lib = lib
        if verbose:
            print(f"[2M6] judgement ensemble ready in {time.time()-t0:.1f}s "
                  f"({'shared' if shared_clones else 'independent'} clones)")

    def verify(self, family: str, vec: np.ndarray) -> AluResult:
        if family not in FAMILY_ID:
            raise ValueError(f"unknown family: {family}")
        t0 = time.time()
        arr = np.ascontiguousarray(vec, dtype=np.float64)
        ptr = (ctypes.c_double * len(arr))(*arr.tolist())
        median = ctypes.c_double(0.0)
        verdicts = (ctypes.c_double * 8)()
        conf = ctypes.c_float(0.0)
        probs_list = []
        if hasattr(self.lib, "lancius_verify_ensemble_probs"):
            probs_buf = (ctypes.c_double * 40)()
            rc = self.lib.lancius_verify_ensemble_probs(
                FAMILY_ID[family], ptr, len(arr), probs_buf,
                verdicts, ctypes.byref(median))
            if rc == 0:
                probs_list = [[float(probs_buf[c * 5 + k]) for k in range(5)]
                              for c in range(8)]
        else:
            rc = self.lib.lancius_verify_ensemble(
                FAMILY_ID[family], ptr, len(arr), ctypes.byref(median),
                verdicts, ctypes.byref(conf))
        ms = (time.time() - t0) * 1000.0
        if rc != 0:
            return AluResult(family, None, ms=ms, mode=self.mode)
        vs = [float(v) for v in verdicts]
        return AluResult(family, combine_logopinion(vs, float(median.value)),
                         verdicts=vs, probs=probs_list,
                         confidence=float(conf.value),
                         ms=ms, mode=self.mode)

    def close(self) -> None:
        if self.lib is not None:
            try:
                self.lib.lancius_verify_cleanup()
            except Exception:  # noqa: BLE001
                pass
            self.lib = None


_C_ORACLE = None
try:
    _olib = ctypes.CDLL(CREATE_PLUGIN)
    _olib.lancius_oracle_label.argtypes = [ctypes.POINTER(ctypes.c_double)]
    _olib.lancius_oracle_label.restype = ctypes.c_int
    _C_ORACLE = _olib.lancius_oracle_label
except Exception:  # noqa: BLE001
    _C_ORACLE = None


def _oracle_label_raw(raw: np.ndarray) -> int:
    """Exact sparse-label oracle on a RAW row (C implementation when
    available -- lancius_oracle_label in create_bridge.c -- else the
    identical Python predicate logic below)."""
    if _C_ORACLE is not None:
        arr = np.ascontiguousarray(raw, dtype=np.float64)
        if len(arr) >= 65:
            ptr = (ctypes.c_double * 65)(*arr[:65].tolist())
            return int(_C_ORACLE(ptr))

    def at(i: int) -> float:
        return float(raw[i]) if i < len(raw) else 0.0
    if at(55) >= 0.5:
        return 2
    if at(50) < 0.5:
        return 0
    if at(59) >= 0.5:
        if at(53) < 0.5:
            return 1
        return 3 if at(57) > 0.5 else 4
    if at(53) < 0.5:
        return 1 if (at(60) >= 0.5 and at(61) < 0.5) else 4
    return 3 if (at(57) > 0.5 and at(61) < 0.5) else 4


class CreateBridge:
    """2M5 creation models (inpainting) via plugin/create_bridge.so."""

    def __init__(self, models_dir: str = MODELS_DIR,
                 plugin_path: str = CREATE_PLUGIN, verbose: bool = True):
        self.lib = None
        self.models_dir = models_dir
        try:
            lib = ctypes.CDLL(plugin_path)
            lib.lancius_create_init.argtypes = [ctypes.c_char_p]
            lib.lancius_create_init.restype = ctypes.c_int
            lib.lancius_create_run.argtypes = [
                ctypes.c_int, ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double)]
            lib.lancius_create_run.restype = ctypes.c_int
            lib.lancius_create_cleanup.argtypes = []
            lib.lancius_create_cleanup.restype = None
            rc = lib.lancius_create_init(models_dir.encode("utf-8"))
            if rc != 0:
                raise RuntimeError(f"lancius_create_init returned {rc}")
            self.lib = lib
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"[2M6] creation bridge unavailable ({exc}); "
                      f"judge-only mode", file=sys.stderr)
            self.lib = None

    @property
    def available(self) -> bool:
        return self.lib is not None

    def create(self, family: str, raw65: np.ndarray) -> Optional[np.ndarray]:
        if self.lib is None or family not in FAMILY_ID:
            return None
        arr = np.ascontiguousarray(raw65, dtype=np.float64)
        inp = (ctypes.c_double * 65)(*arr.tolist())
        out = (ctypes.c_double * 65)()
        rc = self.lib.lancius_create_run(FAMILY_ID[family], inp, out)
        if rc != 0:
            return None
        return np.array([out[i] for i in range(65)], dtype=np.float64)

    def consistency(self, family: str, vec_norm: np.ndarray):
        if self.lib is None:
            return None, None, None
        raw = np.asarray(vec_norm, dtype=np.float64) * SD + MU
        created = self.create(family, raw)
        if created is None:
            return None, None, None
        mse = float(np.mean([(created[c] - raw[c]) ** 2
                             for c in CREATE_MASK_COORDS]))
        return mse, _oracle_label_raw(created), created

    def close(self) -> None:
        if self.lib is not None:
            try:
                self.lib.lancius_create_cleanup()
            except Exception:  # noqa: BLE001
                pass
            self.lib = None


# ---------------------------------------------------------------------------
# Graph3D translation (2M4 plugin): encode/decode/traverse via 2M2 CPU
# ---------------------------------------------------------------------------

class Graph3dCoord(ctypes.Structure):
    _fields_ = [("x", ctypes.c_int32), ("y", ctypes.c_int32),
                ("z", ctypes.c_int32)]


class Graph3dBridge:
    """Feature <-> coordinate translation + traversal (2M4 plugin).

    Sampling inside the plugin runs VERIFYALL through the 2M2 CPU
    binary; LANCIUS_CPU_BIN / LANCIUS_MODELS_DIR env override the
    defaults (2M6 sets them to its own cpu/models at construction).
    """

    def __init__(self, plugin_path: str = GRAPH3D_PLUGIN,
                 cpu_bin: str = CPU_BIN, models_dir: str = MODELS_DIR,
                 enabled: bool = True):
        self.enabled = False
        self.lib = None
        if not enabled or not os.path.exists(plugin_path):
            return
        if not os.path.isfile(cpu_bin):
            print(f"[2M6] graph3d disabled: CPU binary missing at {cpu_bin}",
                  file=sys.stderr)
            return
        os.environ["LANCIUS_CPU_BIN"] = cpu_bin
        os.environ["LANCIUS_MODELS_DIR"] = models_dir
        try:
            lib = ctypes.CDLL(plugin_path)
            lib.graph3d_encode.argtypes = [
                ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
                ctypes.POINTER(Graph3dCoord)]
            lib.graph3d_encode.restype = None
            lib.graph3d_decode.argtypes = [
                ctypes.POINTER(Graph3dCoord),
                ctypes.POINTER(ctypes.c_double), ctypes.c_size_t]
            lib.graph3d_decode.restype = None
            lib.graph3d_traverse.argtypes = [
                ctypes.POINTER(Graph3dCoord), ctypes.POINTER(ctypes.c_double),
                ctypes.c_size_t, ctypes.POINTER(Graph3dCoord),
                ctypes.POINTER(ctypes.c_float), ctypes.c_int]
            lib.graph3d_traverse.restype = ctypes.c_double
            lib.graph3d_generate.argtypes = [
                ctypes.POINTER(Graph3dCoord), ctypes.POINTER(ctypes.c_double),
                ctypes.c_size_t, ctypes.POINTER(Graph3dCoord),
                ctypes.POINTER(ctypes.c_double), ctypes.c_size_t, ctypes.c_int]
            lib.graph3d_generate.restype = ctypes.c_double
            self.lib = lib
            self.enabled = True
        except Exception as exc:  # noqa: BLE001
            print(f"[2M6] graph3d unavailable ({exc})", file=sys.stderr)
            self.enabled = False


    def set_inprocess_verifier(self, alus) -> bool:
        """Register the in-process judge ensemble as the plugin's
        VERIFYALL backend, replacing per-sample CPU subprocess calls
        (~1-2 s/sample) with ~60 ms judge calls. Returns False when
        the plugin predates the callback API (subprocess fallback)."""
        if not self.enabled or self.lib is None:
            return False
        fn = getattr(self.lib, "graph3d_set_verify_callback", None)
        if fn is None:
            return False
        CB = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.POINTER(ctypes.c_double),
                              ctypes.c_size_t, ctypes.c_char_p, ctypes.c_void_p)

        def _cb(feat_ptr, dim, fam_bytes, _ctx):
            try:
                arr = np.ctypeslib.as_array(feat_ptr, shape=(dim,)).copy()
                fam = fam_bytes.decode() if fam_bytes else "algebra"
                r = alus.verify(fam, arr)
                return float(r.verdict) if r.verdict is not None else 0.0
            except Exception:  # noqa: BLE001 - callback must not raise into C
                return 0.0

        self._verify_cb = CB(_cb)  # keep alive for the plugin's lifetime
        fn.argtypes = [CB, ctypes.c_void_p]
        fn.restype = None
        fn(self._verify_cb, None)
        self.inprocess = True
        return True

    def _ptr(self, vec: np.ndarray):
        arr = np.ascontiguousarray(vec, dtype=np.float64)
        return (ctypes.c_double * len(arr))(*arr.tolist())

    def encode(self, vec_norm: np.ndarray) -> tuple[int, int, int]:
        c = Graph3dCoord()
        self.lib.graph3d_encode(self._ptr(vec_norm), len(vec_norm),
                                ctypes.byref(c))
        return int(c.x), int(c.y), int(c.z)

    def decode(self, coord: tuple[int, int, int]) -> np.ndarray:
        out = (ctypes.c_double * 65)()
        self.lib.graph3d_decode(
            ctypes.byref(Graph3dCoord(*coord)), out, 65)
        return np.array([out[i] for i in range(65)], dtype=np.float64)

    def traverse(self, start: tuple[int, int, int], vec_norm: np.ndarray):
        sc = Graph3dCoord(*start)
        best = Graph3dCoord()
        conf = ctypes.c_float(0.0)
        v = self.lib.graph3d_traverse(
            ctypes.byref(sc), self._ptr(vec_norm), len(vec_norm),
            ctypes.byref(best), ctypes.byref(conf), 10)
        return float(v), (int(best.x), int(best.y), int(best.z))

    def guided_revision(self, alus: AluEnsemble, family: str,
                        vec_norm: np.ndarray):
        """Traverse from the candidate's coordinate to a valid region,
        decode the best coordinate, and judge the created pattern.
        Returns (judge_verdict, created_vec, oracle_label, best_v)."""
        start = self.encode(vec_norm)
        best_v, best_coord = self.traverse(start, vec_norm)
        created = self.decode(best_coord)
        res = alus.verify(family, created)
        return res.verdict, created, _oracle_label_raw(
            created * SD + MU), best_v


# ---------------------------------------------------------------------------
# Canonical problem resolution + feature building (2M3 flow, 2M5 extractor)
# ---------------------------------------------------------------------------

def resolve_canonical(problem: str) -> Optional[str]:
    def _norm(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()

    if problem in KNOWN_PROBLEMS:
        return problem
    text = _norm(problem)
    candidates = [text]
    for prefix in (
        "solve for x ", "solve for ", "solve ", "what is the ", "what is ",
        "find the ", "find ", "calculate ", "compute ", "evaluate ",
    ):
        if text.startswith(prefix):
            candidates.append(text[len(prefix):])
    candidates.extend(c.rstrip(" ?") for c in list(candidates))
    keys = {_norm(key): key for key in KNOWN_PROBLEMS}
    for cand in candidates:
        if cand in keys:
            return keys[cand]
    matches = [(len(k), key) for k, key in keys.items() if k and k in text]
    if matches:
        return max(matches)[1]
    return None


def canonical_info(canonical: Optional[str]):
    if canonical is None or canonical not in KNOWN_PROBLEMS:
        return None, None, None
    algo_name, params = KNOWN_PROBLEMS[canonical]
    family = ALGO_FAMILY.get(algo_name, "algebra")
    return algo_name, params, family


def build_feature_vec(canonical: Optional[str], problem: str,
                      candidate: str, family: str):
    algo_name, params, fam_hint = canonical_info(canonical)
    if algo_name is not None and params is not None:
        vec = extract_features(canonical, candidate, family,
                               algo_name, params)
    else:
        vec = extract_features(problem, candidate, family)
    return vec, algo_name, params


def _verify(alus: AluEnsemble, creates: Optional[CreateBridge],
            canonical: Optional[str], problem: str, candidate: str,
            family: str) -> tuple[AluResult, np.ndarray]:
    vec, _algo, _params = build_feature_vec(canonical, problem, candidate, family)
    result = alus.verify(family, vec)
    if creates is not None and creates.available and result.verdict is not None:
        mse, lab, _created = creates.consistency(family, vec)
        result.create_mse = mse
        result.create_label = lab
    return result, vec


def _is_missing(vec: np.ndarray) -> bool:
    """True when coord 55 marks the row unverifiable (fail-closed).
    Unverifiable is not invalid: no guided-revision hint should fire."""
    return float(vec[55] * SD[55] + MU[55]) > 0.5


def _guided_hint(graph: Optional[Graph3dBridge], alus: AluEnsemble,
                 family: str, vec: np.ndarray) -> str:
    """Graph-guided revision hint (pattern-level; no answer leak)."""
    if graph is None or not graph.enabled or _is_missing(vec):
        return ""
    try:
        gv, _created, lab, best_v = graph.guided_revision(alus, family, vec)
    except Exception:  # noqa: BLE001
        return ""
    return (f" Graph search found a pattern region with verdict "
            f"{gv:+.3f} (oracle label {lab}); revise toward a derivation "
            f"with that structure.")


# ---------------------------------------------------------------------------
# Generative solve: multiple candidates (2M3 flow, bug-fixed)
# ---------------------------------------------------------------------------

def generate_multiple_answers(llm: OllamaClient, problem: str,
                              n_candidates: int = 3) -> list[str]:
    prompt = (
        f"Problem: {problem}\n\n"
        f"Generate {n_candidates} different possible answers. For each answer, "
        f"provide a brief derivation and end with 'Candidate N: <answer>'. "
        f"Be creative and try different approaches."
    )
    messages = [
        {"role": "system", "content": CU_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    response = llm.generate(messages, max_tokens=256)
    candidates = []
    for line in response.splitlines():
        m = re.match(r"Candidate\s+\d+:\s*(.+)", line, re.IGNORECASE)
        if m:
            candidates.append(m.group(1).strip())
    if not candidates:
        for line in response.splitlines():
            m = re.search(r"Final answer:\s*(.+)", line, re.IGNORECASE)
            if m:
                candidates.append(m.group(1).strip())
    return candidates[:n_candidates]


# ---------------------------------------------------------------------------
# CU turn processing (2M3 conversational verify-revise loop)
# ---------------------------------------------------------------------------

def record_verified(store, problem, family, answer, verdict, source):
    """Append a verified-correct answer to the session store (2M3's
    documented self-improvement data: only answers the judge accepted
    at/above the sound threshold on a verifiable row are stored)."""
    if store is None:
        return
    # Store the extracted claimed value, not raw CU prose: the
    # (problem -> claimed answer) pair is the supervised signal.
    claimed = claimed_final_number(answer)
    if claimed is not None:
        answer = str(claimed)
    store.append({
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "problem": problem,
        "family": family,
        "answer": answer,
        "verdict": round(float(verdict), 4),
        "source": source,
    })


def _is_math_turn(problem: str) -> bool:
    """Forced FDE applies to mathematical turns. Conversational turns
    (greetings, meta-chat) take a single plain CU reply — forcing ALU
    cycles on them would burn rounds demanding a Final answer."""
    if any(ch.isdigit() for ch in problem):
        return True
    low = problem.lower()
    keys = ("solve", "equation", "quadratic", "vector", "gcd", "slope",
            "integral", "derivative", "factor", "root", "zero",
            "probability", "triangle", "angle", "matrix", "determinant",
            "series", "polygon", "polynomial", "limit", "theorem")
    return any(k in low for k in keys)


def _forced_family(canonical: Optional[str], problem: str) -> str:
    """System-side family routing (no CU discretion): canonical hint,
    else the deterministic keyword matcher, else algebra."""
    _algo, _params, fam_hint = canonical_info(canonical)
    if fam_hint:
        return fam_hint
    algo = match_algorithm(problem)
    if algo and algo in ALGO_FAMILY:
        return ALGO_FAMILY[algo]
    return "algebra"


def fde_turn(llm: OllamaClient, alus: AluEnsemble,
             creates: Optional[CreateBridge],
             graph: Optional[Graph3dBridge],
             messages: list[dict],
             max_rounds: int = 3,
             generate_multiple: bool = False,
             max_candidates: int = 3,
             verified: Optional[list] = None,
             max_tokens: int = 1024) -> tuple[str, list[dict], dict]:
    """One chat turn under the FORCED FDE cycle (2M8; no AFDE gate).

    FETCH:   CU draft (or N candidates in generative mode).
    EXECUTE: forced ALU verdict + creation consistency on every draft,
             every round — never skipped, never CU-optional.
    DECODE:  accept iff verdict >= conformal sound threshold on a
             verifiable row (coord55 clear). Unverifiable rows fail
             closed (never accepted) but first get ONE forced
             self-check revision round: the CU must substitute the
             prescribed values into every component/condition and fix
             any failure before the draft is released as UNVERIFIABLE.
             (Transcript hole: <t-5, 1> shipped unchallenged.)
    WRITEBACK: forced revision prompt (verdict + creation label +
             graph hint when available); loops to EXECUTE.

    Returns (final_text, messages, result) where result carries
    status in {accepted, invalid, unverifiable, no-claim,
    conversational}, the final verdict/family/claimed value, and the
    number of EXECUTE rounds used. The returned text ends with an
    explicit [FDE: ...] status line for mathematical turns.
    """
    users = [m for m in messages if m["role"] == "user"]
    problem = users[-1]["content"] if users else ""
    canonical = resolve_canonical(problem)
    family = _forced_family(canonical, problem)
    thr = sound_threshold(family)
    result = {"status": "invalid", "verdict": None, "family": family,
              "claimed": None, "rounds": 0, "accepted": False}

    if not _is_math_turn(problem):
        draft = llm.generate(messages, max_tokens=max_tokens)
        messages.append({"role": "assistant", "content": draft})
        result["status"] = "conversational"
        return draft, messages, result

    visited: set = set()
    # R1: sequential evidence ledger over claimed values (generative
    # mode). Repeated borderline claims must accumulate LLR past the
    # Wald boundary A=log((1-beta)/alpha)=4.50 (alpha=.01,beta=.10)
    # before acceptance; first occurrences and saturated verdicts
    # keep the fast accept path.
    ledger: dict = {}
    claim_counts: dict = {}
    self_checked = False
    best_v = -2.0
    best_cand: Optional[str] = None
    last_draft = ""
    gen_context = problem

    def finish(final_text: str, status: str) -> tuple[str, list[dict], dict]:
        result["status"] = status
        result["accepted"] = (status == "accepted")
        if not messages or messages[-1].get("content") != final_text:
            messages.append({"role": "assistant", "content": final_text})
        return final_text, messages, result

    for rnd in range(1, max_rounds + 1):
        result["rounds"] = rnd

        if generate_multiple:
            answers = generate_multiple_answers(llm, gen_context,
                                                max_candidates)
            last_draft = "\n".join(f"Candidate {i+1}: {c}"
                                   for i, c in enumerate(answers)) \
                or "(no candidates generated)"
            if not answers:
                print(f"    FDE execute r{rnd}: no candidates produced")
                if rnd == max_rounds:
                    result["status"] = "no-claim"
                    return finish(last_draft + "\n[FDE: NOT ACCEPTED "
                                  "(no candidates)]", "no-claim")
                messages.append({"role": "assistant", "content": last_draft})
                messages.append({"role": "user", "content": (
                    "\n\n[FDE] No usable candidates were produced. "
                    "Generate fresh candidate answers, each ending with "
                    "'Candidate N: <answer>'."
                )})
                gen_context = problem
                continue
            judged = []
            for cand in answers:
                r, vec = _verify(alus, creates, canonical, problem,
                                 cand, family)
                v = r.verdict if r.verdict is not None else -2.0
                cm = (f" create_mse={r.create_mse:.4f} "
                      f"created_oracle={r.create_label}"
                      if r.create_mse is not None else "")
                ckey = claimed_final_number(cand)
                ckey = str(ckey) if ckey is not None else None
                if ckey is not None and v > -1.5:
                    _p = min(max((v + 1.0) / 2.0, 1e-4), 1.0 - 1e-4)
                    _lg = max(-4.5, min(4.5, float(np.log(_p / (1.0 - _p)))))
                    ledger[ckey] = ledger.get(ckey, 0.0) + _lg
                    claim_counts[ckey] = claim_counts.get(ckey, 0) + 1
                    cm += f" llr[{ckey}]={ledger[ckey]:+.2f}"
                print(f"    FDE execute r{rnd} ({family}) "
                      f"cand={cand[:40]!r} verdict={v:+.3f}{cm}")
                judged.append((v, cand, r, vec))
            v, cand, r, vec = max(judged, key=lambda t: t[0])
            claimed = claimed_final_number(cand)
            result["verdict"] = r.verdict
            result["claimed"] = str(claimed) if claimed is not None else None
            if v > best_v:
                best_v, best_cand = v, cand
            missing = _is_missing(vec)
            if missing:
                if not self_checked and rnd < max_rounds:
                    self_checked = True
                    print(f"    FDE execute r{rnd}: unverifiable — "
                          f"forced self-check round")
                    messages.append({"role": "assistant",
                                     "content": last_draft})
                    messages.append({"role": "user", "content": (
                        "\n\n[FDE] These candidates could not be "
                        "ALU-verified (no verifier covers this problem "
                        "type), so none is accepted. Re-check every "
                        "candidate yourself: substitute the prescribed "
                        "values into EVERY component/condition and fix "
                        "any failure. Then propose fresh candidates."
                    )})
                    gen_context = (f"{problem}\n\n[Previous candidates "
                                   f"were unverifiable. Substitute the "
                                   f"prescribed values into every "
                                   f"component/condition, fix failures, "
                                   f"propose fresh candidates.]")
                    continue
                return finish(
                    f"Final answer: {cand}\n[FDE: UNVERIFIABLE "
                    f"(forced check verdict {v:+.3f}; no verifier covers "
                    f"this problem type — answer NOT accepted)]",
                    "unverifiable")
            _bkey = str(claimed) if claimed is not None else None
            _sprt_ok = (claim_counts.get(_bkey, 0) <= 1
                        or ledger.get(_bkey, 0.0) >= 4.5 or v >= 0.999)
            if v >= thr and _sprt_ok:
                record_verified(verified, problem, family, cand, v,
                                "generate")
                return finish(
                    f"Final answer: {cand}\n[FDE: ACCEPTED verdict="
                    f"{v:+.3f} family={family} rounds={rnd}]", "accepted")
            key = (str(claimed), family)
            if key in visited:
                print(f"    FDE cycle detected ({key[0]!r}); stopping")
                break
            visited.add(key)
            if rnd == max_rounds:
                break
            hint = _guided_hint(graph, alus, family, vec)
            messages.append({"role": "assistant", "content": last_draft})
            messages.append({"role": "user", "content": (
                f"\n\n[FDE verdict: best candidate '{cand}' judged "
                f"{v:+.3f} (sound threshold {thr:.3f}); creation oracle "
                f"label {r.create_label}.{hint} Generate fresh candidate "
                f"answers by different approaches.]"
            )})
            gen_context = (f"{problem}\n\n[Previous candidates were "
                           f"judged invalid (best verdict {v:+.3f}). "
                           f"Try different approaches.]")
            continue

        # --- single-draft forced cycle ---
        draft = llm.generate(messages, max_tokens=max_tokens)
        last_draft = draft
        claimed = claimed_final_number(draft)
        if claimed is None:
            print(f"    FDE execute r{rnd}: no claimed final answer "
                  f"extractable — forced revision")
            if rnd == max_rounds:
                result["status"] = "no-claim"
                return finish(draft + "\n[FDE: NOT ACCEPTED (no claimed "
                              "final answer could be extracted)]", "no-claim")
            messages.append({"role": "assistant", "content": draft})
            messages.append({"role": "user", "content": (
                "\n\n[FDE] No final answer could be extracted from your "
                "reply. Restate your result and end with exactly one "
                "line: Final answer: <value>. Then stop."
            )})
            continue
        r, vec = _verify(alus, creates, canonical, problem, draft, family)
        v = r.verdict if r.verdict is not None else -2.0
        cm = (f" create_mse={r.create_mse:.4f} "
              f"created_oracle={r.create_label}"
              if r.create_mse is not None else "")
        print(f"    FDE execute r{rnd} ({family}) verdict={v:+.3f} "
              f"thr={thr:.3f}{cm} ({r.ms:.0f}ms)")
        result["verdict"] = r.verdict
        result["claimed"] = str(claimed)
        if v > best_v:
            best_v, best_cand = v, str(claimed)
        missing = _is_missing(vec)
        if missing:
            if not self_checked and rnd < max_rounds:
                self_checked = True
                print(f"    FDE execute r{rnd}: unverifiable — "
                      f"forced self-check round")
                messages.append({"role": "assistant", "content": draft})
                messages.append({"role": "user", "content": (
                    "\n\n[FDE] Your answer could not be ALU-verified "
                    "(no verifier covers this problem type), so it is "
                    "NOT accepted yet. Before keeping it, re-check it "
                    "yourself: substitute the prescribed values into "
                    "EVERY component/condition of the problem and "
                    "verify each step; fix anything that fails. Then "
                    "resubmit ending with 'Final answer: <value>' "
                    "(keep the same answer only if the full check "
                    "passes)."
                )})
                continue
            return finish(
                draft + f"\n[FDE: UNVERIFIABLE (forced check verdict "
                        f"{v:+.3f}; no verifier covers this problem "
                        f"type — answer NOT accepted)]", "unverifiable")
        if v >= thr:
            record_verified(verified, problem, family, draft, v, "fde")
            return finish(
                draft + f"\n[FDE: ACCEPTED verdict={v:+.3f} "
                        f"family={family} rounds={rnd}]", "accepted")
        key = (str(claimed), family)
        if key in visited:
            print(f"    FDE cycle detected ({key[0]!r}); stopping")
            break
        visited.add(key)
        if rnd == max_rounds:
            break
        hint = _guided_hint(graph, alus, family, vec)
        messages.append({"role": "assistant", "content": draft})
        messages.append({"role": "user", "content": (
            f"\n\n[FDE verdict: your answer {claimed} was judged "
            f"{v:+.3f} (sound threshold {thr:.3f}); creation recreated "
            f"oracle label {r.create_label}.{hint} Revise the answer or "
            f"the derivation, then end with 'Final answer: <value>'.]"
        )})

    # Rounds exhausted (or cycle): release best-seen, marked NOT ACCEPTED.
    result["verdict"] = best_v if best_v > -2.0 else None
    if generate_multiple and best_cand is not None:
        final = (f"Final answer: {best_cand}\n[FDE: NOT ACCEPTED "
                 f"verdict={best_v:+.3f} family={family} "
                 f"rounds={result['rounds']}]")
    else:
        final = (last_draft + f"\n[FDE: NOT ACCEPTED verdict="
                 f"{best_v:+.3f} family={family} "
                 f"rounds={result['rounds']}]")
    return finish(final, "invalid")


# ---------------------------------------------------------------------------
# Chatbot REPL (2M3 shape)
# ---------------------------------------------------------------------------

def chat_mode(llm: OllamaClient, alus: AluEnsemble,
              creates: Optional[CreateBridge],
              graph: Optional[Graph3dBridge],
              generative: bool = False, max_candidates: int = 3,
              max_rounds: int = 3, session_log: str = "",
              max_tokens: int = 1024) -> int:
    print("=" * 60)
    print("2M8 Forced-FDE Chatbot — Ollama CU + dual ALUs + graph3d (no AFDE)")
    print(f"  Model: {llm.model}")
    print(f"  Host:  {llm.base}")
    print(f"  ALUs:  64 judgement clones (8x8) + 8 creation models, in-process")
    print(f"  Graph: {'enabled (2M4 translation)' if graph and graph.enabled else 'disabled'}")
    print(f"  Cycle: FORCED FDE every mathematical turn (no CU discretion, "
          f"no fast path)")
    print(f"  Mode:  {'GENERATIVE (multi-candidate)' if generative else 'single-draft'}"
          f"  candidates={max_candidates} rounds={max_rounds}")
    print(f"  Log:   verified answers -> {session_log or '(none)'}")
    print("=" * 60)
    print()
    print("Commands:")
    print("  /help, ?          Show this help")
    print("  /quit, /exit      Exit the chatbot")
    print("  /verify <fam> <ans>  Diagnostic: run ALU ensemble once")
    print("  /create <fam> <ans>  Diagnostic: creation consistency check")
    print("  /generate         Toggle generative (multi-candidate) mode")
    print("  /generate <text>  One generative solve for <text>")
    print("  /candidates <n>   Candidates per generative turn (1-6)")
    print("  /rounds <n>       Forced FDE cycles per turn (1-5)")
    print()
    print("Every mathematical reply from Qwen is forced through the ALUs:")
    print("the system extracts its Final answer, judges it (plus creation")
    print("consistency), accepts only on a sound verdict, and otherwise")
    print("sends Qwen back to revise — up to the round limit. Replies end")
    print("with an [FDE: ACCEPTED|NOT ACCEPTED|UNVERIFIABLE] status line.")
    print("Judge-verified answers are stored to the session log as")
    print("training data for future self-improvement (2M3 design).")
    print()

    messages = [{"role": "system", "content": CU_SYSTEM}]
    last_problem: Optional[str] = None
    verified: list = []
    flushed = 0

    def flush_records() -> int:
        nonlocal flushed
        new = len(verified) - flushed
        if new <= 0:
            return 0
        if session_log:
            try:
                with open(session_log, "a") as fh:
                    for rec in verified[flushed:]:
                        fh.write(json.dumps(rec) + "\n")
            except OSError as exc:
                print(f"Qwen: (session log write failed: {exc})")
                return 0
        flushed = len(verified)
        return new
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            flush_records()
            print("\nQwen: Goodbye.")
            return 0

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "/quit", "/exit"):
            flush_records()
            print("\nQwen: Goodbye.")
            return 0
        if user_input in ("/help", "?"):
            print("\nQwen: I'm your CU (Control Unit) on a forced FDE cycle. "
                  "Ask me math; every answer I give is judged by the ALUs "
                  "before it can be accepted. Just ask!")
            print()
            continue
        if user_input.startswith("/verify") or user_input.startswith("/create"):
            is_create = user_input.startswith("/create")
            parts = user_input.split(None, 2)
            if len(parts) == 3:
                _, family, candidate = parts
                family = family.strip().lower()
                if family not in FAMILY_ID:
                    print(f"Qwen: Unknown family '{family}'. "
                          f"Available: {', '.join(FAMILIES)}")
                    continue
                problem_text = last_problem or user_input
                canonical = resolve_canonical(problem_text)
                if is_create:
                    if creates is None or not creates.available:
                        print("Qwen: creation models unavailable")
                        continue
                    vec, _a, _p = build_feature_vec(canonical, problem_text,
                                                    candidate, family)
                    mse, lab, created = creates.consistency(family, vec)
                    if created is None:
                        print("Qwen: creation failed")
                    else:
                        print(f"Qwen: CREATE({family}) masked-MSE={mse:.4f} "
                              f"created-oracle={lab}")
                else:
                    result, vec = _verify(alus, creates, canonical,
                                          problem_text, candidate, family)
                    if result.verdict is None:
                        print(f"Qwen: Verification failed for '{candidate}'")
                    else:
                        thr = sound_threshold(family)
                        status = "VALID" if result.verdict >= thr else "INVALID"
                        extra = ""
                        if result.create_mse is not None:
                            extra = (f" create_mse={result.create_mse:.4f} "
                                     f"created_oracle={result.create_label}")
                        print(f"Qwen: ALU({family}) verdict = "
                              f"{result.verdict:+.3f} ({status}){extra} "
                              f"({result.ms:.0f}ms)")
            else:
                print(f"Qwen: Usage: /{'create' if is_create else 'verify'} <family> <answer>")
            continue

        turn_generate = generative
        if user_input.startswith("/generate"):
            rest = user_input[len("/generate"):].strip()
            if not rest:
                generative = not generative
                print(f"Qwen: Generative mode "
                      f"{'ON (multi-candidate)' if generative else 'OFF (single-draft)'}")
                continue
            turn_generate = True
            user_input = rest
        if user_input.startswith("/candidates"):
            parts = user_input.split()
            if len(parts) == 2:
                try:
                    max_candidates = max(1, min(6, int(parts[1])))
                    print(f"Qwen: Candidates per generative turn = {max_candidates}")
                except ValueError:
                    print("Qwen: Invalid candidate count.")
            continue
        if user_input.startswith("/rounds"):
            parts = user_input.split()
            if len(parts) == 2:
                try:
                    max_rounds = max(1, min(5, int(parts[1])))
                    print(f"Qwen: Forced FDE cycles per turn = {max_rounds}")
                except ValueError:
                    print("Qwen: Invalid round count.")
            continue

        last_problem = user_input
        print(f"\nQwen: (thinking...)")
        messages.append({"role": "user", "content": user_input})
        try:
            response, messages, _res = fde_turn(
                llm, alus, creates, graph, messages,
                max_rounds=max_rounds,
                generate_multiple=turn_generate,
                max_candidates=max_candidates,
                verified=verified, max_tokens=max_tokens)
        except Exception as exc:  # noqa: BLE001
            print(f"Qwen: Error: {exc}")
            messages.pop()
            continue
        n_new = flush_records()
        if n_new:
            print(f"Qwen: (stored {n_new} verified answer(s)"
                  + (f" -> {session_log}" if session_log else "") + ")")
        print(f"\nQwen: {response}\n")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def list_algos() -> int:
    print("Supported I7 verifier algorithms (algorithm -> family):")
    for a_name, a_fam in sorted(ALGO_FAMILY.items()):
        print(f"  {a_name:28s} -> {a_fam}")
    print(f"\nVerifier families: {', '.join(FAMILIES)}")
    print(f"Calibrated KNOWN_PROBLEMS: {len(KNOWN_PROBLEMS)} entries")
    print(f"Models dir: {MODELS_DIR}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="2M8 — forced FDE cycle (no AFDE) on 2M5 dual models + 2M4 graph3d")
    ap.add_argument("--chat", action="store_true",
                    help="interactive chatbot REPL mode (default if no problem)")
    ap.add_argument("--problem", action="append", default=None,
                    help="single problem to solve (non-chat mode)")
    ap.add_argument("--generate", action="store_true",
                    help="generative mode: Qwen proposes multiple candidates, ALUs verify all "
                         "(in chat: every turn is generative unless toggled with /generate)")
    ap.add_argument("--max-candidates", type=int, default=3,
                    help="candidates per generative turn (default 3)")
    ap.add_argument("--max-rounds", type=int, default=3,
                    help="forced FDE cycles per turn (default 3)")
    ap.add_argument("--max-tokens", type=int, default=1024,
                    help="max tokens per CU generation (default 1024; "
                         "512 truncated derivations mid-sentence)")
    ap.add_argument("--session-log",
                    default=os.path.join(HERE, "chat_verified.jsonl"),
                    help="append judge-verified answers here as training data "
                         "(default: chat_verified.jsonl beside solve.py; "
                         "empty string disables)")
    ap.add_argument("--ollama-host", default=DEFAULT_OLLAMA_HOST)
    ap.add_argument("--ollama-port", type=int, default=DEFAULT_OLLAMA_PORT)
    ap.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL)
    ap.add_argument("--models-dir", default=MODELS_DIR)
    ap.add_argument("--alu-plugin", default=ALU_PLUGIN)
    ap.add_argument("--create-plugin", default=CREATE_PLUGIN)
    ap.add_argument("--graph3d-plugin", default=GRAPH3D_PLUGIN)
    ap.add_argument("--cpu-bin", default=CPU_BIN)
    ap.add_argument("--no-create", action="store_true")
    ap.add_argument("--no-graph3d", action="store_true")
    ap.add_argument("--list-algos", action="store_true")
    args = ap.parse_args()

    if args.list_algos:
        return list_algos()

    llm = OllamaClient(host=args.ollama_host, port=args.ollama_port,
                       model=args.ollama_model)
    ok, models = llm.available()
    if not ok:
        print(f"ERROR: Ollama model '{args.ollama_model}' not available at "
              f"{llm.base}.", file=sys.stderr)
        print(f"Available models: {', '.join(models) if models else '(none)'}",
              file=sys.stderr)
        print(f"Try: ollama pull {args.ollama_model}", file=sys.stderr)
        return 1

    if not os.path.isdir(args.models_dir):
        print(f"ERROR: models dir not found: {args.models_dir}\n"
              f"Run: generation_2/2M/2M8/scripts/prepare_2m8.sh", file=sys.stderr)
        return 2

    alus = AluEnsemble(models_dir=args.models_dir, plugin_path=args.alu_plugin)
    creates = None
    if not args.no_create:
        creates = CreateBridge(models_dir=args.models_dir,
                               plugin_path=args.create_plugin)
        if not creates.available:
            creates = None
    graph = None
    if not args.no_graph3d:
        graph = Graph3dBridge(plugin_path=args.graph3d_plugin,
                              cpu_bin=args.cpu_bin,
                              models_dir=args.models_dir)

    if graph is not None and graph.enabled and not args.no_graph3d:
        if graph.set_inprocess_verifier(alus):
            print("[graph3d] in-process VERIFYALL callback registered")
    try:
        if args.chat or not args.problem:
            return chat_mode(llm, alus, creates, graph,
                             generative=args.generate,
                             max_candidates=args.max_candidates,
                             max_rounds=args.max_rounds,
                             session_log=args.session_log,
                             max_tokens=args.max_tokens)

        problem = args.problem[0]
        print(f"Problem: {problem}")
        if resolve_canonical(problem) is None:
            print("  warning: no calibrated KNOWN_PROBLEMS match; "
                  "verdicts use the deterministic parser / fail closed")
        messages = [
            {"role": "system", "content": CU_SYSTEM},
            {"role": "user", "content": problem},
        ]
        verified: list = []
        try:
            response, _, _res = fde_turn(
                llm, alus, creates, graph, messages,
                max_rounds=args.max_rounds,
                generate_multiple=args.generate,
                max_candidates=args.max_candidates,
                verified=verified, max_tokens=args.max_tokens)
        except Exception as exc:  # noqa: BLE001
            print(f"Qwen: Error: {exc}", file=sys.stderr)
            return 1
        if verified and args.session_log:
            try:
                with open(args.session_log, "a") as fh:
                    for rec in verified:
                        fh.write(json.dumps(rec) + "\n")
                print(f"Qwen: (stored {len(verified)} verified answer(s)"
                      f" -> {args.session_log})")
            except OSError as exc:
                print(f"Qwen: (session log write failed: {exc})", file=sys.stderr)
        print(f"\nQwen: {response}\n")
        return 0
    finally:
        alus.close()
        if creates is not None:
            creates.close()


if __name__ == "__main__":
    raise SystemExit(main())
