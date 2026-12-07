#!/usr/bin/env python3
"""
2M5 — Dual Judgement + Creation AFDE System (CU-controlled).

2M5 extends 2M4 (64 judgement ALUs, 8 families x 8 clones, ~10M params
per family slot) with a CREATION side baked into the same system:
per-family creation models (~19.4M params, inpainting generative
heads trained by train_create) living in models/create_<family>.lancius
and served by plugin/create_bridge.so.  Total ~30M params per family
slot (10M judgement + 20M creation, nominal).  The judgement path,
AFDE gate, and feature contract are exactly 2M4's (audited); creation
adds a consistency signal: mask the answer-bearing predicates
(53,57,61), let the creation model recreate them, and compare against
the candidate's own row.  Creation is advisory (trace only — measured
prior-driven in the sparse schema, so it never selects or accepts);
the judge + exact feature contract still decide acceptance.

This is the 2M4 counterpart of 2M3: a conversational Control Unit (Qwen)
driving 64 Lancius ALUs (8 verifier families x 8 clones) with the
Asymmetric FDE cycle enabled.

AFDE cycle (same gate as 2M3):

    1. FETCH    Qwen preliminary solve -> answer + confidence (0..1)
    2. EXECUTE  one small ALU pass (1 family x 8 clones, median verdict)
    3. DECODE   asymmetric gate
                conf >= theta AND verdict >= +0.8  -> ACCEPT (fast path)
                conf <  theta                      -> full verify/revise FDE
                conf >= theta AND verdict <  +0.8  -> full verify/revise FDE
    4. WRITEBACK accepted or revised answer

What 2M5 adds over 2M4
----------------------
  * Creation side: per-family inpainting creation models
    (models/create_<family>.lancius via plugin/create_bridge.so)
    recreate masked answer predicates; used as a consistency signal
    in generative mode and via the /create chat command.
  * 64 real ALUs, loaded from generation_2/2M/2M5/models as
    alu_<family>_clone<1..8>.lancius (the 1I8 graph3d-trained tree).
  * In-process execution (~6 ms per clone vs ~2 s for a CPU subprocess).
  * Generative mode (--generate): Qwen proposes N candidates, the ALUs
    verify every one, the candidate graph picks the highest-verdict answer,
    and only then is the FDE revision loop used if nothing passes +0.8.
  * Graph3D memory: verified answers are encoded to (x, y, z) coordinates
    and remembered for the self-improvement loop.

The CU stays in control: it chooses which family to consult, whether to
accept or revise, and in chat it can emit [VERIFY family answer] tags at
any time.  The system executes them mid-conversation and hands the verdict
back to Qwen.

Usage:
    python3 generation_2/2M/2M5/solve.py --chat
    python3 generation_2/2M/2M5/solve.py --chat --ollama-model qwen2.5:3b
    python3 generation_2/2M/2M5/solve.py --problem "Solve for x: 2x + 3 = 7"
    python3 generation_2/2M/2M5/solve.py --problem "Solve for x: 2x + 3 = 7" --generate
    python3 generation_2/2M/2M5/solve.py --list-algos
    python3 generation_2/2M/2M5/solve.py --demo

Chat commands:
    /help, ?                 help
    /quit, /exit             exit
    /threshold <n>           set confidence threshold (default 0.7)
    /verify <fam> <answer>   run the 8-clone ALU ensemble directly
    /generate <problem>      generative candidate mode
    /afde <problem>          force the AFDE cycle
    /memory                  show graph3d memory stats
    /status                  show ALU/model status

Build prerequisites:
    make -j"$(nproc)"
    make -C generation_2/2M/2M2
    ./generation_2/2M/2M4/scripts/prepare_models.sh
    gcc -O3 -fPIC -std=c11 -Iinclude -Igeneration_2/2M/2M4/plugin \\
        -shared -o generation_2/2M/2M4/plugin/alu_verify_inprocess.so \\
        generation_2/2M/2M4/plugin/alu_verify_inprocess.c \\
        -Lbuild/lib -llancius -lm -lgomp -lpthread \\
        -Wl,-rpath,$(pwd)/build/lib
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from fractions import Fraction as F
from typing import Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
GEN2 = os.path.dirname(HERE)

sys.path.insert(0, os.path.join(GEN2, "2M1"))
sys.path.insert(0, os.path.join(GEN2, "2M2", "scripts"))

from feature_extractor import (  # noqa: E402
    KNOWN_PROBLEMS, MU, SD, PROBLEM_TO_ALGO, extract_features,
    match_algorithm, parse_params_from_problem, save_vector,
)
from algos import ALGORITHMS  # noqa: E402

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------

MODELS_DIR = os.path.join(HERE, "models")
ALU_PLUGIN = os.path.join(HERE, "plugin", "alu_verify_inprocess.so")
CREATE_PLUGIN = os.path.join(HERE, "plugin", "create_bridge.so")
GRAPH3D_PLUGIN = os.path.join(HERE, "plugin", "graph3d.so")
# Answer-bearing sparse predicates the creation model must recreate
# (masked in its input; folded zero rows in the exported graph).
CREATE_MASK_COORDS = (53, 57, 61)
CPU_BIN = os.path.join(GEN2, "2M2", "bin", "cpu")

SOUND = 0.8
DEFAULT_THETA = 0.7
DEFAULT_OLLAMA_HOST = "localhost"
DEFAULT_OLLAMA_PORT = 11434
DEFAULT_OLLAMA_MODEL = "qwen2.5:3b"
MAX_NEW_TOKENS = 512
PLAN_TOKENS = 32

# Canonical I7 corpus order == feature coord-58 family id == 2M2 ISA family
# id == in-process bridge routing index.  (Was alphabetical, contradicting
# the I7 corpus for 6 of 8 families; see feature_extractor.I7_FAMILIES.)
FAMILIES = ["algebra", "calculus", "linear_algebra", "number_theory",
            "probability", "combinatorics", "geometry", "logic"]
FAMILY_ID = {name: i for i, name in enumerate(FAMILIES)}

LEVEL_VALUES = [-1.0, -0.5, 0.0, 0.5, 1.0]

# --- Evidence-theoretic gate (2M5 new maths) ---
# SPRT (Wald): accumulate log-likelihood ratio from clone verdicts;
# accept crosses A=log((1-beta)/alpha), reject crosses B=log(beta/(1-alpha)).
# VoI: in the undecided zone, revise only if P(wrong)*COST_ERR > COST_REV.
# Conformal: per-family acceptance thresholds from models/conformal.json
# (scripts/calibrate_conformal_2m5.py) when present, else SOUND.
SPRT_ALPHA = 0.01   # target false-accept rate
SPRT_BETA = 0.10    # target false-reject rate
SPRT_A = float(np.log((1.0 - SPRT_BETA) / SPRT_ALPHA))
SPRT_B = float(np.log(SPRT_BETA / (1.0 - SPRT_ALPHA)))
LLR_WEIGHT = 0.35   # evidence calibration: saturated verdicts cross A alone
COST_ERR = 1000.0   # cost of accepting a wrong answer (arbitrary units)
COST_REV = 50.0     # cost of one FDE revision round

_CONFORMAL: dict = {}
for _cpath in (os.path.join(HERE, "conformal.json"),
               os.path.join(MODELS_DIR, "conformal.json")):
    try:
        with open(_cpath) as _fh:
            _CONFORMAL = json.load(_fh)
        break
    except Exception:  # noqa: BLE001
        _CONFORMAL = {}


def sound_threshold(family: Optional[str] = None) -> float:
    """Acceptance threshold: conformal per-family if calibrated, else SOUND."""
    per = _CONFORMAL.get("per_family", {}) if isinstance(_CONFORMAL, dict) else {}
    if family is not None and family in per:
        return float(per[family])
    if isinstance(_CONFORMAL, dict) and "global" in _CONFORMAL:
        return float(_CONFORMAL["global"])
    return SOUND


def evidence_llr(verdicts: list[float], shared: bool,
                 probs: Optional[list] = None) -> float:
    """Log-likelihood-ratio evidence from clone verdicts.

    Aliased clones are ONE independent observation (n_eff=1); distinct
    clones are combined as mean-logit * sqrt(n_eff) (conservative).

    When per-clone class probabilities are available (bridge
    lancius_verify_ensemble_probs), evidence is the exact-class
    (label 4) log-odds — the multinomial posterior's accept coordinate
    — with unit weight (no calibration constant). The scalar-verdict
    path keeps the legacy LLR_WEIGHT calibration for compatibility.
    """
    if probs:
        eff = probs[:1] if shared else probs
        logits = []
        for pr in eff:
            p4 = min(max(float(pr[4]), 1e-4), 1.0 - 1e-4)
            logits.append(float(np.log(p4 / (1.0 - p4))))
        # Correlation-aware effective count (R3): latent-logit
        # intraclass estimate rho = s^2 / (s^2 + pi^2/3) (logistic
        # noise variance), n_eff = n / (1 + (n-1) rho). Aliased
        # clones (shared=True) remain a single observation above.
        n = len(logits)
        if n > 1:
            var = float(np.var(logits))
            rho = var / (var + (np.pi ** 2) / 3.0) if var > 0 else 0.0
            n_eff = n / (1.0 + (n - 1) * rho)
        else:
            n_eff = 1.0
        return float(np.mean(logits)) * float(np.sqrt(n_eff))
    if not verdicts:
        return 0.0
    vs = verdicts[:1] if shared else list(verdicts)
    logits = []
    for v in vs:
        p = min(max((float(v) + 1.0) / 2.0, 1e-4), 1.0 - 1e-4)
        logits.append(float(np.log(p / (1.0 - p))))
    return LLR_WEIGHT * float(np.mean(logits)) * float(np.sqrt(len(vs)))


def combine_logopinion(verdicts: list[float], median_fallback: float) -> float:
    """Geometric (log-opinion) pool of clone verdicts when clones are
    genuinely distinct; identical (aliased) verdicts return the median."""
    if not verdicts or max(verdicts) - min(verdicts) < 1e-9:
        return median_fallback
    logits = []
    for v in verdicts:
        p = min(max((float(v) + 1.0) / 2.0, 1e-6), 1.0 - 1e-6)
        logits.append(float(np.log(p / (1.0 - p))))
    p = 1.0 / (1.0 + float(np.exp(-np.mean(logits))))
    return 2.0 * p - 1.0


def family_scores(problem: str) -> list[tuple[str, int]]:
    """D-optimal-lite family ranking without an LLM call.

    Score = algo-parse certainty (matched algorithm's family +3) plus
    keyword evidence per family.  Deterministic; replaces the LLM
    planner in the FDE loop whenever it has any signal.
    """
    scores: dict[str, int] = {f: 0 for f in FAMILIES}
    algo = match_algorithm(problem)
    if algo is not None and algo in ALGO_FAMILY:
        scores[ALGO_FAMILY[algo]] += 3
    low = problem.lower()
    for algo_name, keywords in PROBLEM_TO_ALGO.items():
        fam = ALGO_FAMILY.get(algo_name)
        if fam is None:
            continue
        for kw in keywords:
            if kw.lower() in low:
                scores[fam] += 1
    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked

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
    "dot_product_3d": "linear_algebra",
    "gauss_2x2": "linear_algebra",
    "matrix_det_2x2": "linear_algebra",
    "euclid_gcd": "number_theory",
    "mod_pow_fast": "number_theory",
}

SOLVE_SYSTEM = (
    "You are a careful mathematical reasoner. Solve the problem with a short, "
    "clear derivation (at most 3 lines), then end with exactly two final lines: "
    "first 'Final answer: <answer>', then 'Confidence: <score>' where <score> "
    "is a number from 0.0 (completely unsure) to 1.0 (completely sure)."
)

CHAT_SYSTEM = (
    "You are the Control Unit (CU) of a 2M4 von Neumann machine. You talk to "
    "the user conversationally and control 64 Lancius verifier ALUs "
    "(8 families x 8 clones).\n"
    "\n"
    "Your capabilities:\n"
    "1. Solve math problems and explain them.\n"
    "2. Emit [VERIFY <family> <candidate answer>] to make the system run the "
    "8-clone ALU ensemble mid-conversation. The system replaces the tag with "
    "the verdict and lets you continue.\n"
    "3. For math problems, the system also runs the full AFDE cycle "
    "(Qwen solves, ALU gates, revise if needed). You may be asked to confirm "
    "or revise based on a verdict.\n"
    "\n"
    "Families: algebra, calculus, number_theory, linear_algebra, "
    "combinatorics, geometry, logic, probability.\n"
    "Verdict scale: +1 fully valid, 0 uncertain, -1 invalid.\n"
    "Be concise, technical, and honest. Never claim an answer was verified "
    "unless a verdict was actually returned."
)

VERIFY_RE = re.compile(r"\[VERIFY\s+([a-z_]+)\s+(.+?)\]",
                       re.IGNORECASE | re.DOTALL)


# ---------------------------------------------------------------------------
# Ollama client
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

    def generate(self, messages: list[dict], max_tokens: int = MAX_NEW_TOKENS,
                 temperature: float = 0.0) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }
        data = json.dumps(payload).encode()
        req = urllib.request.Request(
            f"{self.base}/api/chat", data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                result = json.loads(resp.read())
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot connect to Ollama at {self.base}: {exc}\n"
                f"Is Ollama running? Try: ollama serve"
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Ollama request failed: {exc}") from exc
        return result.get("message", {}).get("content", "") or ""


# ---------------------------------------------------------------------------
# 64-ALU ensemble
# ---------------------------------------------------------------------------

@dataclass
class AluResult:
    family: str
    verdict: Optional[float]
    verdicts: list[float] = field(default_factory=list)
    probs: list = field(default_factory=list)  # per-clone [5] class probs (when bridge supports)
    confidence: float = 0.0
    ms: float = 0.0
    mode: str = "inprocess"
    # 2M5 creation consistency (advisory; judge still decides):
    create_mse: Optional[float] = None      # masked-coord recreation MSE (raw)
    create_label: Optional[int] = None      # oracle label of the created row


def clones_are_aliases(models_dir: str) -> bool:
    """True iff every family's 8 clone files resolve to one real payload.

    The shipped 2M4 model tree symlinks 8 clones to a single trained model
    per family (see scripts/prepare_models.sh), so loading 64 independent
    graphs would spend ~5.5 GB re-loading identical weights 8x.  When the
    clones are aliases the bridge's shared mode (one graph aliased across
    clone slots) is exactly equivalent and 8x cheaper; genuinely distinct
    per-clone models are still loaded independently.
    """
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


class AluEnsemble:
    """8 families x 8 clones.

    shared_clones=None (default) auto-detects alias clone trees and shares
    one loaded graph per family in that case; pass True/False to force.
    """

    def __init__(self, models_dir: str = MODELS_DIR,
                 plugin_path: str = ALU_PLUGIN,
                 cpu_bin: str = CPU_BIN,
                 shared_clones: Optional[bool] = None,
                 verbose: bool = True):
        self.models_dir = models_dir
        self.cpu_bin = cpu_bin
        self.plugin_path = plugin_path
        self.lib = None
        self.mode = "inprocess"
        if shared_clones is None:
            shared_clones = clones_are_aliases(models_dir)
        self.shared_clones = shared_clones
        self.verbose = verbose

        try:
            self._load_inprocess(shared_clones)
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"[2M4] in-process ALUs unavailable ({exc}); "
                      f"falling back to 2M2 CPU subprocess", file=sys.stderr)
            self.mode = "subprocess"
            self._check_subprocess_models()

    def _load_inprocess(self, shared: bool) -> None:
        lib = ctypes.CDLL(self.plugin_path)
        lib.lancius_verify_one.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float),
        ]
        lib.lancius_verify_one.restype = ctypes.c_int
        lib.lancius_verify_ensemble.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_float),
        ]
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

        if shared and hasattr(lib, "lancius_verify_init_shared"):
            init = lib.lancius_verify_init_shared
        else:
            init = lib.lancius_verify_init
        init.argtypes = [ctypes.c_char_p]
        init.restype = ctypes.c_int

        t0 = time.time()
        rc = init(self.models_dir.encode("utf-8"))
        if rc != 0:
            raise RuntimeError(
                f"lancius_verify_init({self.models_dir}) returned {rc}; "
                f"run scripts/prepare_models.sh"
            )
        self.lib = lib
        if self.verbose:
            print(f"[2M4] 64-ALU ensemble ready in {time.time() - t0:.1f}s "
                  f"({'shared' if shared else 'independent'} clones)")

    def _check_subprocess_models(self) -> None:
        missing = []
        for fam in FAMILIES:
            for c in range(1, 9):
                path = os.path.join(
                    self.models_dir, f"alu_{fam}_clone{c}.lancius"
                )
                if not os.path.exists(path):
                    missing.append(path)
        if missing:
            raise RuntimeError(
                f"{len(missing)} ALU model files missing under "
                f"{self.models_dir}; run scripts/prepare_models.sh"
            )

    def _vec_ptr(self, vec: np.ndarray):
        arr = np.ascontiguousarray(vec, dtype=np.float64)
        return (ctypes.c_double * len(arr))(*arr.tolist())

    def verify(self, family: str, vec: np.ndarray) -> AluResult:
        if family not in FAMILY_ID:
            raise ValueError(f"unknown family: {family}")
        t0 = time.time()
        if self.mode == "inprocess":
            fam_idx = FAMILY_ID[family]
            ptr = self._vec_ptr(vec)
            median = ctypes.c_double(0.0)
            verdicts = (ctypes.c_double * 8)()
            conf = ctypes.c_float(0.0)
            probs_list = []
            if hasattr(self.lib, "lancius_verify_ensemble_probs"):
                probs_buf = (ctypes.c_double * 40)()
                rc = self.lib.lancius_verify_ensemble_probs(
                    fam_idx, ptr, len(vec), probs_buf,
                    verdicts, ctypes.byref(median),
                )
                if rc == 0:
                    probs_list = [[float(probs_buf[c * 5 + k]) for k in range(5)]
                                  for c in range(8)]
            else:
                rc = self.lib.lancius_verify_ensemble(
                    fam_idx, ptr, len(vec), ctypes.byref(median),
                    verdicts, ctypes.byref(conf),
                )
            ms = (time.time() - t0) * 1000.0
            if rc != 0:
                return AluResult(family, None, ms=ms, mode=self.mode)
            vs = [float(v) for v in verdicts]
            # Log-opinion combine when clones genuinely differ; identical
            # (aliased) verdicts keep the bridge median exactly.
            blended = combine_logopinion(vs, float(median.value))
            return AluResult(
                family=family,
                verdict=blended,
                verdicts=vs,
                probs=probs_list,
                confidence=float(conf.value),
                ms=ms,
                mode=self.mode,
            )

        # Subprocess fallback: VERIFYALL runs the 8 clones in the C CPU.
        with tempfile.TemporaryDirectory(prefix="2m4_alu_") as workdir:
            vec_path = os.path.join(workdir, "vector.bin")
            asm_path = os.path.join(workdir, "verify.asm")
            save_vector(np.asarray(vec, dtype=np.float64), vec_path)
            with open(asm_path, "w") as fh:
                fh.write(f"LOAD R0, 0x100\nVERIFYALL R0, {family}\nHALT\n")
            proc = subprocess.run(
                [self.cpu_bin, "--asm-file", asm_path,
                 "--feature-file", vec_path, "--max-cycles", "10",
                 "--models", self.models_dir],
                cwd=REPO, capture_output=True, text=True, timeout=600,
            )
            ms = (time.time() - t0) * 1000.0
            output = proc.stdout + proc.stderr
        m = re.search(r"VERIFYALL\s+verdict=([+-]?\d+(?:\.\d+)?)", output)
        if not m:
            return AluResult(family, None, ms=ms, mode=self.mode)
        return AluResult(family, float(m.group(1)), ms=ms, mode=self.mode)

    def verify_all(self, vec: np.ndarray) -> dict[str, AluResult]:
        return {fam: self.verify(fam, vec) for fam in FAMILIES}

    def close(self) -> None:
        if self.lib is not None:
            try:
                self.lib.lancius_verify_cleanup()
            except Exception:  # noqa: BLE001
                pass
            self.lib = None


# ---------------------------------------------------------------------------
# Creation bridge (2M5): per-family inpainting creation models
# ---------------------------------------------------------------------------

def _oracle_label_raw(raw: np.ndarray) -> int:
    """Exact sparse-label oracle on a RAW row (mirrors verifier5)."""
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
    """Creation models via plugin/create_bridge.so (raw-in/raw-out).

    create(family, raw65) -> created raw65 (masked coords recreated
    from context; the exported graph ignores those input coords).
    Any failure disables creation (judge-only mode, like 2M4).
    """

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
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.lancius_create_run.restype = ctypes.c_int
            lib.lancius_create_cleanup.argtypes = []
            lib.lancius_create_cleanup.restype = None
            rc = lib.lancius_create_init(models_dir.encode("utf-8"))
            if rc != 0:
                raise RuntimeError(f"lancius_create_init returned {rc}")
            self.lib = lib
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"[2M5] creation bridge unavailable ({exc}); "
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
        """(masked-coord MSE, oracle label of created row, created raw).

        The candidate's normalized row is denormalized to raw, passed
        through the creation model (which ignores masked coords), and
        its recreated masked predicates are compared to the candidate's.
        """
        created = None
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
# Graph3D memory (encode / remember / recall)
# ---------------------------------------------------------------------------

class Graph3dCoord(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_int32),
        ("y", ctypes.c_int32),
        ("z", ctypes.c_int32),
    ]


_SPECTRAL_CACHE: dict = {}


def _spectral_x(family_idx: int, vec_norm: np.ndarray) -> Optional[int]:
    """Spectral (Laplacian-eigenvector) x coordinate via Nyström extension.

    Weights per family live in spectral/spectral_<family>.json
    (scripts/spectral_axis_2m5.py): proj = (raw-center).w1 quantized
    over the stored [lo,hi] range into [0,63].  None when unavailable
    (caller keeps the C predicate-bit x).
    """
    # Measured (2M5 README): spectral purity is BELOW predicate bits;
    # the spectral x is therefore opt-in only (LANCIUS_SPECTRAL=1) and
    # the C predicate-bit x is used otherwise.
    if not os.environ.get("LANCIUS_SPECTRAL"):
        return None
    if family_idx < 0 or family_idx >= len(FAMILIES):
        return None
    fam = FAMILIES[family_idx]
    if fam not in _SPECTRAL_CACHE:
        try:
            with open(os.path.join(HERE, "spectral", f"spectral_{fam}.json")) as fh:
                _SPECTRAL_CACHE[fam] = json.load(fh)
        except Exception:  # noqa: BLE001
            _SPECTRAL_CACHE[fam] = None
    spec = _SPECTRAL_CACHE[fam]
    if not spec:
        return None
    raw = np.asarray(vec_norm, dtype=np.float64) * SD + MU
    center = np.array(spec["center"], dtype=np.float64)
    w1 = np.array(spec["w1"], dtype=np.float64)
    if len(center) != len(raw) or len(w1) != len(raw):
        return None
    proj = float(np.dot(raw - center, w1))
    lo, hi = float(spec["lo"]), float(spec["hi"])
    if hi <= lo:
        return None
    frac = min(max((proj - lo) / (hi - lo), 0.0), 1.0)
    return int(frac * 63.999)


class GraphMemory:
    def __init__(self, plugin_path: str = GRAPH3D_PLUGIN,
                 enabled: bool = True):
        self.enabled = enabled and os.path.exists(plugin_path)
        self.lib = None
        if not self.enabled:
            return
        try:
            lib = ctypes.CDLL(plugin_path)
            lib.graph3d_encode.argtypes = [
                ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
                ctypes.POINTER(Graph3dCoord),
            ]
            lib.graph3d_encode.restype = None
            lib.graph3d_remember.argtypes = [
                ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
                ctypes.POINTER(Graph3dCoord), ctypes.c_double,
            ]
            lib.graph3d_remember.restype = None
            lib.graph3d_recall.argtypes = [
                ctypes.POINTER(Graph3dCoord), ctypes.POINTER(ctypes.c_double),
                ctypes.c_int,
            ]
            lib.graph3d_recall.restype = ctypes.c_int
            self.lib = lib
        except Exception:  # noqa: BLE001
            self.enabled = False

    def coord(self, vec: np.ndarray) -> Optional[tuple[int, int, int]]:
        if not self.enabled:
            return None
        arr = np.ascontiguousarray(vec, dtype=np.float64)
        ptr = (ctypes.c_double * len(arr))(*arr.tolist())
        c = Graph3dCoord()
        self.lib.graph3d_encode(ptr, len(arr), ctypes.byref(c))
        sx = _spectral_x(int(c.y), arr)
        return (sx if sx is not None else int(c.x)), int(c.y), int(c.z)

    def remember(self, vec: np.ndarray, verdict: float) -> None:
        if not self.enabled or verdict < SOUND:
            return
        arr = np.ascontiguousarray(vec, dtype=np.float64)
        ptr = (ctypes.c_double * len(arr))(*arr.tolist())
        c = Graph3dCoord()
        self.lib.graph3d_encode(ptr, len(arr), ctypes.byref(c))
        sx = _spectral_x(int(c.y), arr)
        if sx is not None:
            c.x = sx
        self.lib.graph3d_remember(ptr, len(arr), ctypes.byref(c), verdict)

    def count(self) -> int:
        if not self.enabled:
            return 0
        coords = (Graph3dCoord * 4096)()
        verdicts = (ctypes.c_double * 4096)()
        return int(self.lib.graph3d_recall(coords, verdicts, 4096))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def resolve_canonical(problem: str) -> Optional[str]:
    """Map a natural-language question to a KNOWN_PROBLEMS key."""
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


def parse_confidence(text: str) -> Optional[float]:
    m = re.search(r"Confidence:\s*([0-9]*\.?[0-9]+)", text, re.IGNORECASE)
    if not m:
        return None
    try:
        val = float(m.group(1))
        if 0.0 <= val <= 1.0:
            return val
    except ValueError:
        pass
    return None


def final_answer_text(answer: str) -> str:
    match = re.search(r"Final answer:\s*(.+)", answer, re.IGNORECASE | re.DOTALL)
    if match:
        extracted = match.group(1).strip()
        lines = extracted.splitlines()
        first = lines[0].strip() if lines else ""
        # Small models often put both fields on one line:
        # "Final answer: 6, Confidence: 1.0".
        first = re.sub(r"[,;]?\s*Confidence:.*$", "", first,
                       flags=re.IGNORECASE).strip()
        return first.rstrip(" ,;")
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?(?:/\d+)?", answer)
    if nums:
        return nums[-1]
    return answer.strip()


def build_features(canonical: Optional[str], problem: str,
                   candidate: str, family: str) -> np.ndarray:
    algo_name, params, _ = canonical_info(canonical)
    if algo_name is not None and params is not None:
        return extract_features(canonical, candidate, family,
                                algo_name, params)
    return extract_features(problem, candidate, family)


def is_math_problem(text: str) -> bool:
    if resolve_canonical(text) is not None:
        return True
    if re.search(r"[0-9]\s*[+\-*/^=]\s*[0-9a-zA-Z]", text):
        return True
    return bool(re.search(
        r"\b(solve|derivative|integral|differentiate|gcd|determinant|"
        r"matrix|mod|quadratic|factorial|probability|combinatorics|"
        r"slope|system of equations)\b",
        text, re.IGNORECASE,
    ))


def is_verifiable_problem(problem: str,
                          canonical: Optional[str]) -> bool:
    """True iff the extractor can build features for THIS problem instance.

    That is: a KNOWN_PROBLEMS canonical entry, or the deterministic parser
    understands the problem's numbers.  Everything else fails closed in the
    extractor (undecidable row, verdict ~0.0), and solve_one_afde reports
    it as not verifiable instead of pretending the ALU judged it.
    """
    if canonical is not None:
        return True
    algo_name = match_algorithm(problem)
    if algo_name is None:
        return False
    return parse_params_from_problem(problem, algo_name) is not None


# ---------------------------------------------------------------------------
# LLM driver
# ---------------------------------------------------------------------------

class LLM:
    def __init__(self, ollama: OllamaClient):
        self.ollama = ollama

    def generate_preliminary(self, problem: str) -> tuple[str, Optional[float]]:
        messages = [
            {"role": "system", "content": SOLVE_SYSTEM},
            {"role": "user", "content": f"Problem:\n{problem}"},
        ]
        text = self.ollama.generate(messages, MAX_NEW_TOKENS)
        return text, parse_confidence(text)

    def plan_families(self, problem: str, answer: str,
                      family_hint: Optional[str] = None) -> list[str]:
        candidate = final_answer_text(answer)
        hint = f"The problem is probably {family_hint}." if family_hint else ""
        prompt = (
            f"Problem: {problem}\n"
            f"Candidate answer: {candidate}\n"
            f"{hint}\n"
            f"You are the Control Unit of a 2M2 CPU. Choose up to 3 verifier "
            f"families, best first. Output one line per family:\n"
            f"VERIFYALL R0, algebra\n"
            f"Available families: {', '.join(FAMILIES)}"
        )
        messages = [
            {"role": "system", "content": "You are a CPU Control Unit."},
            {"role": "user", "content": prompt},
        ]
        plan = self.ollama.generate(messages, PLAN_TOKENS)
        fams = re.findall(r"VERIFYALL\s+R0\s*,\s*([a-z_]+)", plan)
        if not fams:
            fams = re.findall(r"VERIFY\s+R0\s*,\s*([a-z_]+)", plan)
        seen = []
        for fam in fams:
            fam = fam.strip().lower()
            if fam in FAMILY_ID and fam not in seen:
                seen.append(fam)
        return seen or [family_hint or "algebra"]

    def revise(self, problem: str, previous: str, verdict: float,
               family: str) -> str:
        # NOTE: the expected answer is deliberately NOT included.  The old
        # prompt leaked "Expected final value(s): ..." into the revision,
        # so the "revise" step was handed the answer and the demo converged
        # by construction rather than by verification.  The CU must re-derive
        # the answer from the problem alone; the ALU then re-judges it.
        candidate = final_answer_text(previous)
        prompt = (
            f"Problem: {problem}\n"
            f"Previous answer: {candidate}\n"
            f"Verifier ({family} family) verdict: {verdict:+.3f} "
            f"(+1 fully valid, 0 uncertain, -1 invalid).\n"
            f"The answer is probably wrong. Check each step and provide a "
            f"corrected answer. End with 'Final answer: ...' and "
            f"'Confidence: ...'."
        )
        messages = [
            {"role": "system", "content": SOLVE_SYSTEM},
            {"role": "user", "content": prompt},
        ]
        return self.ollama.generate(messages, MAX_NEW_TOKENS)

    def generate_candidates(self, problem: str, n: int) -> list[str]:
        prompt = (
            f"Problem: {problem}\n\n"
            f"Propose {n} genuinely different candidate final answers. "
            f"Use a different approach for each. End every candidate with "
            f"a line of the form 'Candidate k: <answer>'."
        )
        messages = [
            {"role": "system", "content": SOLVE_SYSTEM},
            {"role": "user", "content": prompt},
        ]
        text = self.ollama.generate(messages, MAX_NEW_TOKENS * 2,
                                    temperature=0.7)
        cands = []
        for line in text.splitlines():
            m = re.match(r"Candidate\s+\d+\s*:\s*(.+)", line, re.IGNORECASE)
            if m:
                cands.append(m.group(1).strip())
        if not cands:
            m = re.search(r"Final answer:\s*(.+)", text, re.IGNORECASE)
            if m:
                cands.append(m.group(1).strip())
        # De-duplicate while preserving order.
        seen, out = set(), []
        for c in cands:
            key = c.strip().lower()
            if key and key not in seen:
                seen.add(key)
                out.append(c)
        return out[:n]

    def chat(self, messages: list[dict]) -> str:
        return self.ollama.generate(messages, MAX_NEW_TOKENS)


# ---------------------------------------------------------------------------
# AFDE core
# ---------------------------------------------------------------------------

_VERIFY_CACHE: dict = {}


def _verify_candidate(alus: AluEnsemble, canonical: Optional[str],
                      problem: str, candidate: str, family: str,
                      memory: Optional[GraphMemory] = None,
                      creates: Optional[CreateBridge] = None
                      ) -> tuple[AluResult, np.ndarray]:
    # Residual memoization (focusing): identical (problem, candidate,
    # family) queries recur across FDE iterations; the feature row and
    # verdict are pure functions of the key, so cache them.  Creation
    # consistency is part of the cached result.
    key = (canonical, problem, candidate, family, creates is not None)
    hit = _VERIFY_CACHE.get(key)
    if hit is not None:
        return hit
    vec = build_features(canonical, problem, candidate, family)
    result = alus.verify(family, vec)
    if creates is not None and creates.available and result.verdict is not None:
        mse, lab, _created = creates.consistency(family, vec)
        result.create_mse = mse
        result.create_label = lab
    if memory is not None and result.verdict is not None:
        memory.remember(vec, result.verdict)
    if len(_VERIFY_CACHE) > 1024:
        _VERIFY_CACHE.clear()
    _VERIFY_CACHE[key] = (result, vec)
    return result, vec


def _run_fde(llm: LLM, alus: AluEnsemble, problem: str,
             canonical: Optional[str], initial_candidate: str,
             initial_family: str, initial_verdict: Optional[float],
             max_iters: int,
             memory: Optional[GraphMemory], trace: list[dict],
             creates: Optional[CreateBridge] = None,
             ledger: Optional[dict] = None
             ) -> tuple[Optional[float], str, str]:
    """Full verify-revise loop.  Returns (best_verdict, best_answer, family).

    Revisions run for up to max_iters iterations on ANY problem (previously
    the loop broke before the first revision unless the problem string was
    a KNOWN_PROBLEMS key, so non-demo problems never actually revised).
    The revision prompt contains no expected answer; each revision is
    re-judged by the ALU.  For unverifiable problems the verdict stays
    ~0.0 and the loop simply returns the initial candidate, unaccepted.

    2M5 additions: D-optimal-lite family choice (no LLM planner call when
    deterministic scoring has signal), HARQ-style evidence ledger across
    iterations (discounted LLR accumulation with SPRT early-accept),
    cycle detection (repeated (candidate,family) with no improvement
    breaks instead of looping), and stall detection (two consecutive
    <1e-3 improvements break -- contractive-tail stopping).
    """
    _, _, family_hint = canonical_info(canonical)
    if ledger is None:
        ledger = {"llr": 0.0}
    shared = getattr(alus, "shared_clones", False)

    answer = f"Final answer: {initial_candidate}\n"
    best = (initial_verdict if initial_verdict is not None else -2.0,
            initial_candidate, initial_family)
    visited: dict = {}
    stall = 0
    prev_best_v = best[0]

    for it in range(1, max_iters + 1):
        candidate = final_answer_text(answer)
        if family_hint and family_hint in FAMILY_ID:
            # The canonical family is known; do not let a different family's
            # ALU accept a row whose coord-58 family id was fabricated.
            families = [family_hint]
        else:
            ranked = family_scores(problem)
            if ranked and ranked[0][1] > 0:
                families = [f for f, s in ranked if s > 0][:3]
            else:
                families = llm.plan_families(problem, candidate, None)

        # Cycle detection: same candidate already judged at this family
        # with no better verdict available -> revising is going in circles.
        cyc_key = (candidate, families[0]) if families else None
        if cyc_key is not None and cyc_key in visited:
            trace.append({"stage": "fde_cycle", "candidate": candidate})
            print(f"  cycle detected ({candidate[:40]!r} @{families[0]}); "
                  f"stopping revision loop")
            break

        best_iter = (-2.0, None, None)
        best_result = None
        for family in families[:3]:
            result, _ = _verify_candidate(
                alus, canonical, problem, candidate, family, memory, creates,
            )
            if result.verdict is None:
                continue
            trace.append({
                "stage": f"fde_iter{it}", "family": family,
                "verdict": result.verdict, "ms": result.ms,
                "create_mse": result.create_mse,
            })
            print(f"    {family:16s} verdict={result.verdict:+.3f} "
                  f"({result.ms:.0f}ms)")
            if result.verdict > best_iter[0]:
                best_iter = (result.verdict, family, candidate)
                best_result = result
            if result.verdict >= sound_threshold(family):
                break

        v, fam, _ = best_iter
        if fam is not None:
            visited[(candidate, fam)] = v
            # HARQ: soft-combine this iteration's evidence (discounted
            # for cross-iteration correlation).
            if best_result is not None and best_result.verdicts:
                ledger["llr"] = ledger.get("llr", 0.0) + 0.5 * evidence_llr(best_result.verdicts, bool(shared), probs=getattr(best_result, "probs", None) or None)
            if v >= sound_threshold(fam) and ledger.get("llr", 0.0) >= SPRT_A:
                return v, candidate, fam
            if v >= sound_threshold(fam) and fam == (family_hint or fam):
                # canonical-family sound verdicts keep the classic exit
                if family_hint is not None:
                    return v, candidate, fam
        if v is not None and v > best[0]:
            best = (v, candidate, fam or initial_family)
        # Stall detection (contractive tail): two tiny improvements -> stop.
        if best[0] - prev_best_v < 1e-3:
            stall += 1
        else:
            stall = 0
        prev_best_v = best[0]
        if stall >= 2:
            trace.append({"stage": "fde_stall"})
            print("  stall detected (improvement < 1e-3 twice); stopping")
            break
        if it == max_iters:
            break

        answer = llm.revise(problem, answer, v if v is not None else -2.0,
                            fam or initial_family)
        print(f"  revision: {final_answer_text(answer)[:100]}")

    return best[0], best[1], best[2]


def solve_one_afde(llm: LLM, alus: AluEnsemble, problem: str,
                   theta: float = DEFAULT_THETA, max_iters: int = 3,
                   generate: bool = False, n_candidates: int = 3,
                   memory: Optional[GraphMemory] = None,
                   creates: Optional[CreateBridge] = None) -> dict:
    t_total = time.time()
    trace: list[dict] = []
    canonical = resolve_canonical(problem)
    algo_name, params, family_hint = canonical_info(canonical)

    # --- FETCH: Qwen preliminary solve ---
    t_qwen = time.time()
    answer, confidence = llm.generate_preliminary(problem)
    t_qwen = time.time() - t_qwen
    candidate = final_answer_text(answer)

    conf_str = f"{confidence:.2f}" if confidence is not None else "n/a"
    print(f"  Qwen: {candidate[:80]}  conf={conf_str} ({t_qwen:.1f}s)")

    gate_family = family_hint
    best_candidate = candidate
    best_result: Optional[AluResult] = None

    # --- Generative mode: propose N, verify all, pick the best ---
    if generate:
        cands = llm.generate_candidates(problem, n_candidates)
        if cands:
            print(f"  CANDIDATES: {len(cands)}")
            for cand in cands:
                fam = gate_family or "algebra"
                result, _ = _verify_candidate(
                    alus, canonical, problem, cand, fam, memory, creates,
                )
                v = result.verdict
                cm = (f" create_mse={result.create_mse:.4f}"
                      if result.create_mse is not None else "")
                print(f"    {cand[:40]:40s} {fam:14s} "
                      f"verdict={v:+.3f}{cm}" if v is not None
                      else f"    {cand[:40]:40s} verify failed")
                trace.append({
                    "stage": "candidate", "candidate": cand,
                    "family": fam, "verdict": v, "ms": result.ms,
                    "create_mse": result.create_mse,
                    "create_label": result.create_label,
                })
                # Judge verdict decides.  Creation consistency is an
                # advisory trace signal only: masked-coord recreation is
                # prior-driven in the sparse schema (it carries no problem
                # parameters), so per-candidate ranking by create_mse was
                # measured unreliable (gcd case) and is NOT used to select.
                if v is not None and (best_result is None or
                                      v > (best_result.verdict or -2)):
                    best_result = result
                    best_candidate = cand
            if best_result is not None and best_result.verdict is not None:
                candidate = best_candidate
                # ALU-backed confidence: the ensemble actually accepted it.
                if best_result.verdict >= SOUND:
                    confidence = max(confidence or 0.0, theta)

    # --- EXECUTE: one small ALU pass (1 family x 8 clones) ---
    if gate_family is None:
        ranked = family_scores(problem)
        if ranked and ranked[0][1] > 0:
            gate_family = ranked[0][0]
        else:
            families = llm.plan_families(problem, candidate, None)
            gate_family = families[0]

    gate_result, _ = _verify_candidate(
        alus, canonical, problem, candidate, gate_family, memory, creates,
    )
    verdict = gate_result.verdict
    verdict_str = f"{verdict:+.3f}" if verdict is not None else "n/a"
    print(f"  ALU gate: {gate_family} verdict={verdict_str} "
          f"({gate_result.ms:.0f}ms, {gate_result.mode})")
    if gate_result.create_mse is not None:
        print(f"  creation consistency: masked-predicate MSE="
              f"{gate_result.create_mse:.4f} created-oracle="
              f"{gate_result.create_label} (advisory; judge decides)")
    trace.append({
        "stage": "alu_gate", "family": gate_family,
        "verdict": verdict, "ms": gate_result.ms,
        "create_mse": gate_result.create_mse,
        "create_label": gate_result.create_label,
        "llr": llr if 'llr' in dir() else None,
    })

    # --- DECODE: evidence-theoretic asymmetric gate (2M5) ---
    # SPRT over clone evidence (aliased clones count once), VoI in the
    # undecided zone, conformal per-family sound threshold.
    # Fast-path accept requires ALL of: CU confidence, sound verdict,
    # and SPRT/VoI evidence acceptance.  Everything else routes to FDE,
    # whose iterations soft-combine evidence (HARQ ledger).
    sound_thr = sound_threshold(gate_family)
    conf_ok = confidence is not None and confidence >= theta
    llr = evidence_llr(gate_result.verdicts, bool(getattr(alus, "shared_clones", False)),
                       probs=getattr(gate_result, "probs", None) or None) \
        if gate_result.verdicts else 0.0
    ledger = {"llr": llr}
    sprt_accept = llr >= SPRT_A
    sprt_reject = llr <= SPRT_B
    p_wrong = 1.0 / (1.0 + float(np.exp(np.clip(llr, -30.0, 30.0))))
    voi_accept = (not sprt_reject) and (p_wrong * COST_ERR <= COST_REV)
    alu_ok = verdict is not None and verdict >= sound_thr
    fde_triggered = False
    final_verdict = verdict
    final_answer = candidate
    final_family = gate_family
    print(f"  evidence: LLR={llr:+.2f} (A={SPRT_A:.2f} B={SPRT_B:.2f}) "
          f"P(wrong)~{p_wrong:.3f} sound_thr={sound_thr:.3f}")

    if conf_ok and alu_ok and (sprt_accept or voi_accept):
        print(f"  GATE: ACCEPT (fast path: conf={confidence:.2f} >= "
              f"theta={theta}, verdict={verdict:+.3f} >= {sound_thr:.3f}, "
              f"SPRT {'accept' if sprt_accept else 'VoI'})")
    elif not conf_ok:
        print(f"  GATE: TRIGGER FDE (conf={conf_str} < theta={theta})")
        fde_triggered = True
        final_verdict, final_answer, final_family = _run_fde(
            llm, alus, problem, canonical, candidate, gate_family, verdict,
            max_iters, memory, trace, creates, ledger,
        )
    else:
        print(f"  GATE: TRIGGER FDE (evidence undecided/reject: "
              f"LLR={llr:+.2f}, verdict={verdict!s} vs thr={sound_thr:.3f})")
        fde_triggered = True
        final_verdict, final_answer, final_family = _run_fde(
            llm, alus, problem, canonical, candidate, gate_family, verdict,
            max_iters, memory, trace, creates, ledger,
        )

    accepted = final_verdict is not None and final_verdict >= sound_threshold(final_family)
    verifiable = is_verifiable_problem(problem, canonical)
    if not verifiable:
        print("  NOTE: problem not verifiable by the ALU extractor "
              "(no deterministic parse); verdict is fail-closed "
              "undecidable, answer is NOT ALU-accepted.")
    elapsed = time.time() - t_total
    return {
        "problem": problem,
        "canonical": canonical,
        "verifiable": verifiable,
        "qwen_answer": answer,
        "final": final_answer,
        "final_family": final_family,
        "confidence": confidence,
        "gate_family": gate_family,
        "gate_verdict": verdict,
        "gate_llr": llr,
        "sound_threshold": sound_thr,
        "create_mse": gate_result.create_mse,
        "create_label": gate_result.create_label,
        "fde_triggered": fde_triggered,
        "accepted": accepted,
        "verdict": final_verdict,
        "trace": trace,
        "seconds": elapsed,
        "qwen_seconds": t_qwen,
        "alu_ms": gate_result.ms,
    }


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

def _format_afde_result(result: dict) -> str:
    v = result["verdict"]
    v_str = f"{v:+.3f}" if v is not None else "n/a"
    status = "ACCEPTED" if result["accepted"] else "NOT ACCEPTED"
    path = "full FDE" if result["fde_triggered"] else "AFDE fast path"
    return (
        f"Final answer: {result['final']}\n"
        f"Verdict: {v_str} ({status}, {path}, family="
        f"{result['final_family']})"
    )


def _run_verify_tags(text: str, alus: AluEnsemble, problem: str,
                     canonical: Optional[str]) -> str:
    def repl(match: re.Match) -> str:
        family = match.group(1).strip().lower()
        cand = match.group(2).strip()
        if family not in FAMILY_ID:
            return f"[ALU: unknown family '{family}']"
        result, _ = _verify_candidate(
            alus, canonical, problem, cand, family, None,
        )
        if result.verdict is None:
            return "[ALU: verification failed]"
        return (f"[ALU result: {result.verdict:+.3f} "
                f"({family}, 8 clones, {result.ms:.0f}ms)]")

    return VERIFY_RE.sub(repl, text)


def chat_mode(llm: LLM, alus: AluEnsemble, theta: float, max_iters: int,
              memory: GraphMemory,
              creates: Optional[CreateBridge] = None) -> int:
    print("=" * 68)
    print("2M5 — Dual Judgement+Creation AFDE Chatbot")
    print(f"  CU model:  {llm.ollama.model}")
    print(f"  ALUs:      64 judge clones (8x8), {alus.mode}")
    print(f"  Creation:  {'8 inpainting models' if creates and creates.available else 'unavailable (judge-only)'}")
    print(f"  Models:    {alus.models_dir}")
    print(f"  Gate:      conf >= {theta} AND verdict >= +{SOUND}")
    print("=" * 68)
    print("Commands: /help /quit /threshold /verify /create /generate /afde /memory")
    print()

    messages = [{"role": "system", "content": CHAT_SYSTEM}]
    turn = 0
    last_problem: Optional[str] = None
    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nQwen: Goodbye.")
            return 0

        if not user_input:
            continue
        low = user_input.lower()
        if low in ("/quit", "/exit", "quit", "exit"):
            print("Qwen: Goodbye.")
            return 0
        if user_input in ("/help", "?"):
            print("  /quit                  exit")
            print("  /threshold <n>         confidence gate (default 0.7)")
            print("  /verify <fam> <answer> run 8-clone ALU ensemble")
            print("  /create <fam> <answer> creation-model consistency check")
            print("  /generate <problem>    propose N candidates, verify all")
            print("  /afde <problem>        force full AFDE cycle")
            print("  /memory                graph3d memory stats")
            print("  /status                ALU status")
            print("  Anything else is sent to the CU (Qwen).")
            print()
            continue
        if low.startswith("/threshold"):
            parts = user_input.split()
            if len(parts) == 2:
                try:
                    theta = float(parts[1])
                    print(f"Qwen: threshold set to {theta:.2f}")
                except ValueError:
                    print("Qwen: invalid threshold")
            continue
        if low.startswith("/verify"):
            parts = user_input.split(None, 2)
            if len(parts) != 3:
                print("Qwen: usage: /verify <family> <answer>")
                continue
            _, family, cand = parts
            family = family.strip().lower()
            if family not in FAMILY_ID:
                print(f"Qwen: unknown family. Available: {', '.join(FAMILIES)}")
                continue
            if last_problem is None:
                print("Qwen: no problem in context yet. Ask a math problem or "
                      "use /afde <problem> first.")
                continue
            problem_ctx = last_problem
            result, _ = _verify_candidate(
                alus, resolve_canonical(problem_ctx), problem_ctx,
                cand, family, memory, creates,
            )
            if result.verdict is None:
                print("Qwen: verification failed")
            else:
                status = "VALID" if result.verdict >= SOUND else "INVALID"
                print(f"Qwen: {family} verdict={result.verdict:+.3f} "
                      f"({status}, 8 clones, {result.ms:.0f}ms)")
            continue
        if low.startswith("/create"):
            parts = user_input.split(None, 2)
            if len(parts) != 3:
                print("Qwen: usage: /create <family> <answer>")
                continue
            _, family, cand = parts
            family = family.strip().lower()
            if family not in FAMILY_ID:
                print(f"Qwen: unknown family. Available: {', '.join(FAMILIES)}")
                continue
            if creates is None or not creates.available:
                print("Qwen: creation models unavailable (judge-only mode)")
                continue
            if last_problem is None:
                print("Qwen: no problem in context yet. Ask a math problem or "
                      "use /afde <problem> first.")
                continue
            vec = build_features(resolve_canonical(last_problem),
                                 last_problem, cand, family)
            raw = vec * SD + MU
            created = creates.create(family, raw)
            if created is None:
                print("Qwen: creation failed")
                continue
            mse = float(np.mean([(created[c] - raw[c]) ** 2
                                 for c in CREATE_MASK_COORDS]))
            lab = _oracle_label_raw(created)
            bits = " ".join(f"{c}={created[c]:.2f}" for c in
                            (50, 53, 55, 57, 59, 60, 61))
            print(f"Qwen: {family} created-oracle={lab} masked-MSE={mse:.4f} "
                  f"predicates[{bits}] (candidate row: "
                  + " ".join(f"{raw[c]:.2f}" for c in (50, 53, 55, 57, 59, 60, 61))
                  + ")")
            continue
        if low.startswith("/generate"):
            problem = user_input[len("/generate"):].strip()
            if not problem:
                print("Qwen: usage: /generate <problem>")
                continue
            last_problem = problem
            result = solve_one_afde(
                llm, alus, problem, theta, max_iters,
                generate=True, memory=memory, creates=creates,
            )
            print(f"\nQwen: {_format_afde_result(result)}\n")
            messages.append({"role": "user", "content": problem})
            messages.append({"role": "assistant",
                             "content": _format_afde_result(result)})
            continue
        if low.startswith("/afde"):
            problem = user_input[len("/afde"):].strip()
            if not problem:
                print("Qwen: usage: /afde <problem>")
                continue
            last_problem = problem
            result = solve_one_afde(
                llm, alus, problem, theta, max_iters, memory=memory,
                creates=creates,
            )
            print(f"\nQwen: {_format_afde_result(result)}\n")
            messages.append({"role": "user", "content": problem})
            messages.append({"role": "assistant",
                             "content": _format_afde_result(result)})
            continue
        if low.startswith("/memory"):
            print(f"Qwen: graph3d memory entries: {memory.count()} "
                  f"(/tmp/2m4_memory.txt)")
            continue
        if low.startswith("/status"):
            print(f"Qwen: ALUs={alus.mode}, models={alus.models_dir}, "
                  f"families={len(FAMILIES)}, clones=8, theta={theta}")
            continue

        turn += 1
        messages.append({"role": "user", "content": user_input})

        if is_math_problem(user_input):
            last_problem = user_input
            try:
                result = solve_one_afde(
                    llm, alus, user_input, theta, max_iters, memory=memory,
                    creates=creates,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"Qwen: error: {exc}")
                continue
            reply = _format_afde_result(result)
            print(f"\nQwen: {reply}\n")
            messages.append({"role": "assistant", "content": reply})
            continue

        # Conversational turn: CU may request verifications with tags.
        try:
            response = llm.chat(messages)
            if VERIFY_RE.search(response):
                response = _run_verify_tags(
                    response, alus, user_input, resolve_canonical(user_input),
                )
                messages.append({"role": "assistant", "content": response})
                messages.append({
                    "role": "user",
                    "content": "[ALU results inserted above.] Continue "
                               "naturally and state your conclusion.",
                })
                response = llm.chat(messages)
            messages.append({"role": "assistant", "content": response})
        except Exception as exc:  # noqa: BLE001
            print(f"Qwen: error: {exc}")
            messages.pop()
            continue

        print(f"\nQwen: {response}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

DEMO_PROBLEMS = [
    ("Solve for x: 2x + 3 = 7", "2x + 3 = 7"),
    ("Solve x^2 - 5x + 6 = 0", "x^2 - 5x + 6 = 0"),
    ("What is the derivative of x^3?", "derivative of x^3"),
    ("What is the gcd of 48 and 18?", "gcd of 48 and 18"),
    ("What is the determinant of [[1,2],[3,4]]?",
     "determinant of [[1,2],[3,4]]"),
    ("What is 2^4 mod 7?", "2^4 mod 7"),
]


def list_algos() -> int:
    print("Supported I7 verifier algorithms (algorithm -> family):")
    for name, fam in sorted(ALGO_FAMILY.items()):
        print(f"  {name:28s} -> {fam}")
    print(f"\nFamilies ({len(FAMILIES)}): {', '.join(FAMILIES)}")
    print(f"ALUs: {len(FAMILIES)} families x 8 clones = 64 judge slots (~10.8M params each)")
    print(f"Creation: {len(FAMILIES)} inpainting models (~19.4M params each)")
    print(f"Calibrated KNOWN_PROBLEMS: {len(KNOWN_PROBLEMS)} entries")
    print(f"Models dir: {MODELS_DIR}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description="2M5 — dual judgement+creation AFDE system")
    ap.add_argument("--chat", action="store_true",
                    help="interactive CU chat (default if no --problem)")
    ap.add_argument("--problem", action="append", default=None,
                    help="problem to solve (repeatable)")
    ap.add_argument("--generate", action="store_true",
                    help="generative mode: Qwen proposes N, ALUs verify all")
    ap.add_argument("--n-candidates", type=int, default=3)
    ap.add_argument("--threshold", type=float, default=DEFAULT_THETA)
    ap.add_argument("--max-iters", type=int, default=3)
    ap.add_argument("--ollama-host", default=DEFAULT_OLLAMA_HOST)
    ap.add_argument("--ollama-port", type=int, default=DEFAULT_OLLAMA_PORT)
    ap.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL)
    ap.add_argument("--models-dir", default=MODELS_DIR)
    ap.add_argument("--alu-plugin", default=ALU_PLUGIN)
    ap.add_argument("--create-plugin", default=CREATE_PLUGIN)
    ap.add_argument("--no-create", action="store_true",
                    help="disable creation models (judge-only, like 2M4)")
    ap.add_argument("--graph3d-plugin", default=GRAPH3D_PLUGIN)
    ap.add_argument("--cpu-bin", default=CPU_BIN)
    ap.add_argument("--shared-clones", action="store_true",
                    help="alias one graph across clones (low-memory debug)")
    ap.add_argument("--no-memory", action="store_true")
    ap.add_argument("--list-algos", action="store_true")
    ap.add_argument("--demo", action="store_true",
                    help="run the calibrated demo problem set")
    args = ap.parse_args()

    if args.list_algos:
        return list_algos()

    ollama = OllamaClient(args.ollama_host, args.ollama_port,
                          args.ollama_model)
    ok, models = ollama.available()
    if not ok:
        print(f"ERROR: Ollama model '{args.ollama_model}' not available at "
              f"{ollama.base}.", file=sys.stderr)
        print(f"Available: {', '.join(models) if models else '(none)'}",
              file=sys.stderr)
        print(f"Try: ollama pull {args.ollama_model}", file=sys.stderr)
        return 1

    if not os.path.isdir(args.models_dir):
        print(f"ERROR: models dir not found: {args.models_dir}\n"
              f"Run: generation_2/2M/2M5/scripts/prepare_2m5.sh",
              file=sys.stderr)
        return 2

    alus = AluEnsemble(
        models_dir=args.models_dir, plugin_path=args.alu_plugin,
        cpu_bin=args.cpu_bin,
        # --shared-clones forces sharing; otherwise auto-detect alias trees
        # (store_true default False would otherwise force 64 loads).
        shared_clones=True if args.shared_clones else None,
    )
    creates = None
    if not args.no_create:
        creates = CreateBridge(models_dir=args.models_dir,
                               plugin_path=args.create_plugin)
        if not creates.available:
            creates = None
    memory = GraphMemory(args.graph3d_plugin, enabled=not args.no_memory)
    llm = LLM(ollama)

    try:
        if args.demo:
            results = []
            for shown, canonical in DEMO_PROBLEMS:
                print(f"\n=== {shown} ===")
                res = solve_one_afde(
                    llm, alus, shown, args.threshold, args.max_iters,
                    generate=args.generate, n_candidates=args.n_candidates,
                    memory=memory, creates=creates,
                )
                print(f"  => {_format_afde_result(res)}")
                results.append(res)
            accepted = sum(1 for r in results if r["accepted"])
            print(f"\n=== DEMO SUMMARY: {accepted}/{len(results)} accepted ===")
            for r in results:
                v = r["verdict"]
                print(f"  {r['problem'][:44]:44s} "
                      f"verdict={v:+.3f}" if v is not None
                      else f"  {r['problem'][:44]:44s} verdict=n/a")
            return 0

        if args.problem:
            for problem in args.problem:
                print(f"\n=== {problem} ===")
                res = solve_one_afde(
                    llm, alus, problem, args.threshold, args.max_iters,
                    generate=args.generate, n_candidates=args.n_candidates,
                    memory=memory, creates=creates,
                )
                print(f"\nQwen: {_format_afde_result(res)}\n")
            return 0

        return chat_mode(llm, alus, args.threshold, args.max_iters, memory,
                         creates)
    finally:
        alus.close()
        if creates is not None:
            creates.close()


if __name__ == "__main__":
    raise SystemExit(main())
