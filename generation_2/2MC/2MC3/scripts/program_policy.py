#!/usr/bin/env python3
"""2MC3 M6: program-token policy trained with exact-checker GRPO.

Witness programs are prefix token sequences over a small polynomial grammar:

  leaves  t | p | q | 0 | 1 | 2          (p, q are the prompt parameters)
  ops     add | sub | mul | pow2

A witness is two component programs <P0, P1>.  A prefix sequence is valid
when the slot counter returns to zero within the token budget.  The policy
is a masked-softmax MLP over the derivation state; the reward is the exact
checker's acceptance of the decoded witness (1/0), with the group mean as the
baseline (GRPO-style advantage).  Nothing but the checker accepts.

Metrics: exact acceptance rate and distinct accepted witnesses per prompt,
for the trained policy vs a uniform-random policy, on held-out wild prompts.

Usage:
  python3 generation_2/2MC/2MC3/scripts/program_policy.py \
      [--iters 300] [--group 8] [--batch-prompts 8] [--seed 1]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from fractions import Fraction as F

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import wild_common as W  # noqa: E402

LEAVES = ["t", "p", "np", "q", "0", "1", "2"]
OPS = {"add": 2, "sub": 2, "mul": 2, "pow2": 1}
LIB_OPS = {"A0": 2, "A1": 2}   # A0(a,b)=a*t+b, A1=A0*(1+t)
BASE_VOCAB = LEAVES + list(OPS)
LIB_VOCAB = BASE_VOCAB + list(LIB_OPS)
VOCAB = BASE_VOCAB
VIDX = {v: i for i, v in enumerate(VOCAB)}
ARITY = {v: 0 for v in LEAVES}
ARITY.update(OPS)
MAXTOK = 16  # per component


def set_library(on):
    global VOCAB, VIDX, ARITY, NIN
    VOCAB = LIB_VOCAB if on else BASE_VOCAB
    VIDX = {v: i for i, v in enumerate(VOCAB)}
    ARITY = {v: 0 for v in LEAVES}
    ARITY.update(OPS)
    if on:
        ARITY.update(LIB_OPS)
    NIN = 4 + 3 + 6 + 3 + len(OPS) + 4 * len(VOCAB)


def allowed(need, emitted):
    """Tokens that keep the prefix completable within the token budget."""
    if need <= 0 or emitted >= MAXTOK:
        return []
    slots_left = MAXTOK - emitted
    out = []
    for tok in VOCAB:
        new_need = need + ARITY[tok] - 1
        if 0 <= new_need <= slots_left - 1:
            out.append(tok)
    return out


def apply_op(tok, args):
    if tok == "pow2":
        a = args[0]
        # degree-2 truncation of the exact square
        return (a[1] * a[1] + 2 * a[0] * a[2], 2 * a[1] * a[2],
                a[2] * a[2])
    a, b = args
    if tok == "A0":
        # A0(a,b) = a*t + b, degree-2 truncated
        return (a[1] + b[0], a[2] + b[1], b[2])
    if tok == "A1":
        # A1(a,b) = A0(a,b) * (1 + t)
        base = (a[1] + b[0], a[2] + b[1], b[2])
        return (base[0] + base[1], base[1] + base[2], base[2])
    if tok == "add":
        return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
    if tok == "sub":
        return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
    return (a[0] * b[2] + a[1] * b[1] + a[2] * b[0],
            a[1] * b[2] + a[2] * b[1], a[2] * b[2])


def state_features(task, comp, need, emitted, stack, prev_comp, opcount,
                   toks):
    t0 = F(task["t0"])
    pf = W.C.features(t0.numerator, t0.denominator, task["distinct"])
    scale = 1.0 + abs(float(t0))
    top = stack[-1] if stack else (F(0), F(0), F(0))
    second = stack[-2] if len(stack) > 1 else (F(0), F(0), F(0))
    prev = prev_comp if prev_comp is not None else (F(0), F(0), F(0))
    feats = list(pf)
    feats += [float(comp), float(need), emitted / MAXTOK,
              float(top[0]) / scale, float(top[1]) / scale, float(top[2]),
              float(second[0]) / scale, float(second[1]) / scale,
              float(second[2]),
              float(prev[0]) / scale, float(prev[1]) / scale, float(prev[2])]
    feats += [opcount.get(k, 0) / MAXTOK for k in OPS]
    for tok in (toks[-4:] + [None] * 4)[:4]:
        one = [0.0] * len(VOCAB)
        if tok is not None:
            one[VIDX[tok]] = 1.0
        feats += one
    return np.asarray(feats, dtype=np.float64)


NIN = 0  # set by set_library()
ACT_KIND = 0  # 0 tanh, 1 relu, 2 gelu (tanh approximation)


def act_f(x):
    if ACT_KIND == 1:
        return np.maximum(x, 0.0)
    if ACT_KIND == 2:
        c = 0.7978845608028654
        return 0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x ** 3)))
    return np.tanh(x)


def dact_f(x):
    if ACT_KIND == 1:
        return (x > 0).astype(np.float64)
    if ACT_KIND == 2:
        c = 0.7978845608028654
        t = np.tanh(c * (x + 0.044715 * x ** 3))
        return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * c * (
            1 + 3 * 0.044715 * x * x)
    return 1.0 - np.tanh(x) ** 2


class Policy:
    def __init__(self, nin, nh, nout, seed):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0, np.sqrt(2.0 / nin), (nin, nh)),
            "b1": np.zeros(nh),
            "W2": rng.normal(0, np.sqrt(2.0 / nh), (nh, nh)),
            "b2": np.zeros(nh),
            "W3": rng.normal(0, np.sqrt(2.0 / nh), (nh, nout)),
            "b3": np.zeros(nout),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0

    def forward(self, x):
        P = self.params
        z1 = x @ P["W1"] + P["b1"]
        h1 = act_f(z1)
        z2 = h1 @ P["W2"] + P["b2"]
        h2 = act_f(z2)
        return z1, h1, z2, h2, h2 @ P["W3"] + P["b3"]

    def sample(self, x, mask, rng):
        z1, h1, z2, h2, logits = self.forward(x)
        logits = np.where(mask, logits, -1e30)
        z = logits - logits.max()
        pr = np.exp(z)
        pr /= pr.sum()
        a = int(rng.choice(len(pr), p=pr))
        return a, (z1, h1, z2, h2, a, pr)

    def copy(self):
        new = Policy.__new__(Policy)
        new.params = {k: v.copy() for k, v in self.params.items()}
        new.m = {k: v.copy() for k, v in self.m.items()}
        new.v = {k: v.copy() for k, v in self.v.items()}
        new.t = self.t
        return new

    def grad_step(self, grads, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for k, g in grads.items():
            self.m[k] = beta1 * self.m[k] + (1 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1 - beta2) * (g * g)
            mh = self.m[k] / (1 - beta1 ** self.t)
            vh = self.v[k] / (1 - beta2 ** self.t)
            self.params[k] -= lr * mh / (np.sqrt(vh) + eps)


def build_trace(policy, task, rng):
    p, q = F(task["t0"]).numerator, F(task["t0"]).denominator
    comps, logps, states = [], [], []
    for comp in (0, 1):
        stack, pending, need, emitted, opcount = [], [], 1, 0, {}
        toks = []
        while need > 0 and emitted < MAXTOK:
            x = state_features(task, comp, need, emitted, stack,
                               comps[-1] if comps else None, opcount, toks)
            mask = np.zeros(len(VOCAB), dtype=bool)
            for tok in allowed(need, emitted):
                mask[VIDX[tok]] = True
            a, (_z1, _h1, _z2, _h2, ai, pr) = policy.sample(x, mask, rng)
            logps.append(np.log(pr[ai] + 1e-20))
            states.append((x, mask, ai))
            tok = VOCAB[a]
            toks.append(tok)
            emitted += 1
            need += ARITY[tok] - 1
            if ARITY[tok] == 0:
                if tok == "t":
                    stack.append((F(0), F(1), F(0)))
                elif tok == "p":
                    stack.append((F(0), F(0), F(p)))
                elif tok == "np":
                    stack.append((F(0), F(0), F(-p)))
                elif tok == "q":
                    stack.append((F(0), F(0), F(q)))
                else:
                    stack.append((F(0), F(0), F(int(tok))))
            else:
                opcount[tok] = opcount.get(tok, 0) + 1
                pending.append([tok, ARITY[tok], []])
            while pending and len(stack) >= pending[-1][1]:
                op, ar, collected = pending[-1]
                take = ar - len(collected)
                collected += stack[-take:]
                del stack[-take:]
                if len(collected) == ar:
                    pending.pop()
                    stack.append(apply_op(op, collected))
                else:
                    break
            if any(_too_big(v) for v in stack) or any(
                    _too_big(v) for _op, _ar, args_ in pending
                    for v in args_):
                return 0.0, False, (logps, states, None)
        if need != 0 or pending or len(stack) != 1:
            return 0.0, False, (logps, states, None)
        comps.append(stack[0])
    coef = comps[0] + comps[1]
    res = W.check_candidate(W.C.format_candidate(coef), F(task["t0"]),
                            task["distinct"])
    # Reject trivial zero-polynomial witnesses: they are checker-valid but
    # teach nothing (the curriculum, not the contract, excludes them).
    nontrivial = comps[0] != (F(0), F(0), F(0)) and \
        comps[1] != (F(0), F(0), F(0))
    accepted = bool(res["accepted"] and nontrivial)
    if accepted:
        reward = 1.0
    else:
        # verifier-shaped dense reward; the exact checker still gates eval.
        t0 = F(task["t0"])
        e0 = comps[0][0] * t0 * t0 + comps[0][1] * t0 + comps[0][2]
        e1 = comps[1][0] * t0 * t0 + comps[1][1] * t0 + comps[1][2]
        pen = (abs(float(e0)) + abs(float(e1))) / (1.0 + abs(float(t0)) ** 2)
        if task["distinct"] and _norm(comps[0]) == _norm(comps[1]):
            pen += 1.0
        reward = 0.5 * float(np.exp(-pen))
    return reward, accepted, (logps, states,
                              (_norm(comps[0]), _norm(comps[1])))


def _too_big(c, bits=256):
    return any(max(abs(x.numerator).bit_length(), x.denominator.bit_length())
               > bits for x in c)


def _norm(c):
    nz = next((x for x in c if x != 0), F(0))
    if nz == 0:
        return (F(0),)
    return tuple(x / nz for x in c)


def expert_tokens(task):
    """Checker-verified seed program.

    p0 = q*t - p; p1 = p0 (not distinct) or p0*(1+t) (distinct).  Both
    components are nonzero, and with distinct=1 they are never scalar
    multiples (p0*(1+t) has leading coefficient q, p0 has 0; the base
    grammar's p0 + t*pow2... fallback below uses p0 + t^2 at t0 = 0).
    """
    if "A0" in VOCAB:
        p0 = ["A0", "q", "np"]
        return p0 + (["A1", "q", "np"] if task["distinct"] else p0)
    p0 = ["sub", "mul", "q", "t", "p"]
    if not task["distinct"]:
        return p0 + p0
    # p1 must be a complete prefix expression of its own.
    if F(task["t0"]) == 0:
        # p0 = q*t; p0 + t^2 shares the root 0 and is not a scalar multiple.
        return p0 + ["add"] + p0 + ["pow2", "t"]
    return p0 + ["mul"] + p0 + ["add", "1", "t"]


def build_forced(policy, task, tokens):
    """Teacher-forced rollout; returns states (x, mask, target)."""
    p, q = F(task["t0"]).numerator, F(task["t0"]).denominator
    comps, states = [], []
    pos = 0
    for comp in (0, 1):
        stack, pending, need, emitted, opcount = [], [], 1, 0, {}
        toks = []
        while need > 0 and emitted < MAXTOK and pos < len(tokens):
            x = state_features(task, comp, need, emitted, stack,
                               comps[-1] if comps else None, opcount, toks)
            mask = np.zeros(len(VOCAB), dtype=bool)
            for tok in allowed(need, emitted):
                mask[VIDX[tok]] = True
            tok = tokens[pos]
            if not mask[VIDX[tok]]:
                return None
            states.append((x, mask, VIDX[tok]))
            pos += 1
            toks.append(tok)
            emitted += 1
            need += ARITY[tok] - 1
            if ARITY[tok] == 0:
                if tok == "t":
                    stack.append((F(0), F(1), F(0)))
                elif tok == "p":
                    stack.append((F(0), F(0), F(p)))
                elif tok == "np":
                    stack.append((F(0), F(0), F(-p)))
                elif tok == "q":
                    stack.append((F(0), F(0), F(q)))
                else:
                    stack.append((F(0), F(0), F(int(tok))))
            else:
                opcount[tok] = opcount.get(tok, 0) + 1
                pending.append([tok, ARITY[tok], []])
            while pending and len(stack) >= pending[-1][1]:
                op, ar, collected = pending[-1]
                take = ar - len(collected)
                collected += stack[-take:]
                del stack[-take:]
                if len(collected) == ar:
                    pending.pop()
                    stack.append(apply_op(op, collected))
                else:
                    break
            if any(_too_big(v) for v in stack) or any(
                    _too_big(v) for _op, _ar, args_ in pending
                    for v in args_):
                return None
        if need != 0 or pending or len(stack) != 1:
            return None
        comps.append(stack[0])
    return states


def ce_grad(policy, states):
    grads = {k: np.zeros_like(v) for k, v in policy.params.items()}
    for x, mask, a in states:
        z1, h1, z2, h2, logits = policy.forward(x)
        logits = np.where(mask, logits, -1e30)
        z = logits - logits.max()
        pr = np.exp(z)
        pr /= pr.sum()
        dz = pr.copy()
        dz[a] -= 1.0
        grads["W3"] += np.outer(h2, dz)
        grads["b3"] += dz
        dh2 = (dz @ policy.params["W3"].T) * dact_f(z2)
        grads["W2"] += np.outer(h1, dh2)
        grads["b2"] += dh2
        dh1 = (dh2 @ policy.params["W2"].T) * dact_f(z1)
        grads["W1"] += np.outer(x, dh1)
        grads["b1"] += dh1
    return grads


def policy_grad(policy, states, adv, ref=None, beta=0.0):
    grads = {k: np.zeros_like(v) for k, v in policy.params.items()}
    for (x, mask, a), ad in zip(states, adv):
        z1, h1, z2, h2, logits = policy.forward(x)
        logits = np.where(mask, logits, -1e30)
        z = logits - logits.max()
        pr = np.exp(z)
        pr /= pr.sum()
        H = -float(np.sum(pr * np.log(pr + 1e-20)))
        # Loss L = -ad*log pi(a) - 0.01*H + beta*KL(pi||ref); return dL/dlogits
        # so grad_step's descent update performs policy ascent on reward.
        # d(-ad*log pi(a))/dz = ad*(pr - onehot(a));
        # d(-H)/dz = pr*(log pr + H).
        dz = ad * pr + 0.01 * pr * (np.log(pr + 1e-20) + H)
        dz[a] -= ad
        if ref is not None and beta > 0.0:
            _rz1, _rh1, _rz2, _rh2, rlogits = ref.forward(x)
            rlogits = np.where(mask, rlogits, -1e30)
            rz = rlogits - rlogits.max()
            pref = np.exp(rz)
            pref /= pref.sum()
            logpr = np.log(pr + 1e-20)
            kl = float(np.sum(pr * (logpr - np.log(pref + 1e-20))))
            dz += beta * pr * (logpr - np.log(pref + 1e-20) - kl)
        grads["W3"] += np.outer(h2, dz)
        grads["b3"] += dz
        dh2 = (dz @ policy.params["W3"].T) * dact_f(z2)
        grads["W2"] += np.outer(h1, dh2)
        grads["b2"] += dh2
        dh1 = (dh2 @ policy.params["W2"].T) * dact_f(z1)
        grads["W1"] += np.outer(x, dh1)
        grads["b1"] += dh1
    return grads


def evaluate(policy, tasks, rng, samples=16, uniform=False):
    solved, uniq = 0, []
    for task in tasks:
        acc = set()
        for _ in range(samples):
            if uniform:
                ok, key = _uniform_sample(task, rng)
            else:
                _r, ok, info = build_trace(policy, task, rng)
                key = info[2] if info else None
            if ok:
                acc.add(key)
        solved += bool(acc)
        uniq.append(len(acc))
    return solved / len(tasks), float(np.mean(uniq))


class _Uni:
    def sample(self, x, mask, rng):
        idx = np.where(mask)[0]
        a = int(rng.choice(idx))
        pr = np.zeros(len(mask))
        pr[a] = 1.0
        return a, (None, None, None, None, a, pr)


def _uniform_sample(task, rng):
    _r, ok, info = build_trace(_Uni(), task, rng)
    return ok, (info[2] if info else None)


def sample_sequences(policy, tasks, rng, samples=16):
    seqs = []
    for task in tasks:
        seq = []
        for _ in range(samples):
            _r, ok, _info = build_trace(policy, task, rng)
            seq.append(bool(ok))
        seqs.append(seq)
    return seqs


def sprt_decision(seq, p0, p1, alpha, beta):
    """Wald SPRT on the per-sample accept Bernoulli; returns (n, H)."""
    A = np.log((1 - beta) / alpha)
    B = np.log(beta / (1 - alpha))
    llr = 0.0
    for n, ok in enumerate(seq, 1):
        llr += np.log(p1 / p0) if ok else np.log((1 - p1) / (1 - p0))
        if llr >= A:
            return n, "H1"
        if llr <= B:
            return n, "H0"
    return len(seq), "H1" if any(seq) else "H0"


def conformal_cap(seqs, alpha=0.05):
    """Split-conformal first-accept cap calibrated on `seqs`.

    K is the (1-alpha) empirical quantile of the first-accept step; a
    prompt with no accept inside the window counts as len(s)+1 (a miss at
    every K <= len(s)).  K is clipped to [1, samples].
    """
    firsts = [next((i + 1 for i, ok in enumerate(s) if ok), len(s) + 1)
              for s in seqs]
    K = int(np.quantile(firsts, 1 - alpha, method="higher"))
    return max(1, min(K, len(seqs[0])))


def stopping_report(seqs, K, alpha=0.05, beta=0.1, p0=0.5, p1=0.8):
    """SPRT + conformal stopping with cap K (calibrate K on a separate split,
    e.g. val, then apply the same K to every reported split)."""
    fixed = [any(s) for s in seqs]
    spr = [sprt_decision(s, p0, p1, alpha, beta) for s in seqs]
    spr_solved = [h == "H1" and any(s) for s, (_n, h) in zip(seqs, spr)]
    fn = sum(1 for f, d in zip(fixed, spr_solved) if f and not d)
    used, missed = [], 0
    for s, f in zip(seqs, fixed):
        fa = next((i + 1 for i, ok in enumerate(s) if ok), len(s) + 1)
        used.append(min(fa, K))
        if f and fa > K:
            missed += 1
    n_fixed = sum(len(s) for s in seqs)
    return {
        "fixed_solved": round(float(np.mean(fixed)), 4),
        "sprt_mean_samples": round(float(np.mean([n for n, _h in spr])), 3),
        "sprt_solved": round(float(np.mean(spr_solved)), 4),
        "sprt_false_negative": fn,
        "conformal_K": K,
        "conformal_mean_samples": round(float(np.mean(used)), 3),
        "conformal_missed": missed,
        "fixed_samples": n_fixed,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--batch-prompts", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--pretrain-iters", type=int, default=40)
    ap.add_argument("--kl-beta", type=float, default=0.5)
    ap.add_argument("--act", default="tanh", choices=("tanh", "relu", "gelu"))
    ap.add_argument("--library", action="store_true",
                    help="include the M5 abstractions A0/A1 in the grammar")
    ap.add_argument("--expert-iters", type=int, default=0,
                    help="STaR-style iterations: sample, keep exact accepts, "
                         "retrain by cross-entropy")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save-ckpt", default=None,
                    help="npz path for the final policy parameters")
    ap.add_argument("--load-ckpt", default=None,
                    help="skip training and evaluate this npz checkpoint")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    global ACT_KIND
    ACT_KIND = {"tanh": 0, "relu": 1, "gelu": 2}[args.act]
    set_library(args.library)
    rng = np.random.default_rng(args.seed)
    tasks = [t for t in W.build_tasks() if t.get("t0")]
    train = [t for t in tasks if t["split"] == "train"]
    val = [t for t in tasks if t["split"] == "val"]
    interp = [t for t in tasks if t["split"] == "test_interp"]
    wild = [t for t in tasks if t["split"] == "test_wild"]
    policy = Policy(NIN, 64, len(VOCAB), args.seed)
    if args.load_ckpt:
        data = np.load(args.load_ckpt)
        policy.params = {k: np.asarray(data["p_" + k]) for k in policy.params}
        args.pretrain_iters = 0
        args.expert_iters = 0
        args.iters = 0
    if args.pretrain_iters > 0:
        print(f"behavior cloning {args.pretrain_iters} iters on verified seeds")
        for pit in range(1, args.pretrain_iters + 1):
            batch = [train[i] for i in rng.choice(len(train),
                                                 size=args.batch_prompts,
                                                 replace=False)]
            states = []
            for task in batch:
                st = build_forced(policy, task, expert_tokens(task))
                if st:
                    states += st
            policy.grad_step(ce_grad(policy, states), args.lr)
            if pit % 20 == 0 or pit == 1:
                sv, uv = evaluate(policy, val, rng)
                print(f"  pretrain {pit:3d} val acc={sv:.3f} unique={uv:.2f}")
    for eit in range(1, args.expert_iters + 1):
        batch = [train[i] for i in rng.choice(len(train),
                                             size=args.batch_prompts,
                                             replace=False)]
        states, n_ok = [], 0
        for task in batch:
            for _ in range(args.group):
                _r, ok, info = build_trace(policy, task, rng)
                if ok:
                    n_ok += 1
                    states += info[1]
        if states:
            policy.grad_step(ce_grad(policy, states), args.lr)
        sv, uv = evaluate(policy, val, rng)
        print(f"expert {eit:3d} accepted={n_ok}/{len(batch)*args.group} "
              f"val acc={sv:.3f} unique={uv:.2f}")
    ref_policy = policy.copy()
    for it in range(1, args.iters + 1):
        batch = [train[i] for i in rng.choice(len(train),
                                             size=args.batch_prompts,
                                             replace=False)]
        all_states, all_adv = [], []
        for task in batch:
            group = [build_trace(policy, task, rng)
                     for _ in range(args.group)]
            rewards = np.array([g[1] for g in group], dtype=np.float64)
            mean = rewards.mean()
            for _reward, ok, info in group:
                if info is None:
                    continue
                adv = float(np.clip(float(ok) - mean, -1.0, 1.0))
                logps, states, _key = info
                all_adv += [adv] * len(states)
                all_states += states
        if all_states:
            grads = policy_grad(policy, all_states, all_adv,
                                ref_policy, args.kl_beta)
            policy.grad_step(grads, args.lr)
        if it % 50 == 0 or it == 1:
            sv, uv = evaluate(policy, val, rng)
            print(f"iter {it:4d}  val acc={sv:.3f} unique={uv:.2f} "
                  f"steps={len(all_states)}")
    out = {}
    print("\nfinal evaluation (16 samples/prompt):")
    for name, ts in (("val", val), ("test_interp", interp),
                     ("test_wild", wild)):
        learned = evaluate(policy, ts, rng)
        unif = evaluate(policy, ts, rng, uniform=True)
        out[name] = {"policy_acc": learned[0], "policy_unique": learned[1],
                     "uniform_acc": unif[0], "uniform_unique": unif[1]}
        print(f"{name:12s} policy acc={learned[0]:.3f} unique={learned[1]:.2f}"
              f" | uniform acc={unif[0]:.3f} unique={unif[1]:.2f}")
    # SPRT / conformal early stopping (post-hoc on fresh 16-sample runs).
    # The conformal cap K is calibrated on val only and then applied
    # unchanged to test_interp and test_wild; the val row is in-sample.
    print("\nstopping analysis (16 samples/prompt fixed):")
    out["stopping"] = {}
    seqs_by = {}
    for name, ts in (("val", val), ("test_interp", interp),
                     ("test_wild", wild)):
        seqs_by[name] = sample_sequences(policy, ts, rng)
    K = conformal_cap(seqs_by["val"])
    for name in ("val", "test_interp", "test_wild"):
        r = stopping_report(seqs_by[name], K)
        r["conformal_K"] = K
        r["conformal_calibrated_on"] = "val"
        r["conformal_in_sample"] = (name == "val")
        out["stopping"][name] = r
        print(f"{name:12s} fixed solved={r['fixed_solved']:.3f} | "
              f"SPRT n={r['sprt_mean_samples']:.2f} solved={r['sprt_solved']:.3f} "
              f"fn={r['sprt_false_negative']} | "
              f"conformal K={r['conformal_K']} "
              f"n={r['conformal_mean_samples']:.2f} "
              f"missed={r['conformal_missed']}")
    if args.save_ckpt:
        np.savez(args.save_ckpt, **{"p_" + k: v for k, v in policy.params.items()})
    if args.out_json:
        with open(args.out_json, "w") as fh:
            json.dump(out, fh, indent=1)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
