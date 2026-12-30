#!/usr/bin/env python3
"""2MC5 N2: small program-token policy over the shared exact language.

State-MLP baseline (same family as 2MC3 M6, ~9k-11k parameters) for the new
2MC5 grammars:

  poly_vector_value   two polynomial components over t, leaves p,q,np,u,v
  matrix_spectrum     four scalar entry programs, leaves tr,det

Training is identical in shape to 2MC3 M6: behaviour cloning on the declared
expert programs, then STaR-style expert iteration (sample a group, keep only
exact-checker accepts, retrain by cross-entropy).  The exact checker is the
only acceptance test.

Usage:
  python3 generation_2/2MC/2MC5/scripts/policy5.py \
      --grammar poly_vector_value [--pretrain-iters 40] [--expert-iters 40] \
      [--seed 1] [--out-json PATH] [--save-ckpt PATH]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from fractions import Fraction as F

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "generation_2", "2MC", "2MC3",
                                "scripts"))
import lang5 as L  # noqa: E402
import program_policy as PP  # noqa: E402

MAXTOK = L.MAXTOK


def _slog(x: float) -> float:
    if x == 0.0:
        return 0.0
    return math.copysign(math.log1p(abs(x)), x)


def prompt_features(task):
    g = task["grammar"]
    env = {k: F(v) for k, v in task["env"].items()}
    if g == "poly_vector_value":
        t0 = float(env["p"] / env["q"])
        return [_slog(t0), _slog(float(env["p"])),
                math.log1p(float(env["q"])), _slog(float(env["u"])),
                _slog(float(env["v"])), float(task["spec"]["distinct"])]
    if g == "matrix_spectrum":
        return [_slog(float(env["tr"])), _slog(float(env["det"])),
                0.0, 0.0, 0.0, 0.0]
    raise ValueError(g)


def _scale(task):
    env = {k: F(v) for k, v in task["env"].items()}
    m = max([1.0] + [abs(float(v)) for v in env.values()])
    return m


def _pad3(v, mode, scale):
    if mode == "poly":
        return [float(v[0]) / scale, float(v[1]) / scale,
                float(v[2]) / scale]
    return [0.0, 0.0, float(v) / scale]


def _leaf_value(tok, env, mode):
    if tok in L.CONST:
        val = L.CONST[tok]
        return val if mode == "frac" else (F(0), F(0), val)
    if tok in env:
        val = F(env[tok])
        return val if mode == "frac" else (F(0), F(0), val)
    if mode == "poly" and tok == "t":
        return L.T_POLY
    raise ValueError(f"not a leaf: {tok}")


def _too_big(v, bits=256):
    vals = v if isinstance(v, tuple) else (v,)
    return any(max(abs(x.numerator).bit_length(),
                   x.denominator.bit_length()) > bits for x in vals)


def allowed(vocab, arity, need, emitted):
    if need <= 0 or emitted >= MAXTOK:
        return []
    slots_left = MAXTOK - emitted
    out = []
    for tok in vocab:
        new_need = need + arity[tok] - 1
        if 0 <= new_need <= slots_left - 1:
            out.append(tok)
    return out


def state_features(task, tokidx, arity, vocab, ncomp, mode, comp, need,
                   emitted, stack, prev_comp, opcount, toks, ops):
    scale = _scale(task)
    top = stack[-1] if stack else None
    second = stack[-2] if len(stack) > 1 else None
    prev = prev_comp
    feats = list(prompt_features(task))
    feats += [float(comp) / max(1, ncomp - 1), need / MAXTOK,
              emitted / MAXTOK]
    for v in (top, second, prev):
        feats += [0.0, 0.0, 0.0] if v is None else _pad3(v, mode, scale)
    feats += [opcount.get(k, 0) / MAXTOK for k in ops]
    for tok in (toks[-4:] + [None] * 4)[:4]:
        one = [0.0] * len(vocab)
        if tok is not None:
            one[tokidx[tok]] = 1.0
        feats += one
    return np.asarray(feats, dtype=np.float64)


class Grammar:
    def __init__(self, task):
        self.task = task
        meta = L.grammar_meta(task)
        self.grammar = meta["grammar"]
        self.mode = meta["mode"]
        self.ncomp = meta["ncomp"]
        self.vocab = meta["vocab"]
        self.arity = meta["arity"]
        self.tokidx = {t: i for i, t in enumerate(self.vocab)}
        self.ops = sorted({t for t in self.vocab if self.arity[t] > 0})
        self.env = {k: F(v) for k, v in task["env"].items()}
        self.nin = (6 + 3 + 9 + len(self.ops) + 4 * len(self.vocab))


def advance(gr, stack, pending, tok, prev_comp, opcount):
    """Apply token `tok` to the prefix state.  Returns (ok, prev_comp)."""
    if gr.arity[tok] == 0:
        stack.append(_leaf_value(tok, gr.env, gr.mode))
    else:
        opcount[tok] = opcount.get(tok, 0) + 1
        pending.append([tok, gr.arity[tok], []])
    while pending and len(stack) >= pending[-1][1]:
        op, ar, collected = pending[-1]
        take = ar - len(collected)
        collected += stack[-take:]
        del stack[-take:]
        if len(collected) == ar:
            pending.pop()
            try:
                stack.append(L.apply_op(gr.mode, op, collected))
            except ValueError:
                return False, prev_comp
        else:
            break
    if any(_too_big(v) for v in stack):
        return False, prev_comp
    return True, prev_comp


def sample_program(policy, gr, rng, want_states=False):
    """Sample one complete witness (or None) and decoder states."""
    states, comps, prev_comp = [], [], None
    for comp in range(gr.ncomp):
        stack, pending, emit, need, opcount, toks = [], [], 0, 1, {}, []
        while need > 0 and emit < MAXTOK:
            x = state_features(gr.task, gr.tokidx, gr.arity, gr.vocab,
                               gr.ncomp, gr.mode, comp, need, emit, stack,
                               prev_comp, opcount, toks, gr.ops)
            mask = np.zeros(len(gr.vocab), dtype=bool)
            for tok in allowed(gr.vocab, gr.arity, need, emit):
                mask[gr.tokidx[tok]] = True
            z1, h1, z2, h2, logits = policy.forward(x)
            logits = np.where(mask, logits, -1e30)
            z = logits - logits.max()
            pr = np.exp(z)
            pr /= pr.sum()
            a = int(rng.choice(len(pr), p=pr))
            if want_states:
                states.append((x, mask, a))
            tok = gr.vocab[a]
            toks.append(tok)
            emit += 1
            need += gr.arity[tok] - 1
            ok, prev_comp = advance(gr, stack, pending, tok, prev_comp,
                                    opcount)
            if not ok:
                return None, states
        if need != 0 or pending or len(stack) != 1:
            return None, states
        comps.append(stack[0])
        prev_comp = stack[0]
    witness = tuple(comps) if gr.grammar == "matrix_spectrum" else \
        (comps[0], comps[1])
    return witness, states


def rollout(policy, gr, rng, want_states=False):
    """Sample a complete witness.  Returns (accepted, key, states)."""
    witness, states = sample_program(policy, gr, rng, want_states)
    if witness is None:
        return False, None, states
    accepted = L.check_witness(gr.task, witness)
    key = witness_key(gr, witness) if accepted else None
    return accepted, key, states


def witness_key(gr, witness):
    return L.witness_key(gr.grammar, witness)


def teacher_states(gr, tokens):
    """Teacher-forced states for the expert program; None on invalid path."""
    states, prev_comp = [], None
    if len(tokens) != gr.ncomp:
        return None
    for comp, ctoks in enumerate(tokens):
        stack, pending, emit, need, opcount, toks = [], [], 0, 1, {}, []
        for tok in ctoks:
            if tok not in gr.tokidx:
                return None
            if need <= 0 or emit >= MAXTOK:
                return None
            x = state_features(gr.task, gr.tokidx, gr.arity, gr.vocab,
                               gr.ncomp, gr.mode, comp, need, emit, stack,
                               prev_comp, opcount, toks, gr.ops)
            mask = np.zeros(len(gr.vocab), dtype=bool)
            for t in allowed(gr.vocab, gr.arity, need, emit):
                mask[gr.tokidx[t]] = True
            a = gr.tokidx[tok]
            if not mask[a]:
                return None
            states.append((x, mask, a))
            toks.append(tok)
            emit += 1
            need += gr.arity[tok] - 1
            ok, prev_comp = advance(gr, stack, pending, tok, prev_comp,
                                    opcount)
            if not ok:
                return None
        if need != 0 or pending or len(stack) != 1:
            return None
        prev_comp = stack[0]
    return states


def evaluate(policy, gs, rng, samples=16, uniform=False):
    solved, uniq = 0, []
    for g in gs:
        acc = set()
        for _ in range(samples):
            if uniform:
                ok, key = uniform_rollout(g, rng)
            else:
                ok, key, _st = rollout(policy, g, rng)
            if ok:
                acc.add(key)
        solved += bool(acc)
        uniq.append(len(acc))
    return (round(solved / len(gs), 4) if gs else None,
            round(float(np.mean(uniq)), 3) if gs else None)


def uniform_rollout(gr, rng):
    class U:
        def forward(self, x):
            return None, None, None, None, np.zeros(len(gr.vocab))
    ok, key, _st = rollout(U(), gr, rng)
    return ok, key


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grammar", default="poly_vector_value",
                    choices=("poly_vector_value", "matrix_spectrum"))
    ap.add_argument("--pretrain-iters", type=int, default=40)
    ap.add_argument("--expert-iters", type=int, default=40)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--batch-prompts", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--save-ckpt", default=None)
    ap.add_argument("--load-ckpt", default=None)
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    all_tasks = [t for t in L.build_all() if t["grammar"] == args.grammar]
    train = [t for t in all_tasks if t["split"] == "train"]
    val = [t for t in all_tasks if t["split"] == "val"]
    interp = [t for t in all_tasks if t["split"] == "test_interp"]
    wild = [t for t in all_tasks if t["split"] == "test_wild"]
    gr0 = Grammar(train[0])
    rng = np.random.default_rng(args.seed)
    PP.ACT_KIND = 0
    policy = PP.Policy(gr0.nin, 64, len(gr0.vocab), args.seed)
    if args.load_ckpt:
        data = np.load(args.load_ckpt)
        policy.params = {k: np.asarray(data["p_" + k]) for k in policy.params}
        args.pretrain_iters = 0
        args.expert_iters = 0

    def grs(tasks):
        return [Grammar(t) for t in tasks]

    train_g = grs(train)
    val_g = grs(val)
    if args.pretrain_iters > 0:
        print(f"behavior cloning {args.pretrain_iters} iters on expert seeds")
        for pit in range(1, args.pretrain_iters + 1):
            idx = rng.choice(len(train_g), size=min(args.batch_prompts,
                                                   len(train_g)),
                             replace=False)
            states = []
            for j in idx:
                st = teacher_states(train_g[j], train_g[j].task["expert"])
                if st:
                    states += st
            policy.grad_step(PP.ce_grad(policy, states), args.lr)
            if pit % 20 == 0 or pit == 1:
                sv, uv = evaluate(policy, val_g, rng, args.samples)
                print(f"  pretrain {pit:3d} val acc={sv:.3f} unique={uv:.2f}")
    for eit in range(1, args.expert_iters + 1):
        idx = rng.choice(len(train_g), size=min(args.batch_prompts,
                                               len(train_g)), replace=False)
        states, n_ok = [], 0
        for j in idx:
            for _ in range(args.group):
                ok, _key, st = rollout(policy, train_g[j], rng,
                                       want_states=True)
                if ok:
                    n_ok += 1
                    states += st
        if states:
            policy.grad_step(PP.ce_grad(policy, states), args.lr)
        sv, uv = evaluate(policy, val_g, rng, args.samples)
        print(f"expert {eit:3d} accepted={n_ok}/{len(idx) * args.group} "
              f"val acc={sv:.3f} unique={uv:.2f}")
    out = {"grammar": args.grammar, "seed": args.seed, "params": int(
        sum(v.size for v in policy.params.values())),
        "pretrain_iters": args.pretrain_iters,
        "expert_iters": args.expert_iters, "samples": args.samples,
        "splits": {}}
    if not args.skip_eval:
        for name, gs in (("train", train_g), ("val", val_g),
                         ("test_interp", grs(interp)),
                         ("test_wild", grs(wild))):
            pa, pu = evaluate(policy, gs, rng, args.samples)
            ua, uu = evaluate(policy, gs, rng, args.samples, uniform=True)
            out["splits"][name] = {"policy_acc": pa, "policy_unique": pu,
                                   "uniform_acc": ua, "uniform_unique": uu}
            print(f"{name:12s} policy acc={pa:.3f} unique={pu:.2f} | "
                  f"uniform acc={ua:.3f} unique={uu:.2f}")
    if args.save_ckpt:
        np.savez(args.save_ckpt,
                 **{"p_" + k: v for k, v in policy.params.items()})
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)),
                    exist_ok=True)
        with open(args.out_json, "w") as fh:
            json.dump(out, fh, indent=1)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
