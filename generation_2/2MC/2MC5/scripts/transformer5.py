#!/usr/bin/env python3
"""2MC5 N3: small program transformer over the shared exact language.

Sequence policy (0.3-1.0M parameters) over the same prefix token language
as `policy5.py`:

  * output: the flat token stream of all witness components in one
    autoregressive sequence (ncomp prefix expressions, each capped at
    MAXTOK = 16 tokens);
  * input context: one grammar/flag token (`<G3_D0>`, `<G3_D1>` or `<G4>`)
    followed by the prefix tokens emitted so far.  The transformer gets no
    numeric prompt features: the interpreter binds leaf tokens
    (`p, q, np, u, v, tr, det`) to exact Fractions, so the network only
    proposes structure and library tokens;
  * decoding: the next-token mask keeps the prefix stream completable
    within the per-component token cap; the exact checker in `lang5.py` is
    the only acceptance test.

Training is the same shape and budget as the N2 state-MLP (`policy5.py`):
behaviour cloning on declared checker-verified expert programs (40 iters,
batch 8 prompts), then STaR-style expert iteration (40 iters, batch 8
prompts x group 8 rollouts), 16 samples/prompt for evaluation, seeds 1-3.
`--threads 1` (the default) makes seeded runs bit-reproducible; more CPU
threads make floating-point reduction order vary between runs.

`--two-seeds` enables two declared expert forms per task (N4 diversity
experiment): poly_vector_value uses (A0, A0/A1) and the swapped
(A1, A0); matrix_spectrum uses the companion matrix and its transpose.
Every form is verified by the exact checker before training.

Usage:
  python3 generation_2/2MC/2MC5/scripts/transformer5.py \\
      --grammar poly_vector_value [--seed 1] [--two-seeds] \\
      [--out-json PATH] [--save-ckpt PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from fractions import Fraction as F

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lang5 as L  # noqa: E402

MAXTOK = L.MAXTOK
NCOMP = {g: L.NCOMP_BY_GRAMMAR[g]
         for g in ("poly_vector_value", "matrix_spectrum")}
MODE = {g: L.MODE_BY_GRAMMAR[g]
        for g in ("poly_vector_value", "matrix_spectrum")}
SPECIALS = ["<PAD>", "<G3_D0>", "<G3_D1>", "<G4>"]
NCTX = len(SPECIALS)


def context_id(task):
    if task["grammar"] == "poly_vector_value":
        return 2 if int(task["spec"]["distinct"]) else 1
    return 3


def flatten_program(prog):
    return [str(t) for comp in prog for t in comp]


def _g4_third_form(task):
    """Scaled companion form [[0, k], [-D/k, T]], k = 2 (or 3 if D = -2)."""
    ktok = ["2"] if F(task["spec"]["det"]) != F(-2) \
        else ["add", "1", "2"]
    return [["0"], ktok, ["div", "sub", "0", "det"] + ktok, ["tr"]]


def expert_variants(task):
    """Declared checker-verified expert forms for a task (list of programs)."""
    g = task["grammar"]
    if g == "poly_vector_value":
        return [[list(c) for c in task["expert"]],
                [["add", "A1", "q", "np", "u"],
                 ["add", "A0", "q", "np", "v"]]]
    if g == "matrix_spectrum":
        forms = [[list(c) for c in task["expert"]],
                 [["0"], ["sub", "0", "det"], ["1"], ["tr"]]]
        # companion [[0, -D], [1, T]] and transpose [[0, 1], [-D, T]]
        # coincide exactly when -D = 1, i.e. D = -1.
        if F(task["spec"]["det"]) == F(-1):
            forms.append(_g4_third_form(task))
        return forms
    raise ValueError(g)


def verify_experts(task):
    """Return True iff every declared expert form of the task is accepted."""
    if task.get("expert") is None:
        return True
    for prog in expert_variants(task):
        if len(prog) != NCOMP[task["grammar"]]:
            return False
        ok, _w, _e = L.evaluate_program(task, prog)
        if not ok:
            return False
    return True


def witness_key(gr, witness):
    return L.witness_key(gr.grammar, witness)


class Grammar5:
    """Token/prefix metadata for one task (same grammar as policy5)."""

    def __init__(self, task):
        self.task = task
        meta = L.grammar_meta(task)
        self.grammar = meta["grammar"]
        self.mode = meta["mode"]
        self.ncomp = meta["ncomp"]
        self.vocab = meta["vocab"]
        self.arity = meta["arity"]
        self.tokidx = {t: i for i, t in enumerate(self.vocab)}
        self.env = {k: F(v) for k, v in task["env"].items()}


# ---------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, d, heads, ffn):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, ffn)
        self.fc2 = nn.Linear(ffn, d)

    def forward(self, x, mask):
        B, L, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, L, 3, self.heads, self.dh)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        att = (q @ k.transpose(-2, -1)) * (self.dh ** -0.5)
        att = att.masked_fill(~mask, float("-inf"))
        att = torch.softmax(att, dim=-1)
        out = (att @ v).transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.proj(out)
        x = x + self.fc2(Fn.gelu(self.fc1(self.ln2(x))))
        return x


class ProgTransformer(nn.Module):
    def __init__(self, vocab_size, d=128, layers=4, heads=4, ffn=256,
                 maxlen=72):
        super().__init__()
        self.V = vocab_size
        self.ntok = NCTX + vocab_size
        self.maxlen = maxlen
        self.tok_emb = nn.Embedding(self.ntok, d)
        self.pos_emb = nn.Embedding(maxlen, d)
        self.blocks = nn.ModuleList([Block(d, heads, ffn)
                                     for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size)
        self._masks = {}
        for p in self.parameters():
            if p.dim() >= 2:
                nn.init.normal_(p, std=0.02)

    def forward(self, ids):
        B, L = ids.shape
        if L > self.maxlen:
            raise ValueError("sequence too long")
        pos = torch.arange(L, device=ids.device)
        x = self.tok_emb(ids) + self.pos_emb(pos)[None]
        if L not in self._masks:
            m = torch.tril(torch.ones(L, L, dtype=torch.bool,
                                      device=ids.device))
            self._masks[L] = m[None, None]
        mask = self._masks[L]
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(self.ln_f(x))


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))


# ---------------------------------------------------------------- decoding
def _init_state():
    # [components_done, need, emitted_in_component, done, failed]
    return [0, 1, 0, False, False]


def _step(state, arity, ncomp):
    comps, need, emit, _done, _failed = state
    new_need = need + arity - 1
    emit += 1
    if new_need < 0 or new_need > MAXTOK - emit:
        return None
    if new_need == 0:
        comps += 1
        if comps == ncomp:
            return [comps, 0, emit, True, False]
        return [comps, 1, 0, False, False]
    return [comps, new_need, emit, False, False]


def allowed_indices(gr, state):
    comps, need, emit, done, failed = state
    if done or failed or need <= 0 or emit >= MAXTOK:
        return []
    slots_left = MAXTOK - emit
    return [i for i, tok in enumerate(gr.vocab)
            if 0 <= need + gr.arity[tok] - 1 <= slots_left - 1]


def _probs(logits, mask, uniform):
    if uniform:
        cnt = mask.sum(axis=1, keepdims=True)
        return mask.astype(np.float64) / np.maximum(cnt, 1)
    z = np.where(mask, logits, -1e30)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z) * mask
    s = e.sum(axis=1, keepdims=True)
    return e / np.maximum(s, 1e-300)


def generate(model, grs, rng, samples=1, uniform=False, want_tokens=False):
    """Sample `samples` complete witnesses per task in `grs`.

    Returns one result dict per (task, sample) with keys: task_idx,
    accepted, key, witness, tokens.  `witness` is the exact evaluated
    witness when the token stream parsed (even if the checker rejected
    it); it is None for an incomplete/invalid stream.
    """
    rows, task_idx = [], []
    for i, gr in enumerate(grs):
        for _ in range(samples):
            rows.append(gr)
            task_idx.append(i)
    B = len(rows)
    if B == 0:
        return []
    hist = [[context_id(gr.task)] for gr in rows]
    states = [_init_state() for _ in rows]
    toks = [[] for _ in rows]
    active = list(range(B))
    max_steps = max(NCOMP[gr.grammar] for gr in grs) * MAXTOK
    vocab = grs[0].vocab
    V = len(vocab)
    with torch.no_grad():
        for _ in range(max_steps):
            if not active:
                break
            ids = torch.tensor([hist[b] for b in active], dtype=torch.long)
            logits = model(ids)[:, -1, :].numpy()
            mask = np.zeros((len(active), V), dtype=bool)
            for i, b in enumerate(active):
                al = allowed_indices(rows[b], states[b])
                for a in al:
                    mask[i, a] = True
            alive = mask.any(axis=1)
            pr = _probs(logits, mask, uniform)
            for i, b in enumerate(active):
                if not alive[i]:
                    states[b][4] = True
                    continue
                a = int(rng.choice(V, p=pr[i]))
                tok = vocab[a]
                toks[b].append(tok)
                hist[b].append(NCTX + a)
                ns = _step(states[b], rows[b].arity[tok], rows[b].ncomp)
                if ns is None:
                    states[b][4] = True
                else:
                    states[b] = ns
            active = [b for b in active if not (states[b][3] or states[b][4])]

    out = []
    for b in range(B):
        gr = rows[b]
        st = states[b]
        ok, key, witness = False, None, None
        if st[3] and not st[4] and st[0] == gr.ncomp:
            parts = L.split_prefix(toks[b], gr.ncomp, gr.env, gr.mode)
            if parts is not None:
                ok, witness, _err = L.evaluate_program(gr.task, parts)
                if ok:
                    key = witness_key(gr, witness)
        rec = {"task_idx": task_idx[b], "accepted": bool(ok), "key": key,
               "witness": witness}
        if want_tokens:
            rec["tokens"] = list(toks[b])
        out.append(rec)
    return out


def evaluate(model, grs, rng, samples=16, uniform=False):
    res = generate(model, grs, rng, samples=samples, uniform=uniform)
    n = len(grs)
    solved = [False] * n
    keys = [set() for _ in range(n)]
    for r in res:
        if r["accepted"]:
            solved[r["task_idx"]] = True
            keys[r["task_idx"]].add(r["key"])
    if n == 0:
        return None, None, None
    return (round(sum(solved) / n, 4),
            round(float(np.mean([len(k) for k in keys])), 3),
            round(sum(1 for k in keys if len(k) >= 2) / n, 4))


# ---------------------------------------------------------------- training
def _pad_batch(xs, ys):
    maxL = max(len(x) for x in xs)
    X = torch.zeros((len(xs), maxL), dtype=torch.long)
    Y = torch.full((len(xs), maxL), -100, dtype=torch.long)
    for r, (x, y) in enumerate(zip(xs, ys)):
        X[r, :len(x)] = torch.tensor(x, dtype=torch.long)
        Y[r, :len(y)] = torch.tensor(y, dtype=torch.long)
    return X, Y


def _seq_xy(gr, flat):
    """Model input ids in the total vocabulary and program-index targets."""
    x = [context_id(gr.task)] + [NCTX + gr.tokidx[t] for t in flat[:-1]]
    y = [gr.tokidx[t] for t in flat]
    return x, y


def teacher_batch(grs, rng, n_prompts, two_seeds):
    idx = rng.choice(len(grs), size=min(n_prompts, len(grs)), replace=False)
    xs, ys = [], []
    for j in idx:
        variants = expert_variants(grs[j].task) if two_seeds \
            else [[list(c) for c in grs[j].task["expert"]]]
        prog = variants[int(rng.integers(len(variants)))]
        x, y = _seq_xy(grs[j], flatten_program(prog))
        xs.append(x)
        ys.append(y)
    return xs, ys


def ce_step(model, opt, xs, ys):
    if not xs:
        return None
    X, Y = _pad_batch(xs, ys)
    logits = model(X)
    loss = Fn.cross_entropy(logits.reshape(-1, model.V), Y.reshape(-1),
                            ignore_index=-100)
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return float(loss.item())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--grammar", default="poly_vector_value",
                    choices=("poly_vector_value", "matrix_spectrum"))
    ap.add_argument("--pretrain-iters", type=int, default=40)
    ap.add_argument("--expert-iters", type=int, default=40)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--batch-prompts", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ffn", type=int, default=256)
    # 1 thread by default: multi-threaded CPU float reduction order varies
    # between runs; 1 thread gives bit-reproducible seeded runs.
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--two-seeds", action="store_true")
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--save-ckpt", default=None)
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(max(1, args.threads))
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    t_start = time.time()

    all_tasks = [t for t in L.build_all() if t["grammar"] == args.grammar]
    bad = [t["id"] for t in all_tasks if not verify_experts(t)]
    if bad:
        raise SystemExit(f"declared expert forms rejected: {bad[:5]}")
    train = [t for t in all_tasks if t["split"] == "train"]
    val = [t for t in all_tasks if t["split"] == "val"]
    interp = [t for t in all_tasks if t["split"] == "test_interp"]
    wild = [t for t in all_tasks if t["split"] == "test_wild"]
    train_g = [Grammar5(t) for t in train]
    val_g = [Grammar5(t) for t in val]
    vocab = train_g[0].vocab
    maxlen = 1 + NCOMP[args.grammar] * MAXTOK + 2
    model = ProgTransformer(len(vocab), d=args.d_model, layers=args.layers,
                            heads=args.heads, ffn=args.ffn, maxlen=maxlen)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    n_params = count_params(model)
    print(f"{args.grammar} seed={args.seed} params={n_params} "
          f"two_seeds={args.two_seeds} d={args.d_model} L={args.layers} "
          f"ffn={args.ffn} maxlen={maxlen}")
    curve = []

    def log_val(tag, it):
        sv, uv, gv = evaluate(model, val_g, rng, args.samples)
        curve.append({"stage": tag, "iter": it, "val_acc": sv,
                      "val_unique": uv, "val_ge2": gv})
        print(f"  {tag} {it:3d} val acc={sv:.3f} unique={uv:.2f} ge2={gv:.2f}",
              flush=True)

    def eval_splits():
        out_s = {}
        for name, gs in (("train", train_g), ("val", val_g),
                         ("test_interp", [Grammar5(t) for t in interp]),
                         ("test_wild", [Grammar5(t) for t in wild])):
            pa, pu, pg = evaluate(model, gs, rng, args.samples)
            ua, uu, ug = evaluate(model, gs, rng, args.samples,
                                  uniform=True)
            out_s[name] = {"policy_acc": pa, "policy_unique": pu,
                           "policy_ge2": pg, "uniform_acc": ua,
                           "uniform_unique": uu, "uniform_ge2": ug}
            print(f"{name:12s} policy acc={pa:.3f} unique={pu:.2f} "
                  f"ge2={pg:.2f} | uniform acc={ua:.3f} unique={uu:.2f}",
                  flush=True)
        return out_s

    if args.pretrain_iters > 0:
        print(f"behavior cloning {args.pretrain_iters} iters on expert seeds")
        for pit in range(1, args.pretrain_iters + 1):
            xs, ys = teacher_batch(train_g, rng, args.batch_prompts,
                                   args.two_seeds)
            loss = ce_step(model, opt, xs, ys)
            if pit == 1 or pit % 20 == 0:
                log_val("pretrain", pit)
    for eit in range(1, args.expert_iters + 1):
        idx = rng.choice(len(train_g), size=min(args.batch_prompts,
                                               len(train_g)),
                         replace=False)
        rows = [train_g[j] for j in idx for _ in range(args.group)]
        res = generate(model, rows, rng, samples=1, want_tokens=True)
        xs, ys = [], []
        n_ok = 0
        for r in res:
            if not r["accepted"]:
                continue
            n_ok += 1
            x, y = _seq_xy(rows[r["task_idx"]], r["tokens"])
            xs.append(x)
            ys.append(y)
        if xs:
            ce_step(model, opt, xs, ys)
        if eit % args.eval_every == 0 or eit == 1 or eit == args.expert_iters:
            log_val("expert", eit)
        else:
            print(f"expert {eit:3d} accepted={n_ok}/{len(rows)}", flush=True)
    out = {"grammar": args.grammar, "seed": args.seed, "params": n_params,
           "model": {"d_model": args.d_model, "layers": args.layers,
                     "heads": args.heads, "ffn": args.ffn,
                     "maxlen": maxlen},
           "two_seeds": bool(args.two_seeds),
           "pretrain_iters": args.pretrain_iters,
           "expert_iters": args.expert_iters, "samples": args.samples,
           "lr": args.lr, "val_curve": curve, "splits": {}}
    if not args.skip_eval:
        out["splits"] = eval_splits()
    out["wall_s"] = round(time.time() - t_start, 1)
    if args.save_ckpt:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_ckpt)),
                    exist_ok=True)
        torch.save(model.state_dict(), args.save_ckpt)
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)),
                    exist_ok=True)
        with open(args.out_json, "w") as fh:
            json.dump(out, fh, indent=1)
            fh.write("\n")
    print(f"done wall={out['wall_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
