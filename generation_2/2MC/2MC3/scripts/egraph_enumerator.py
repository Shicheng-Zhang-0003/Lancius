#!/usr/bin/env python3
"""2MC3 M9: e-graph-backed enumerator vs raw term enumeration.

Terms are polynomial expressions over leaves {t, 0, 1} with add/mul.  The
e-graph maintains equivalence classes under the rewrite rules

  add(x,y) <-> add(y,x)                mul(x,y) <-> mul(y,x)
  add(add(x,y),z) <-> add(x,add(y,z))
  mul(mul(x,y),z) <-> mul(x,mul(y,z))
  mul(x,add(y,z)) -> add(mul(x,y),mul(x,z))

and congruence closure.  Terms are enumerated by node size, added to the
graph and saturated; the number of distinct equivalence classes is compared
with the number of raw terms.  This is the "e-graph as memory" prototype: the
memory stores mathematical equivalence classes instead of a token sequence.

Usage:
  python3 generation_2/2MC/2MC3/scripts/egraph_enumerator.py [--max-size 7]
"""

from __future__ import annotations

import argparse


def leaf(v):
    return ("leaf", (), v)


def node(op, *kids):
    return (op, tuple(kids), None)


class EGraph:
    def __init__(self):
        self.parent = []
        self.memo = {}          # canonical enode -> class id
        self.classes = []       # cid -> set of enodes
        self.worklist = []

    def _new_class(self):
        cid = len(self.parent)
        self.parent.append(cid)
        self.classes.append(set())
        return cid

    def find(self, a):
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def add_enode(self, enode):
        op, kids, val = enode
        enode = (op, tuple(self.find(c) for c in kids), val)
        if enode in self.memo:
            return self.find(self.memo[enode])
        cid = self._new_class()
        self.classes[cid].add(enode)
        self.memo[enode] = cid
        self.worklist.append(cid)
        return cid

    def add_term(self, term):
        if term[0] == "leaf":
            return self.add_enode(leaf(term[1]))
        return self.add_enode(node(term[0],
                                   *(self.add_term(a) for a in term[1])))

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        if a > b:
            a, b = b, a
        self.parent[b] = a
        self.classes[a] |= self.classes[b]
        self.classes[b] = set()
        self.worklist.append(a)
        return True

    def rebuild(self):
        while self.worklist:
            cid = self.find(self.worklist.pop())
            for enode in list(self.classes[cid]):
                op, kids, val = enode
                canon = (op, tuple(self.find(c) for c in kids), val)
                if canon != enode:
                    self.classes[cid].discard(enode)
                    self.classes[cid].add(canon)
                other = self.memo.get(canon)
                if other is not None and self.find(other) != cid:
                    self.union(cid, other)
                    cid = self.find(cid)
                else:
                    self.memo[canon] = cid

    def enodes(self):
        for cid, es in enumerate(self.classes):
            if self.find(cid) != cid:
                continue
            for e in es:
                yield cid, e

    def n_classes(self):
        return sum(1 for c in range(len(self.parent)) if self.find(c) == c)

    def rewrite(self, rule):
        changed = False
        for cid, e in list(self.enodes()):
            out = rule(self, e)
            if out is not None:
                target = self.add_enode(out)
                changed |= self.union(cid, target)
        if changed:
            self.rebuild()
        return changed

    def saturate(self, rules, limit=50):
        for _ in range(limit):
            if not any(self.rewrite(r) for r in rules):
                break


def _is_leaf(e, v):
    return e[0] == "leaf" and e[2] == v


def r_add_comm(g, e):
    if e[0] == "add":
        x, y = e[1]
        return node("add", y, x)
    return None


def r_mul_comm(g, e):
    if e[0] == "mul":
        x, y = e[1]
        return node("mul", y, x)
    return None


def _contains_op(g, cid, op):
    for e in g.classes[g.find(cid)]:
        if e[0] == op:
            return e
    return None


def r_add_assoc(g, e):
    if e[0] == "add":
        x, y = e[1]
        inner = _contains_op(g, x, "add")
        if inner is not None:
            a, b = inner[1]
            inner2 = g.add_enode(node("add", b, y))
            return node("add", a, inner2)
    return None


def r_mul_assoc(g, e):
    if e[0] == "mul":
        x, y = e[1]
        inner = _contains_op(g, x, "mul")
        if inner is not None:
            a, b = inner[1]
            inner2 = g.add_enode(node("mul", b, y))
            return node("mul", a, inner2)
    return None


def r_distribute(g, e):
    if e[0] == "mul":
        x, y = e[1]
        inner = _contains_op(g, y, "add")
        if inner is not None:
            a, b = inner[1]
            t1 = g.add_enode(node("mul", x, a))
            t2 = g.add_enode(node("mul", x, b))
            return node("add", t1, t2)
    return None


RULES = [r_add_comm, r_mul_comm, r_add_assoc, r_mul_assoc, r_distribute]


def raw_terms(max_size):
    by = {1: [("leaf", (0,)), ("leaf", (1,)), ("leaf", ("t",))]}
    for s in range(2, max_size + 1):
        cur = []
        for i in range(1, s - 1):
            j = s - 1 - i
            for a in by[i]:
                for b in by[j]:
                    cur.append(("add", (a, b)))
                    cur.append(("mul", (a, b)))
        by[s] = cur
    return by


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-size", type=int, default=7)
    args = ap.parse_args()
    by = raw_terms(args.max_size)
    g = EGraph()
    total = 0
    print(f"{'K':>2} {'raw<=K':>8} {'classes':>8} {'ratio':>7}")
    for k in range(1, args.max_size + 1):
        for term in by[k]:
            g.add_term(term)
            total += 1
        g.saturate(RULES)
        n = g.n_classes()
        print(f"{k:>2} {total:>8} {n:>8} {total / max(1, n):>7.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
