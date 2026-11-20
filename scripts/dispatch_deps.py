#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""How many barriers a dispatch stream needs, and how many any reordering could save.

Input: a log written with `CUBECL_WGPU_DISPATCH_LOG=<file>` (local cubecl-wgpu patch, `ranges.rs`): one line per
dispatch, `D <buffer>:<start>-<end>:<r|w> ...`, and `S` at each submission. Only the last `--last` dispatches are
analysed (skip start-up and autotuning).

Reported, as dispatches with a barrier inside their command buffer:
- today: the range tracker as it is (a barrier resets the record of the conflicting buffers only);
- clear-all: a barrier would reset every buffer's record (it drains the queue anyway);
- ideal reorder: the depth of the dependency graph inside each command buffer (any reordering needs at least that);
- read-after-write only: the same depth with only true data dependencies, i.e. if the memory pool never handed out
  memory still in use earlier in the command buffer (write-after-read/write hazards gone).

Usage: dispatch_deps.py <log> [--last N]
"""
import argparse


def parse(path, last):
    cbs = [[]]
    for line in open(path):
        if line.startswith("S"):
            cbs.append([])
        elif line.startswith("D"):
            acc = []
            for tok in line.split()[1:]:
                b, r, m = tok.split(":")
                s, e = r.split("-")
                acc.append((int(b), int(s), int(e), m == "w"))
            cbs[-1].append(acc)
    cbs = [c for c in cbs if c]
    out, n = [], 0
    for c in reversed(cbs):
        out.append(c)
        n += len(c)
        if n >= last:
            break
    return list(reversed(out))


def conflict(x, y, raw_only=False):
    """`y` (later) depends on `x`."""
    for b1, s1, e1, w1 in x:
        for b2, s2, e2, w2 in y:
            if b1 == b2 and s1 < e2 and s2 < e1 and (w1 and not w2 if raw_only else (w1 or w2)):
                return True
    return False


def in_order(cb, clear_all):
    rec, n = {}, 0
    for acc in cb:
        hit = set()
        for b, s, e, w in acc:
            if any(s < e2 and s2 < e and (w or w2) for s2, e2, w2 in rec.get(b, ())):
                hit.add(b)
        if hit:
            n += 1
            if clear_all:
                rec = {}
            else:
                for b in hit:
                    rec[b] = []
        for b, s, e, w in acc:
            rec.setdefault(b, []).append((s, e, w))
    return n


def depth(cb, raw_only):
    lv = []
    for j, acc in enumerate(cb):
        lv.append(max([lv[i] + 1 for i in range(j) if conflict(cb[i], acc, raw_only)], default=0))
    return max(lv, default=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--last", type=int, default=6500)
    a = ap.parse_args()
    cbs = parse(a.log, a.last)
    d = sum(len(c) for c in cbs)
    rows = [
        ("today", sum(in_order(c, False) for c in cbs)),
        ("clear-all on barrier", sum(in_order(c, True) for c in cbs)),
        ("ideal reorder", sum(depth(c, False) for c in cbs)),
        ("ideal reorder, read-after-write only", sum(depth(c, True) for c in cbs)),
    ]
    print(f"{d} dispatches in {len(cbs)} command buffers")
    for name, n in rows:
        print(f"  {name:<40} {n:>6} with a barrier ({n / d:.0%})")


if __name__ == "__main__":
    main()
