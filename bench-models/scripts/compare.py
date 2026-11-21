#!/usr/bin/env python3
"""Interleaved stock-vs-patched comparison of a benchmark binary. usage:
  compare.py <name> <bin> <rounds> -- "<args 1>" "<args 2>" ...
Runs, per argument set, one untimed warm-up round (tuning databases), then `rounds` rounds alternating which build
goes first; every run prints one JSON line (BENCH_BUILD=stock|patched). Appends all lines to results/<name>.jsonl and
prints a markdown table of the medians (min..max over the rounds) of the chosen metric fields."""
import json, os, statistics, subprocess, sys

name, binary, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3])
argsets = sys.argv[sys.argv.index("--") + 1:]
here = os.path.dirname(os.path.abspath(__file__))
targets = os.environ.get("BENCH_TARGETS", "/tmp/bench-target")
os.makedirs(f"{here}/../results", exist_ok=True)
log = open(f"{here}/../results/{name}.jsonl", "a")

def run(build, args):
    env = dict(os.environ, BENCH_BUILD=build)
    p = subprocess.run([f"{targets}-{build}/release/{binary}"] + args.split(), env=env, capture_output=True, text=True, timeout=3600)
    for line in p.stdout.splitlines():
        if line.startswith("{"):
            d = json.loads(line); d["args"] = args
            log.write(json.dumps(d) + "\n"); log.flush()
            return d
    sys.stderr.write(f"[{build} {args}] failed: {p.stderr[-400:]}\n")
    return None

METRICS = os.environ.get("BENCH_METRICS", "latency_ms_median,throughput_ms_per_iter").split(",")
rows = []
for args in argsets:
    for b in ("stock", "patched"):
        run(b, args)  # warm-up (tuning), not reported
    res = {"stock": [], "patched": []}
    for r in range(rounds):
        order = ("stock", "patched") if r % 2 == 0 else ("patched", "stock")
        for b in order:
            d = run(b, args)
            if d: res[b].append(d)
    if not res["stock"] or not res["patched"]:
        rows.append(f"| {args} | failed | | | |"); continue
    cells = []
    for m in METRICS:
        cs = {b: [d[m] for d in res[b] if m in d] for b in res}
        ms = {b: statistics.median(cs[b]) for b in cs}
        sp = ms["stock"] / ms["patched"]
        rng = {b: f"{min(cs[b]):.3g}..{max(cs[b]):.3g}" for b in cs}
        cells.append(f"{ms['stock']:.3f} ({rng['stock']}) | {ms['patched']:.3f} ({rng['patched']}) | **{sp:.2f}x**")
    acc = res["patched"][-1]
    clk = {b: min(d.get("sclk_mhz", 0) for d in res[b]) for b in res}
    extra = f"rel_l2 {res['stock'][-1].get('rel_l2','')} / {acc.get('rel_l2','')}; clk min {clk['stock']:.0f}/{clk['patched']:.0f}; vram {res['stock'][-1].get('vram_mib','')}/{acc.get('vram_mib','')}"
    rows.append(f"| {args} | " + " | ".join(cells) + f" | {extra} |")
hdr = "| args | " + " | ".join(f"{m}: stock | patched | speedup" for m in METRICS) + " | notes (stock/patched) |"
print(hdr); print("|" + "---|" * (len(METRICS) * 3 + 2))
print("\n".join(rows))
