#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Combine the downloaded Roboflow FRC 2026 fuel exports into one single-class YOLO dataset.

- every image is traced to its source image: Roboflow names copies `<source>_<ext>.rf.<hash>.<ext>`; augmented
  copies of one source share `<source>`
- sources are merged across projects when they share the source name or look the same (64-bit dHash of one copy,
  Hamming distance <= 4)
- frames of one video (`<video>_mp4-NNNN`) form one split unit, so near-identical frames never straddle splits
- split 80 / 15 / 5 by unit (per project, seeded); val/test get one copy per source (an unaugmented one when the
  project has it), train gets one per source and then extra augmented copies until the total reaches the target
- only the fuel class is kept (class 0); polygons become boxes; images whose fuel labels are all dropped stay as
  background images
usage: combine_roboflow.py <raw_dir> <out_dir> <target_total>
"""
import collections
import hashlib
import json
import random
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

raw, out, target = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
rng = random.Random(2026)


def fuel_ids(project_dir):
    text = (project_dir / "data.yaml").read_text()
    m = re.search(r"names:\s*\[(.*?)\]", text, re.S)
    if m:
        names = [n.strip().strip("'\"") for n in m.group(1).split(",")]
    else:
        names = re.findall(r"^\s*-\s*(.+)$", text.split("names:")[1], re.M)
        names = [n.strip().strip("'\"") for n in names]
    return {i for i, n in enumerate(names) if n.lower() in ("fuel", "fuels")}, names


def source_name(fname):
    stem = fname.split(".rf.")[0]
    return re.sub(r"_(jpg|jpeg|png)$", "", stem, flags=re.I)


def unit_name(src):
    m = re.match(r"(.*_(mp4|mov|avi))-\d+$", src, re.I)
    return m.group(1) if m else src


def dhash(path):
    im = Image.open(path).convert("L").resize((9, 8), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def read_labels(path, keep):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        v = line.split()
        if not v or int(float(v[0])) not in keep:
            continue
        nums = list(map(float, v[1:]))
        if len(nums) == 4:
            cx, cy, w, h = nums
        elif len(nums) >= 6:  # polygon -> box
            xs, ys = nums[0::2], nums[1::2]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
        else:
            continue
        if w > 0 and h > 0:
            rows.append((0, cx, cy, w, h))
    return rows


# 1. collect copies per (project, source)
copies = collections.defaultdict(list)  # (project, source) -> [(split, img_path, label_path)]
projects = sorted(p for p in raw.iterdir() if p.is_dir())
fuel = {}
for p in projects:
    fuel[p.name], names = fuel_ids(p)
    print(f"{p.name}: classes {names}, fuel ids {sorted(fuel[p.name])}")
    for split in ("train", "valid", "test"):
        d = p / split / "images"
        if not d.is_dir():
            continue
        for img in sorted(d.iterdir()):
            lab = p / split / "labels" / (img.stem + ".txt")
            copies[(p.name, source_name(img.name))].append((split, img, lab))

# 2. merge sources: same source name across projects, or near-identical image
parent = {k: k for k in copies}


def find(k):
    while parent[k] != k:
        parent[k] = parent[parent[k]]
        k = parent[k]
    return k


def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra


by_name = collections.defaultdict(list)
for k in copies:
    by_name[k[1]].append(k)
for ks in by_name.values():
    for k in ks[1:]:
        union(ks[0], k)


def representative(cs):
    plain = [c for c in cs if c[0] != "train"]
    return (plain or cs)[0]


hashes = {k: dhash(representative(cs)[1]) for k, cs in copies.items()}
buckets = collections.defaultdict(list)
for k, h in hashes.items():
    for part in range(5):
        buckets[(part, (h >> (part * 13)) & 0x1FFF)].append(k)
for ks in buckets.values():
    if len(ks) > 200:
        continue  # degenerate bucket (flat images)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            if bin(hashes[ks[i]] ^ hashes[ks[j]]).count("1") <= 4:
                union(ks[i], ks[j])

# 3. split units: a merged source group, joined with the other frames of its video
groups = collections.defaultdict(list)
for k in copies:
    groups[find(k)].append(k)
unit_of = {}
for root, ks in groups.items():
    unit_of[root] = min(unit_name(k[1]) for k in ks)
units = collections.defaultdict(list)  # unit -> group roots
for root, u in unit_of.items():
    units[u].append(root)
print(f"{sum(len(c) for c in copies.values())} image files, {len(copies)} (project, source) pairs, "
      f"{len(groups)} distinct sources after merging, {len(units)} split units")

split_of = {}
unit_list = sorted(units)
rng.shuffle(unit_list)
n_sources = len(groups)
filled = collections.Counter()
quota = {"test": 0.05 * n_sources, "val": 0.15 * n_sources}
for u in unit_list:
    size = len(units[u])
    s = next((s for s in ("test", "val") if filled[s] + size / 2 <= quota[s]), "train")
    filled[s] += size
    for root in units[u]:
        split_of[root] = s
print(f"distinct sources per split: {dict(filled)}")

# 4. write: one copy per distinct source, then extra augmented train copies up to the target
if out.exists():
    shutil.rmtree(out)
for s in ("train", "val", "test"):
    (out / "images" / s).mkdir(parents=True)
    (out / "labels" / s).mkdir(parents=True)

counts = collections.Counter()
boxes = collections.Counter()
per_project = collections.Counter()
written = set()


written_test_unique = []


def name_of(copy):
    return hashlib.sha1(str(copy[1]).encode()).hexdigest()[:16] + copy[1].suffix.lower()


def emit(split, key, copy):
    _, img, lab = copy
    name = name_of(copy)
    if name in written:
        return False
    written.add(name)
    rows = read_labels(lab, fuel[key[0]])
    shutil.copy2(img, out / "images" / split / name)
    (out / "labels" / split / (Path(name).stem + ".txt")).write_text(
        "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in rows))
    counts[split] += 1
    boxes[split] += len(rows)
    per_project[(key[0], split)] += 1
    return True


extra = collections.defaultdict(list)
for root, ks in groups.items():
    split = split_of[root]
    k0 = ks[0]
    rep = representative(copies[k0])
    emit(split, k0, rep)
    if split == "test":
        written_test_unique.append(name_of(rep))
    extra[split].extend((k, c) for k in ks for c in copies[k] if c is not rep)
share = {"train": 0.80, "val": 0.15, "test": 0.05}
for split in ("train", "val", "test"):
    rng.shuffle(extra[split])
    for k, c in extra[split]:
        if counts[split] >= share[split] * target:
            break
        emit(split, k, c)
(out / "test_unique.txt").write_text("".join(f"./images/test/{n}\n" for n in sorted(written_test_unique)))
(out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: fuel\n")
# test split restricted to one image per distinct source (augmented copies left out)
(out / "images" / "test_unique").mkdir()
(out / "labels" / "test_unique").mkdir()
for n in written_test_unique:
    (out / "images" / "test_unique" / n).symlink_to(out / "images" / "test" / n)
    (out / "labels" / "test_unique" / (Path(n).stem + ".txt")).symlink_to(out / "labels" / "test" / (Path(n).stem + ".txt"))
(out / "data_test.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/test\nnames:\n  0: fuel\n")
(out / "data_test_unique.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/test_unique\nnames:\n  0: fuel\n")
summary = {
    "images": dict(counts), "boxes": dict(boxes), "distinct_sources_per_split": dict(filled), "distinct_sources": len(groups), "split_units": len(units),
    "per_project": {f"{p}/{s}": n for (p, s), n in sorted(per_project.items())},
}
(out / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps({k: v for k, v in summary.items() if k != "per_project"}, indent=2))
