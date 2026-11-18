#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Download Roboflow Universe dataset versions in YOLO format into ~/datasets/frc2026-raw/<workspace>__<project>__v<N>.
The API key is read from ~/.config/roboflow_key (never printed).
  roboflow_download.py <workspace>/<project>/<version> ...
"""
import json, os, sys, time, urllib.request, zipfile
key = open(os.path.expanduser("~/.config/roboflow_key")).read().strip()
out = os.path.expanduser("~/datasets/frc2026-raw")
for spec in sys.argv[1:]:
    proj, ver = spec.rsplit("/", 1)
    name = proj.replace("/", "__") + f"__v{ver}"
    dest = os.path.join(out, name)
    if os.path.isdir(dest):
        print(f"{name}: already there"); continue
    link = None
    for attempt in range(60):
        try:
            d = json.load(urllib.request.urlopen(f"https://api.roboflow.com/{proj}/{ver}/yolov8?api_key={key}", timeout=60))
        except Exception as e:
            print(f"{name}: request failed ({type(e).__name__})"); time.sleep(10); continue
        link = (d.get("export") or {}).get("link")
        if link:
            break
        print(f"{name}: export being generated..."); time.sleep(15)
    if not link:
        print(f"{name}: no export link, skipped"); continue
    zpath = dest + ".zip"
    urllib.request.urlretrieve(link, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dest)
    os.remove(zpath)
    n = sum(len(f) for _, _, f in os.walk(dest))
    print(f"{name}: {n} files")
