#!/usr/bin/env python3
"""Validate the v13 P6 timeline and render the offline viewer."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
from collections import Counter

HERE=Path(__file__).resolve().parent
CTAS=148
def read_events(path):
    """Check one CSV at its boundary. Never mix clocks from different launches."""
    with path.open(newline="") as f:
        rows = [{key: (val if key == "event" else int(val))
                 for key, val in row.items()} for row in csv.DictReader(f)]
    launch = {(r["m"], r["n"], r["k"], r["cta"], r["sm"], r["run"]) for r in rows}
    if len(launch) != 1:
        raise ValueError(f"{path}: expected one launch, CTA and SM")
    m, n, k, cta, _, _ = launch.pop()
    tasks = len(range(cta, m//128 * (n//128), CTAS))
    tiles = tasks * (k//64)
    expected = [6 + 8*tasks] + [3 + 6*tasks]*3 + [3 + 2*tiles-1, 3 + 3*tiles + 2*tasks]
    counts = Counter(r["warp"] for r in rows)
    if counts != Counter(dict(enumerate(expected))):
        raise ValueError(f"{path}: incomplete warp streams {counts}, expected {expected}")
    last = [0]*6
    seq = [0]*6
    origin = min(r["start_cycle"] for r in rows)
    for r in rows:
        w, a, b = r["warp"], r["start_cycle"], r["end_cycle"]
        if r["seq"] != seq[w] or a < last[w] or b < a or r["cycles"] != b-a:
            raise ValueError(f"{path}: invalid clock interval W{w} #{r['seq']}")
        seq[w] += 1
        last[w] = b
        # Subtract using Python integers before passing to JS. The raw CSV keeps uint64.
        r["start_cycle"], r["end_cycle"] = a-origin, b-origin
    for r in rows:
        task=r['task']//148
        if r['smem_stage']>=0:
            index=task*64+r['k_tile']
            assert r['smem_stage']==index%6
            if r['phase']>=0:
                assert r['phase']==(index//6%2) ^ int(r['warp']==4)
        if r['tmem_stage']>=0:
            assert r['tmem_stage']==task%2
            if r['event'] in ['wait_tmem_empty','wait_tmem_full']:
                assert r['phase']==(task//2%2) ^ int(r['warp']==5)
    return str(origin), rows


def render(path):
    origin, rows = read_events(path)
    template = (HERE / "timeline.html.in").read_text()
    html = template.replace("__ORIGIN__", origin).replace(
        "__EVENTS__", json.dumps(rows, separators=(",", ":")).replace("<", "\\u003c"))
    dest = path.with_suffix(".html")
    dest.write_text(html)
    print(f"{dest}   {len(rows)} events")


render(HERE/'k4096_cta0_run1.csv')
