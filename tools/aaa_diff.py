#!/usr/bin/env python3
"""Lists where OLM Anti Anti Alias renders differ.

  python3 tools/aaa_diff.py src.exr ae.exr effectcraft.exr

Prints how many pixels differ, the biggest differences with the source / AE / EffectCraft
colours, and how many palette-like colours the differing pixels have. Paste the output back.
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exr import read_exr


def load(path):
    w, h, d = read_exr(path)[:3]
    return w, h, d


def px(d, i):
    return tuple(round(d[k][i], 4) for k in "RGBA")


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    w, h, s = load(sys.argv[1])
    _, _, a = load(sys.argv[2])
    _, _, e = load(sys.argv[3])
    rows = []
    for i in range(w * h):
        df = max(abs(a[k][i] - e[k][i]) for k in "RGB")
        if df > 1e-3:
            rows.append((df, i))
    print(f"{w}x{h}: {len(rows)} pixels differ (AE vs EffectCraft)")
    same_as_src_ae = sum(1 for _, i in rows if px(a, i) == px(s, i))
    same_as_src_ec = sum(1 for _, i in rows if px(e, i) == px(s, i))
    print(f"  of them AE left the source colour: {same_as_src_ae}, EffectCraft left it: {same_as_src_ec}")
    rows.sort(reverse=True)
    print("worst 25 (x y | source | AE | EffectCraft):")
    for df, i in rows[:25]:
        print(f"  {i % w} {i // w} | {px(s, i)} | {px(a, i)} | {px(e, i)}")
    print("most common AE colours among differing pixels:")
    for c, n in Counter(px(a, i) for _, i in rows).most_common(8):
        print(f"  {n}  {c}")
    print("most common EffectCraft colours among differing pixels:")
    for c, n in Counter(px(e, i) for _, i in rows).most_common(8):
        print(f"  {n}  {c}")
    xs = [i % w for _, i in rows]
    ys = [i // w for _, i in rows]
    if rows:
        print(f"bounding box of differences: x {min(xs)}..{max(xs)}, y {min(ys)}..{max(ys)}")


main()
