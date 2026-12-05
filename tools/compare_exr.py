"""Compare two EXR renders (for example 07_ae.exr and 07_EffectCraft.exr).

  python3 tools/compare_exr.py A.exr B.exr

Colours are compared as stored (premultiplied, linear, what you see over black), clipped to
0..1 like After Effects does. Three numbers matter:
  * opaque pixels (alpha = 1): must be the SAME up to half-float rounding (about 3e-4);
  * all pixels: partly transparent pixels may differ, because After Effects blurs the colour
    un-premultiplied and EffectCraft hands the helper premultiplied colour;
  * alpha: must be identical.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exr import read_exr


def load(path):
    w, h, d = read_exr(path)[:3]
    return w, h, [(min(max(d["R"][i], 0), 1), min(max(d["G"][i], 0), 1), min(max(d["B"][i], 0), 1), d["A"][i]) for i in range(w * h)]


def main():
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    if len(args) != 2:
        print(__doc__)
        return 1
    w, h, A = load(args[0])
    w2, h2, B = load(args[1])
    if (w, h) != (w2, h2):
        print("different sizes: %dx%d vs %dx%d" % (w, h, w2, h2))
        return 1
    alpha_diff = sum(1 for i in range(w * h) if abs(A[i][3] - B[i][3]) > 1e-3)
    stat = {"opaque": [0.0, 0, 0, 0], "partial": [0.0, 0, 0, 0]}  # worst, index, bad count, total
    for i in range(w * h):
        a = A[i][3]
        if a <= 0:
            continue
        key = "opaque" if a >= 0.999 else "partial"
        d = max(abs(A[i][c] - B[i][c]) for c in range(3))
        s = stat[key]
        s[3] += 1
        if d > s[0]:
            s[0], s[1] = d, i
        if d > 1e-3:
            s[2] += 1
    print("size %dx%d, pixels with different alpha: %d" % (w, h, alpha_diff))
    for key, (worst, i, bad, total) in stat.items():
        print("%-8s pixels: %6d, worst difference %.2e (x=%d y=%d), above 1e-3: %d" % (key, total, worst, i % w, i // w, bad))
    ok = alpha_diff == 0 and stat["opaque"][0] < 1e-3
    print("VERDICT:", "opaque pixels are the SAME (partial transparency may differ, see above)" if ok else "DIFFERENT, look at the numbers")
    return 0


sys.exit(main())
