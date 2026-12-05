#!/usr/bin/env python3
"""Where does a difference to After Effects come from: the algorithm or the GPU?

  python3 tools/aaa_cpu_vs_gpu.py HELPER_BINARY src.exr ae.exr [auto=1] [color=R,G,B ...]

Runs the helper's `--apply-aaa` on src.exr twice (GPU and CPU reference), then compares
GPU vs CPU, CPU vs After Effects and GPU vs After Effects (pixels differing by more than 1e-3).
HELPER_BINARY is target/release/effectcraft-helper-olm.
"""
import array
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exr import read_exr


def to_f32(path):
    w, h, d = read_exr(path)[:3]
    a = array.array("f")
    for i in range(w * h):
        a.extend([d["R"][i], d["G"][i], d["B"][i], d["A"][i]])
    return w, h, a


def run(binary, src, w, h, extra, cpu, out):
    cmd = [binary, "--apply-aaa", src, out, str(w), str(h)] + extra + (["cpu"] if cpu else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    sys.stderr.write(r.stderr)
    if r.returncode:
        sys.exit("helper failed: " + r.stderr)
    a = array.array("f")
    with open(out, "rb") as f:
        a.frombytes(f.read())
    return a


def diff(name, x, y, w):
    bad = 0
    worst = 0.0
    first = None
    for i in range(len(x) // 4):
        d = max(abs(x[i * 4 + c] - y[i * 4 + c]) for c in range(3))
        if d > 1e-3:
            bad += 1
            if first is None:
                first = i
        worst = max(worst, d)
    where = f", first at x={first % w} y={first // w}" if first is not None else ""
    print(f"{name:14} {bad:8} pixels differ, worst {worst:.3f}{where}")


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    binary, src_exr, ae_exr = sys.argv[1:4]
    extra = sys.argv[4:]
    w, h, src = to_f32(src_exr)
    _, _, ae = to_f32(ae_exr)
    tmp = tempfile.mkdtemp()
    raw = os.path.join(tmp, "src.f32")
    with open(raw, "wb") as f:
        f.write(src.tobytes())
    gpu = run(binary, raw, w, h, extra, False, os.path.join(tmp, "gpu.f32"))
    cpu = run(binary, raw, w, h, extra, True, os.path.join(tmp, "cpu.f32"))
    diff("GPU vs CPU", gpu, cpu, w)
    diff("CPU vs AE", cpu, ae, w)
    diff("GPU vs AE", gpu, ae, w)


main()
