#!/usr/bin/env python3
"""Compare this OLM Blur port with pictures rendered by the original OLMBlur.aex.

Pure Python 3 (standard library only). Run from the olmblur-helper folder.

  python3 tools/olm_test.py chart     make test/chart.png and test/CASES.txt
  python3 tools/olm_test.py run       blur chart.png for every case with the helper, and, where
                                      test/ae/<case>.png exists, compare with it

Workflow
  1. `chart`, then read test/CASES.txt: it lists the cases and the exact parameters.
  2. In After Effects: a 512x512 comp, project depth 32 bpc, Full resolution, colour management
     and linearization off. Import test/chart.png (alpha: Straight). For each case, apply OLM Blur
     with those parameters and render ONE frame to test/ae/<case>.png as PNG, RGBA, 16-bit.
     c00 is the same layer with no effect: it checks that your export path does not alter pixels.
  3. `run`. It prints one line per case; PASS means within 16-bit rounding of the original.
"""
import array
import os
import struct
import subprocess
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TEST = os.path.join(ROOT, "test")
W = H = 512

# name, description, helper settings
CASES = [
    ("c00", "no effect (checks the export path)", None),
    ("c01", "amount 5, repeat 2, Vertical", dict(amount=5, repeat=2, bias=1, legacy=0)),
    ("c02", "amount 20, repeat 3, Vertical", dict(amount=20, repeat=3, bias=1, legacy=0)),
    ("c03", "amount 20, repeat 3, Horizontal", dict(amount=20, repeat=3, bias=2, legacy=0)),
    ("c04", "amount 1, repeat 1", dict(amount=1, repeat=1, bias=1, legacy=0)),
    ("c05", "amount 50, repeat 5", dict(amount=50, repeat=5, bias=1, legacy=0)),
    ("c06", "amount 7.5, repeat 10", dict(amount=7.5, repeat=10, bias=1, legacy=0)),
    ("c07", "Legacy on, amount 5, repeat 1", dict(amount=5, repeat=1, bias=1, legacy=1)),
    ("c08", "Legacy on, amount 12, repeat 3", dict(amount=12, repeat=3, bias=1, legacy=1)),
    ("c09", "Legacy on, amount 30, repeat 2, Horizontal", dict(amount=30, repeat=2, bias=2, legacy=1)),
]


def a(v):
    return array.array("f", v)


# ---------------------------------------------------------------- PNG (RGBA, 8/16 bit)
def write_png16(path, w, h, straight):
    """`straight`: floats RGBA 0..1, straight alpha."""
    raw = bytearray()
    for y in range(h):
        row = straight[y * w * 4:(y + 1) * w * 4]
        ints = [min(65535, max(0, int(v * 65535.0 + 0.5))) for v in row]
        raw += b"\x00" + struct.pack(">%dH" % (w * 4), *ints)

    def chunk(t, body):
        c = struct.pack(">I", len(body)) + t + body
        return c + struct.pack(">I", zlib.crc32(t + body) & 0xFFFFFFFF)

    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 6, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def read_png(path):
    """Returns (w, h, straight RGBA floats 0..1). Non-interlaced RGB/RGBA, 8 or 16 bit."""
    data = open(path, "rb").read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("%s is not a PNG" % path)
    pos, idat, hdr = 8, b"", None
    while pos < len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        t, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        pos += 12 + n
        if t == b"IHDR":
            hdr = struct.unpack(">IIBBBBB", body)
        elif t == b"IDAT":
            idat += body
        elif t == b"IEND":
            break
    w, h, depth, ctype, _, _, interlace = hdr
    if interlace or ctype not in (2, 6) or depth not in (8, 16):
        raise ValueError("%s: only non-interlaced 8/16-bit RGB or RGBA PNG is supported (got type %d, depth %d)" % (path, ctype, depth))
    ch, bps = (4 if ctype == 6 else 3), depth // 8
    bpp, stride = ch * bps, w * ch * bps
    raw = zlib.decompress(idat)
    out = bytearray(h * stride)
    prev = bytearray(stride)
    for y in range(h):
        base = y * (stride + 1)
        ft = raw[base]
        line = bytearray(raw[base + 1:base + 1 + stride])
        if ft == 1:
            for i in range(bpp, stride):
                line[i] = (line[i] + line[i - bpp]) & 255
        elif ft == 2:
            for i in range(stride):
                line[i] = (line[i] + prev[i]) & 255
        elif ft == 3:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 255
        elif ft == 4:
            for i in range(stride):
                left = line[i - bpp] if i >= bpp else 0
                up = prev[i]
                ul = prev[i - bpp] if i >= bpp else 0
                p = left + up - ul
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - ul)
                pred = left if (pa <= pb and pa <= pc) else (up if pb <= pc else ul)
                line[i] = (line[i] + pred) & 255
        elif ft != 0:
            raise ValueError("bad PNG filter %d" % ft)
        out[y * stride:(y + 1) * stride] = line
        prev = line
    if depth == 16:
        vals = struct.unpack(">%dH" % (w * h * ch), bytes(out))
        scale = 1.0 / 65535.0
    else:
        vals = out
        scale = 1.0 / 255.0
    res = array.array("f", [0.0]) * (w * h * 4)
    if ch == 4:
        for i, v in enumerate(vals):
            res[i] = v * scale
    else:
        for i in range(w * h):
            res[i * 4] = vals[i * 3] * scale
            res[i * 4 + 1] = vals[i * 3 + 1] * scale
            res[i * 4 + 2] = vals[i * 3 + 2] * scale
            res[i * 4 + 3] = 1.0
    return w, h, res


def premultiply(straight):
    out = array.array("f", straight)
    for i in range(0, len(out), 4):
        al = out[i + 3]
        out[i] *= al
        out[i + 1] *= al
        out[i + 2] *= al
    return out


def unpremultiply(p):
    out = array.array("f", p)
    for i in range(0, len(out), 4):
        al = out[i + 3]
        if al > 0:
            out[i] /= al
            out[i + 1] /= al
            out[i + 2] /= al
        else:
            out[i] = out[i + 1] = out[i + 2] = 0.0
    return out


# ---------------------------------------------------------------- the chart
def make_chart():
    px = array.array("f", [0.0]) * (W * H * 4)
    state = [12345]

    def rnd():
        state[0] = (state[0] * 1103515245 + 12345) & 0x7FFFFFFF
        return state[0] / 0x7FFFFFFF

    def put(x, y, r, g, b, al):
        i = (y * W + x) * 4
        px[i], px[i + 1], px[i + 2], px[i + 3] = r, g, b, al

    for y in range(H):
        for x in range(W):
            if y < 256 and x < 256:  # colour ramps
                put(x, y, x / 255.0, y / 255.0, 0.5, 1.0)
            elif y < 256:  # hard-edged checker, 16 px
                v = 1.0 if ((x // 16 + y // 16) % 2) else 0.0
                put(x, y, v, v * 0.3 + 0.1, 1.0 - v, 1.0)
            elif x < 256:  # soft-alpha discs on transparent
                best = 0.0
                for cx, cy, rad, col in ((100, 340, 70.0, (1.0, 0.2, 0.1)), (190, 420, 55.0, (0.1, 0.8, 0.3)), (70, 450, 40.0, (0.2, 0.3, 1.0))):
                    d = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
                    al = max(0.0, 1.0 - d / rad)
                    if al > best:
                        best = al
                        c = col
                if best > 0.0:
                    put(x, y, c[0], c[1], c[2], best)
            else:  # stripes with transparent gaps, then random holes
                if y < 384:
                    if (x // 8) % 3 != 2:
                        put(x, y, 0.9, (x % 64) / 63.0, 0.1 + (y % 32) / 40.0, 1.0)
                else:
                    if rnd() > 0.2:
                        al = 1.0 if rnd() > 0.3 else 0.25 + 0.5 * rnd()
                        put(x, y, rnd(), rnd(), rnd(), al)
    for y in range(0, H, 2):  # bright first column / first row (edge behaviour)
        put(0, y, 1.0, 1.0, 1.0, 1.0)
    for x in range(0, W, 3):
        put(x, 0, 1.0, 0.0, 1.0, 1.0)
    return px


def cmd_chart():
    os.makedirs(os.path.join(TEST, "ae"), exist_ok=True)
    chart = make_chart()
    # Quantise to 16 bit exactly like the PNG, so the helper sees what After Effects sees.
    path = os.path.join(TEST, "chart.png")
    write_png16(path, W, H, chart)
    with open(os.path.join(TEST, "CASES.txt"), "w") as f:
        f.write("Render each case from test/chart.png in After Effects (32 bpc, Full resolution) to test/ae/<case>.png (PNG, RGBA, 16-bit).\n")
        f.write("Blur Smoothness is hidden in the original; leave it alone.\n\n")
        for name, desc, s in CASES:
            if s is None:
                f.write("%s  %s\n" % (name, desc))
            else:
                bias = "Vertical" if s["bias"] == 1 else "Horizontal"
                f.write("%s  %s | Blur Amount=%g  Number of Repeat=%d  Bias Direction=%s  Legacy=%s\n" % (name, desc, s["amount"], s["repeat"], bias, "on" if s["legacy"] else "off"))
    print("wrote %s and %s" % (path, os.path.join(TEST, "CASES.txt")))
    print(open(os.path.join(TEST, "CASES.txt")).read())


# ---------------------------------------------------------------- run + compare
def helper_path():
    exe = "effectcraft-helper-olmblur" + (".exe" if os.name == "nt" else "")
    for sub in ("release", "debug"):
        p = os.path.join(ROOT, "target", sub, exe)
        if os.path.exists(p):
            return p
    sys.exit("build the helper first: cargo build --release")


def compare(mine, theirs):
    """`mine`: premultiplied RGBA floats from the helper. `theirs`: straight RGBA from a PNG.

    A PNG stores straight colour clipped to 0..1, and this blur averages premultiplied colour while
    keeping alpha, so a result can legitimately exceed its alpha. We therefore compare in straight
    space, clipped to 0..1, where alpha > 0 (the colour of alpha 0 is not defined).
    Returns (max, mean, n>1/255, worst pixel index, alpha max difference, pixels clipped)."""
    mx, tot, n, worst, amax, counted, clipped = 0.0, 0.0, 0, 0, 0.0, 0, 0
    for i in range(0, len(mine), 4):
        al = mine[i + 3]
        amax = max(amax, abs(al - theirs[i + 3]))
        if al <= 0.0:
            continue
        d = 0.0
        for c in range(3):
            v = mine[i + c] / al
            if v > 1.0:
                v = 1.0
                clipped += 1
            elif v < 0.0:
                v = 0.0
            d = max(d, abs(v - theirs[i + c]))
        counted += 1
        tot += d
        if d > 1 / 255:
            n += 1
        if d > mx:
            mx, worst = d, i // 4
    return mx, tot / max(counted, 1), n, worst, amax, clipped


def cmd_run(use_cpu):
    chart_png = os.path.join(TEST, "chart.png")
    if not os.path.exists(chart_png):
        sys.exit("run `chart` first")
    w, h, straight = read_png(chart_png)
    src = premultiply(straight)
    in_f32 = os.path.join(TEST, "chart.f32")
    with open(in_f32, "wb") as f:
        src.tofile(f)
    helper = helper_path()
    os.makedirs(os.path.join(TEST, "out"), exist_ok=True)
    print("%-4s %-44s %s" % ("case", "settings", "result"))
    verdicts = []
    for name, desc, s in CASES:
        out_f32 = os.path.join(TEST, "out", name + ".f32")
        if s is None:
            mine = src
        else:
            cmd = [helper, "--apply", in_f32, out_f32, str(w), str(h)] + ["%s=%s" % (k, v) for k, v in s.items()]
            if use_cpu:
                cmd.append("cpu")
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print("%-4s %-44s helper failed: %s" % (name, desc[:44], r.stderr.strip()))
                verdicts.append("ERROR")
                continue
            mine = array.array("f")
            with open(out_f32, "rb") as f:
                mine.frombytes(f.read())
        write_png16(os.path.join(TEST, "out", name + ".png"), w, h, unpremultiply(mine))
        ae_path = os.path.join(TEST, "ae", name + ".png")
        if not os.path.exists(ae_path):
            print("%-4s %-44s (no %s yet)" % (name, desc[:44], os.path.relpath(ae_path, ROOT)))
            continue
        aw, ah, ae_straight = read_png(ae_path)
        if (aw, ah) != (w, h):
            print("%-4s %-44s FAIL: the After Effects picture is %dx%d, expected %dx%d" % (name, desc[:44], aw, ah, w, h))
            verdicts.append("FAIL")
            continue
        mx, mean, n, worst, amax, clipped = compare(mine, ae_straight)
        verdict = "PASS" if mx <= 3e-4 and amax <= 3e-4 else ("CLOSE" if mx <= 1 / 255 else "FAIL")
        verdicts.append(verdict)
        print("%-4s %-44s %-5s max %.2e  mean %.2e  >1/255: %d px  alpha max %.1e  worst at x=%d y=%d" % (name, desc[:44], verdict, mx, mean, n, amax, worst % w, worst // w))
        if clipped:
            print("     (%d colour values above their alpha were clipped to 1, as a PNG export does)" % clipped)
    if verdicts:
        print("\nsummary: %d pass, %d close, %d fail/error" % (verdicts.count("PASS"), verdicts.count("CLOSE"), verdicts.count("FAIL") + verdicts.count("ERROR")))
    print("Our results as viewable PNGs: test/out/")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "chart":
        cmd_chart()
    elif cmd == "run":
        cmd_run("--cpu" in sys.argv)
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
