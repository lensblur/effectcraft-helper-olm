"""Minimal OpenEXR reader (standard library only): single-part scanline files, no compression
(or ZIP/ZIPS), HALF and FLOAT channels. Enough to read what After Effects and EffectCraft write."""
import array, struct, zlib

def _predict_undo(b):
    # EXR ZIP: reorder (even bytes then odd bytes) and undo the delta predictor
    n = len(b); out = bytearray(b)
    for i in range(1, n):
        out[i] = (out[i - 1] + out[i] - 128) & 255
    half = (n + 1) // 2
    res = bytearray(n)
    res[0::2] = out[:half]; res[1::2] = out[half:]
    return bytes(res)

def read_exr(path):
    d = open(path, "rb").read()
    if struct.unpack_from("<I", d, 0)[0] != 20000630:
        raise ValueError("not an EXR file")
    pos = 8; attrs = {}
    while d[pos] != 0:
        e = d.index(b"\0", pos); name = d[pos:e].decode(); pos = e + 1
        e = d.index(b"\0", pos); typ = d[pos:e].decode(); pos = e + 1
        size = struct.unpack_from("<i", d, pos)[0]; pos += 4
        attrs[name] = (typ, d[pos:pos + size]); pos += size
    pos += 1
    chans = []; b = attrs["channels"][1]; p = 0
    while b[p] != 0:
        e = b.index(b"\0", p); nm = b[p:e].decode(); p = e + 1
        ptype, _, xs, ys = struct.unpack_from("<iBxxxii", b, p); p += 16
        chans.append((nm, ptype))
    x0, y0, x1, y1 = struct.unpack("<4i", attrs["dataWindow"][1])
    w, h = x1 - x0 + 1, y1 - y0 + 1
    comp = attrs["compression"][1][0]
    lines = {0: 1, 1: 1, 2: 1, 3: 16}.get(comp)
    if comp not in (0, 2, 3) or lines is None:
        raise ValueError("compression %d not supported (use none or ZIP)" % comp)
    chans.sort(key=lambda c: c[0])           # stored alphabetically
    nblocks = (h + lines - 1) // lines
    offs = struct.unpack_from("<%dQ" % nblocks, d, pos)
    data = {nm: array.array("f", [0.0]) * (w * h) for nm, _ in chans}
    sz = {0: 4, 1: 2, 2: 4}
    for off in offs:
        y, n = struct.unpack_from("<ii", d, off)
        blk = d[off + 8:off + 8 + n]
        if comp != 0:
            blk = _predict_undo(zlib.decompress(blk))
        rows = min(lines, h - (y - y0)); q = 0
        for r in range(rows):
            for nm, pt in chans:
                cnt = w; s = sz[pt]
                seg = blk[q:q + cnt * s]; q += cnt * s
                if pt == 1: vals = struct.unpack("<%de" % cnt, seg)
                elif pt == 2: vals = struct.unpack("<%df" % cnt, seg)
                else: vals = struct.unpack("<%dI" % cnt, seg)
                base = (y - y0 + r) * w
                data[nm][base:base + cnt] = array.array("f", vals)
    return w, h, data, {nm: pt for nm, pt in chans}, {k: v for k, v in attrs.items() if v[0] in ("string",)}
