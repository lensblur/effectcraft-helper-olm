# effectcraft-helper-olm

Ports of OLM Digital's After Effects plug-ins to [EffectCraft](https://github.com/storytold/effectcraft) as one external
effect helper (plug-in API 2, helper protocol 1: `docs/external-helpers.md` in EffectCraft), so that the same looks can be
produced on Linux, Windows and macOS without After Effects.

**Credit.** All of these effects were designed and published by **OLM Digital, Inc.** (Apache-2.0); the original plug-ins for After Effects are available from [OLM Digital's open tools page](https://www.olm.co.jp/rd/categories/opentools). This project only
re-implements their behaviour, starting from the compiled plug-ins, and aims to stay as faithful as possible: names, parameter
order and defaults follow the originals. It is an independent implementation and is not affiliated with OLM Digital;
see `NOTICE`. Corrections from the original authors are very welcome.

**How this was made.** The code was written with the help of [Claude](https://claude.ai) (Anthropic's AI assistant), working from the compiled
plug-ins, and checked by the author against After Effects renders. The numbers in this README come from those comparisons and from `--selftest`.

## Installation

The helper is a single program, `effectcraft-helper-olm` (`effectcraft-helper-olm.exe` on Windows). Download the zip for your system from the
[Releases](../../releases) page (Windows and Linux; no macOS build has been tested yet, see "Build from source" below) and unpack it.
EffectCraft finds the program in any of these places:

| System | Folder for the program |
|---|---|
| Windows | `helpers\` next to `EffectCraft.exe`, or `%APPDATA%\EffectCraft\helpers\` |
| Linux | `helpers/` next to the EffectCraft executable, or `$XDG_CONFIG_HOME/effectcraft/helpers/` (usually `~/.config/effectcraft/helpers/`) |
| macOS | `helpers/` next to the EffectCraft executable, or `~/Library/Application Support/EffectCraft/helpers/` |
| Any | a folder you list in the environment variable `EFFECTCRAFT_HELPER_PATH` (several folders separated like `PATH`) |

(The "settings folder" is where EffectCraft keeps its preferences; if EffectCraft runs in portable mode, it is `EffectCraftData` beside the executable.)
Create the `helpers` folder if it does not exist. Then, in EffectCraft: **Effect ▸ Scan for Effect Helpers**. Helpers are never started
automatically for safety; to start them on every launch, set the environment variable `EFFECTCRAFT_HELPERS=1`. The effects appear in the
effects list under their usual categories (Blur & Sharpen, Stylize, Color Correction, Distort, ...). If something does not show up,
`Effect ▸ Scan for Effect Helpers` reports the error, and a helper that crashes three times is switched off (see EffectCraft's `docs/external-helpers.md`).
To check that the helper itself runs and your GPU works, run it in a terminal with `--selftest` (it needs no EffectCraft).

### Build from source

You need [Rust](https://rustup.rs) (a recent stable toolchain; on Windows also the "Desktop development with C++" part of the Visual Studio Build Tools).
In the project folder:

```
cargo build --release
```

The program is then `target/release/effectcraft-helper-olm` (`target\release\effectcraft-helper-olm.exe` on Windows); put it in one of the folders above.
The first build downloads the dependencies (including the two small library crates of EffectCraft) from the internet and takes a few minutes.
`cargo build --release` works the same way on macOS (Metal), but nobody has tested it there.

## Plug-ins, state and speed

Speed: 1920x1080 frame, NVIDIA GeForce RTX 3060 Laptop GPU (Vulkan), numbers from `--selftest`. "Reference" is the portable
CPU implementation that defines the behaviour; every GPU path is checked against it, and the CPU produces the same picture
if the GPU is unavailable or refuses a job. Comparisons were made with After Effects renders (32 bpc EXR, `tools/compare_exr.py`).

| Plug-in | Match with After Effects (tested cases) | Runs on | 1080p |
|---|---|---|---|
| OLM Blur | matches, except one Legacy-mode quirk (below) | GPU | ~18 ms (reference 230 ms) |
| OLM Directional Blur | matches | GPU; plain case also prepared on the GPU | ~55 ms (reference ≈ 420 ms) |
| OLM Anti Anti Alias | identical to After Effects on the 1500×2117 test picture (automatic colours, 693-colour palette) and on a 960×540 one; 8-bit pictures need the one-ulp input fix described below | CPU; *Use GPU* optional | ~45 ms (GPU path 75 ms) |
| OLM Color Keep | matches | GPU | ~70 ms (reference 150 ms) |
| OLM Color Key | matches in all 22+ tested cases, but only 29 colours | key on GPU, edges (Thin/Blur) on CPU | ~70 ms (reference ≈ 3 s) |
| OLM Distance Gradation | matches (18 cases) | CPU, all cores | ~80 ms |
| OLM UV Map | matches except steep texture edges (below) | CPU, all cores | not measured |
| OLM Toon Dilate | matches (radii 2, 5, 100) | CPU | not measured |
| OLM KiraKira | 18 of 18 full-resolution cases identical; Half resolution not reproduced | GPU, CPU fallback | ~50–100 ms (reference 150–300 ms) |
| OLM Smoother 2 | decisions verified routine by routine against the original's code; matches AE to EXR precision on the test charts; few real-case comparisons so far (see below) | CPU, all cores | roughly 0.2 s on a very edge-heavy synthetic 1080p frame (2 cores; cel art is much faster) |
| OLM Radial Blur | all 27 test cases match (checked after 1.9.2); see its own section below | CPU; GPU for the Zoom blur step | see its section |

## Known differences, problems and open points (honest list)

**Differences from the original that we did not or cannot remove**

* *Buttons.* EffectCraft plug-ins have no buttons. Anti Anti Alias' Init / Add automatic colors / Clear are replaced by the
  checkbox *Use automatic colors* (adds the 3x3-block colours every frame).
* *Hidden parameters and the parameter limit.* A helper cannot hide parameters (they are shown and ignored where the original
  hides them), and the helper keeps to 256 parameters, so **Color Key offers 29 colours instead of 200**. To be revisited when EffectCraft
  gets hidden parameters and arrays.
* *Bit depth.* Only the 32-bit float path of each plug-in was ported (that is what EffectCraft delivers). 8/16 bpc were not ported or tested.
* *Distance Gradation* grows the output layer by the padding in the original; here it is computed on an extended canvas and cropped to
  the layer. Padding is not used yet (`EffectPlugin::padding` could do it properly).
* *UV Map:* the host resizes the texture to the layer size; the original uses the texture at its own size.
* *Resolution:* KiraKira is exact at full resolution; its "Half" render case (After Effects Half resolution) differs and was dropped as an
  application difference. The Toon Dilate behaviour at reduced resolution was never checked.
* *Smoother 2:* Gamma Correction is ignored for Oklab, and Gamma colours are honoured only in the Gamma Colors mode.

**Our own approximations and open issues**

* *OLM Blur, Legacy mode:* the original compares each sampled colour with the previous one and carries the comparison across pixels
  (reset at 6 bands); we compare within the pixel. Visible effect found: the first pixel of a line in a flat neighbourhood. The normal mode is not affected.
* *UV Map:* against After Effects, steep texture edges differ: Nearest when the sample coordinate sits exactly on a texel boundary (about 1400 px
  of a test frame), Bilinear/Trilinear up to 0.06 (mostly ≤ 0.02) in about 17–20 k px, alpha textures up to 0.006. We tried gamma, quantisation and
  linear-space interpolation without explaining it; we believe it comes from After Effects' own colour conversion before the plug-in. Not reproduced.
* *Smoother 2 is the least tested port.* Its pattern engine (`src/smoother_recomp.rs`) is a readable Rust re-implementation of decision code that was
  first decoded from the plug-in's x86-64 code (about 7500 instructions) and then checked against a mechanical translation of that code
  (millions of random calls, 0 mismatches; the translation is not part of this repository). It was compared with After
  Effects only on the test charts, so expect problems on images unlike them. Known difference: at the image border the original reads memory outside the frame;
  this version simply drops those blend records.
* *Anti Anti Alias, 8-bit pictures:* an 8-bit picture is full of exact ties (two palette colours at the same integer distance from an edge pixel),
  and the last bit of each colour decides them. After Effects converts an 8-bit value `v` to float as `v * (1/255)`, EffectCraft as `v / 255`, which differ in the last
  bit for many `v`; before 1.9.5 this made 4521 of 3.2 million pixels pick another (equally good) palette colour. The effect now snaps opaque colours that are within 2e-4 of a
  multiple of 1/255 to `k * (1/255)` first (`aaa::snap_8bit`); after that the test picture is identical to After Effects. This guess about After Effects' conversion
  is confirmed only for sources decoded from 8-bit PNG; floating-point sources are not touched. The GPU path is slower than the multi-threaded CPU path at 1080p (transfers dominate), hence CPU by default.
* *Color Key:* the self-test prints one "note" about 313 pixels sitting on the tolerance edge of an exact-colour match; a last-bit difference
  flips them (the original's one-directional hue test). Not a rendering error.
* Not yet compared with the originals again after the latest optimisation work (multi-threading, GPU preparation); the GPU paths are checked
  against our own CPU references by `--selftest`, which is what protects the match.

**Behaviours of the original that we copied on purpose (they look like bugs)**

* Anti Anti Alias: translucent pixels with alpha ≤ 0.5 become transparent *white*; the original does not handle contours (add their grey levels by hand).
* Color Key: in Lab94 mode the colour offset applies to the second colour, as in the original.
* KiraKira: Exponential blur leaves channel 0 of 4-channel data unblurred; the blur works on a padded canvas even at 0°; OpenCV's *fixed-point* warpAffine
  (as in After Effects' build) is reproduced, which is what makes results identical.

**Things that went wrong on our side while building this (so nobody repeats them)**

* After Effects hands plug-ins straight, sRGB-encoded colour while EffectCraft frames are premultiplied; ignoring this made KiraKira look tinted and 100 % wrong
  until the input was un-premultiplied and the output multiplied by alpha. EXR files hold linear values, so compare after converting.
* After Effects under Wine renders Distance Gradation wrongly (distance only along columns); references must come from real Windows or macOS.
* JPEG decoding differs between After Effects and EffectCraft; use PNG/EXR for tests.

## Build and install

See "Installation" at the top.

## Parameters (same order as the original)

| Id | Name | Range / default |
|---|---|---|
| `amount` | Blur Amount | 1–1000 (slider to 50), 5 |
| `smoothness` | Legacy Smoothness | 1–100, 100 (Legacy mode only; hidden in the original) |
| `repeat` | Number of Repeat | 1–10, 2 |
| `bias` | Bias Direction | Vertical / Horizontal |
| `legacy` | Legacy | off |

## How it works

* `src/plan.rs`: parameters → list of 1-D passes (radius + half Gaussian kernel).
* `src/blur.wgsl`: one compute pass; one invocation per pixel; ping-pong storage buffers.
* `src/gpu.rs`: wgpu setup, one upload and one readback per frame, errors as `Err`.
* `src/cpu.rs`: reference implementation that defines the behaviour; used if the GPU fails.

Behaviour: separable Gaussian average of premultiplied RGB; alpha is never changed; a window stops
at the first pixel with alpha 0, so colour does not cross transparent gaps (the "divisions");
transparent pixels are copied. Default mode: radius ladders geometrically from *amount* to 3 px over
the repeats, sigma = radius/3. Legacy mode: constant radius, sigma = amount²·smoothness/300 divided
by the repeat index, including the original's window quirks (documented in `src/cpu.rs`).

## Tests and debugging

**1. Is it on the GPU, and does the GPU agree with the CPU reference?**

```
target/release/effectcraft-helper-olmblur --selftest
```

Prints the adapter, renders random frames (holes, flat areas, hard edges; every mode, many
sizes including 1x1) on the GPU and on the CPU reference, requires identical alpha and colour within
2e-4, and times a 1080p frame on both. Exit code 0 means everything agreed.

**2. Is it the same as the original OLMBlur.aex?**

The original can only be run in After Effects, so compare pictures:

```
python3 tools/olm_test.py chart   # writes test/chart.png and test/CASES.txt
# render every case in After Effects into test/ae/<case>.png (instructions inside the script)
python3 tools/olm_test.py run     # blurs the chart with the helper (GPU) and compares
python3 tools/olm_test.py run --cpu   # same with the CPU reference
```

PASS = within 16-bit rounding (3e-4). The report gives the worst pixel's coordinates, which
shows where a difference lives (an edge, a transparent gap, a particular mode).

`src/plan.rs` and `src/cpu.rs` also have unit tests (`cargo test`).

## Known approximation

In Legacy mode the original compares each sampled colour with the previously sampled one, and the
comparison carries over from the previous pixel of the scan (and resets at 6 bands). This port
compares within the pixel. The only visible effect found against After Effects renders: pixels at
index 0 of a line (first row in the vertical pass, first column in the horizontal pass) in a flat
neighbourhood. Default mode (the normal one) is not affected.

## Colour pipeline (read this when comparing with After Effects)

The helper blurs exactly the premultiplied values EffectCraft gives it. After Effects blurred
straight (un-premultiplied) sRGB-encoded colour. Where alpha < 1 the two differ; on opaque pixels
they agree.

## Licence

Apache-2.0, see NOTICE.


## OLM Directional Blur (added in 1.1)

Appears as **Blur & Sharpen ▸ OLM Directional Blur**. Parameters, groups and order follow the
original (Angle, Brightness Gain, Size Variation, Front/Back Blur Parameters, Noise Parameters with
Noise Layer). Seed/Offset/Thickness stay visible when Noise Type is Layer (EffectCraft cannot hide
parameters from a helper); they simply have no effect then.

* `src/dirblur.rs` (std only): the reference. Padding + rotation, component labelling, noise grid
  (Mersenne Twister), per-pixel lengths, scatter blur, rotate back, gain on straight colour. Its
  scatter output is bit-identical to the C++ core that was verified against After Effects renders;
  `finish_gather_cpu` is the same blur written as the gather the shader uses (max difference
  7e-7 on the test chart). `cargo test` covers it.
* `src/dirblur.wgsl` + `src/dirgpu.rs`: GPU executor (fade, gather, rotate-back; the gather runs
  in row bands so one submission stays short). Preparation (rotation, labelling, noise) runs on
  the CPU on all cores; the heavy blur runs on the GPU. If the GPU fails, the CPU reference renders.
* Colour: EffectCraft hands over sRGB-encoded premultiplied data, the same as After Effects does
  for the original; the effect divides by alpha, blurs, multiplies back, exactly like the original.
* Limit: work canvas ≤ 36 Mpixel (about a 4K frame is too big; the effect returns an error).

Test it: `effectcraft-helper-olm --selftest` (GPU vs CPU for both effects) and
`effectcraft-helper-olm --apply-dir in.f32 out.f32 W H angle=30 front=100 [cpu]`.


## OLM Anti Anti Alias (added in 1.2)

Appears as **Stylize ▸ OLM Anti Anti Alias**. It snaps anti-aliased edges back to the flat colours
of a palette (useful for cel animation). The original has the same algorithm for 8, 16 and 32 bit;
EffectCraft always hands over float frames, so there is one path here.

Parameters: *Number of Colors* (0–100), *Use automatic colors*, and a *Colors list* group with
Color 1–100 (the first *Number of Colors* are used).

**The three buttons (Init / Add automatic colors / Clear) cannot exist**: EffectCraft plug-ins have
no buttons. Tick *Use automatic colors* instead: every frame the effect adds each colour that fills
a whole 3x3 block of opaque pixels to the palette (this is what the original's button does once).
Or type the colours into the list by hand.

* `src/aaa.rs` (std only): the reference (palette, pass A: exact matches, pass B: opaque edge
  pixels modelled as a blend of two palette colours, pass C: translucent pixels). Unit tests: `cargo test`.
* `src/aaa.wgsl` + `src/aaagpu.rs`: the three passes on the GPU. The palette is built on the CPU
  (a sequential scan). If the GPU fails, the CPU reference renders.
* The original's manual notes that contours are not handled: for a black outline add its grey levels
  to the colour list by hand.
* Known quirk, copied on purpose: translucent pixels with alpha <= 0.5 become transparent *white*.
* Self-test: `--selftest` compares GPU with CPU on random cel-like frames. A very small fraction of
  pixels may flip on exact ties (float comparisons); more than 0.1% is reported as a failure.
* Manual run: `effectcraft-helper-olm --apply-aaa in.f32 out.f32 W H auto=1 color=1,0,0 [cpu]`.

Checked against After Effects (PNG, 32-bit float, automatic colours): 99.84 % of the pixels are
identical; the rest are edge pixels where two blend models score almost the same.


## OLM Color Keep (added in 1.2)

Appears as **Stylize ▸ OLM Color Keep**. The inverse of a colour key: it keeps the pixels whose
colour is in the list and makes everything else transparent.

Parameters: *Enabled Color Num* (1–200, default 1) and Color 1–200 (the first *Enabled Color Num*
are used). Like the original, the default colour is black, so at first only black pixels remain;
choose the colours to keep and raise the count.

* `src/ck.rs` (std only): the reference. A pixel keeps its alpha when its colour is within 1e-4 on
  every channel of a listed colour, otherwise it becomes fully transparent. After Effects hands
  plug-ins straight colour and EffectCraft frames are premultiplied, so the comparison is done on
  `rgb / alpha`; removed pixels are written as transparent black. Unit tests: `cargo test`.
* `src/ck.wgsl` + `src/ckgpu.rs`: the same on the GPU (one pass, one thread per pixel). If the
  GPU fails, the CPU reference renders.
* Self-test: `--selftest`. Manual run: `effectcraft-helper-olm --apply-ck in.f32 out.f32 W H color=1,0,0 [cpu]`.
* The eyedropper of EffectCraft can pick a colour that is a little off (a few 1/255) on partly
  transparent pixels; the match tolerance is 1e-4 like the original's, so enter such colours by hand.
* Colour spaces: the colour list and the pixels are compared as they come from the host, exactly
  like the original compares its colour parameters with its pixels.

## OLM Color Key (added in 1.2.1, edges in 1.3.0)

Keys out (or, with **Color Keep**, keeps) a list of colours. Parameters follow the original:
Color Keep, Threshold, *Threshold Parameters* (Premultiplied Color, Color Space RGB / HSV / Lab76 /
Lab94 / YUV / YCrCb, Force Lower Precision, Per Color, Per Component and the three component
thresholds), Number of Colors, Enable Replace and, per colour, *Use Color*, *Color*, the thresholds
of *Per Color* / *Per Component*, *Use Replace Color* and *Replace Color*.

Since 1.3.0 the **Edge** parameters are ported too: *Edge Thin Amount* (integer, negative erodes the
keyed region, positive grows it), *Edge Thin Distance Type* (Box / Approximate / Euclidean), *Edge Blur
Amount*, *Edge Blur Distance Type* and *Edge Blur Direction* (Inside / Around / Outside). The keying runs
on the GPU, the edge stages on the CPU (they are sequential distance transforms), so frames with an
active edge are slower than plain keying.

Differences you will notice:

* **29 colours instead of 200** (30 before 1.3.0). EffectCraft allows at most 256 parameters per plug-in
  and every colour needs eight (17 + 29 x 8 = 249). The original's slider stops at 30.
* EffectCraft cannot hide parameters, so the thresholds of *Per Color* / *Per Component* and the
  replace colours are always visible; they are ignored while their switch is off. Replace colours
  only work with **Color Keep** and **Enable Replace** on, as in the original.
* The helper is 32-bit float, so *Force Lower Precision* only changes the rounding slack of the
  comparison (Full 1e-6, 16bit 1/65536, 8bit 1/510), exactly as the original does.

The colour tests reproduce the original's behaviour, including its oddities:
YUV and YCrCb ignore their third channel, the Lab tests accumulate an offset from the second enabled
colour on, and the HSV hue is compared in one direction only.

`--apply-ckey in.f32 out.f32 W H color=R,G,B [thr=..] [cthr=..] [replace=R,G,B] [space=1..6] [threshold=..] [keep] ...`
runs it on a raw frame (see `src/ckeyselftest.rs`).

## OLM Distance Gradation (added in 1.4.0)

Gradient from the distance to the edge of the layer's alpha (In/Out: Inside, Outside, Both), Invert, Render Mode
(RGB / Layer), Use Background Color, Interpolation (Constant, Linear, Sphere, Power), Blur (box / Gaussian).
CPU implementation. Limitation: the original grows the output by the padding (Outside/Both); EffectCraft cannot
enlarge a layer, so the result is cropped to the layer (add a bigger layer / precomp margin yourself).

## OLM UV Map (added in 1.5.0)

Appears as **Distort ▸ OLM UV Map**. Apply it to the UV map layer and pick the texture layer in **Texture**
(red = U, green = V, V flipped). Interpolation Method: Nearest Neighbor, Bilinear, Trilinear (mipmaps,
default); Smoothness (0..1) only matters for Trilinear. CPU implementation. EffectCraft resamples the texture
layer to the UV map layer's size (centred), so use a texture with the same size as the UV map layer.

## OLM Smoother 2 (added in 1.6.0, CPU)

**Stylize ▸ OLM Smoother 2**: morphological anti-aliasing of flat artwork (v1 sRGB / v2 Linear / v2 Oklab,
Smoothness, Extra Smooth, Smooth Range, Color Key, Gamma). The decision logic is a readable Rust re-implementation (`src/smoother_recomp.rs`) of the original's pattern engine, checked against a
mechanical translation of the original code, and agrees with After Effects renders of the test charts to EXR precision. EffectCraft cannot hide parameters, so Gamma Correction is ignored for
Oklab and the gamma colours only count in "Gamma Colors" mode. Developer mode:
`--apply-sm in.f32 out.f32 W H [version=N smoothness=N extra=N range=N]`.

## OLM Toon Dilate (added in 1.7.0, CPU)

Appears as **Stylize ▸ OLM Toon Dilate**. One parameter, **Search Radius** (0–100 px, default 2). Pixels whose alpha is
exactly 1.0 are the source; their colour (and alpha) is spread over the transparent and semi-transparent pixels around
them, `ceil(radius × resolution scale)` pixels far (Chebyshev distance, computed by two chamfer passes like the
original). Radius 0 returns the layer unchanged.

## OLM KiraKira (added in 1.8.0, CPU)

Appears as **Stylize ▸ OLM KiraKira**. Star/streak glow: the Channel (Alpha, Luminance, RGB, Brightness) is raised to the
Strength exponent, blurred along Vertical / Horizontal / Diagonal / Diagonal 2 (rotated by Glow Rotation) and as a square
Highlight, tinted with the direction colours, multiplied by Brightness Gain and merged with the source (Premultiply / Add).
Blur Mode: Box, Approximated Gaussian, Gaussian, Exponential. **Not available:** the Ramp gradients of the original
(plain colours only). All lengths are scaled by the resolution scale.

KiraKira renders on the GPU when one is available (parameter group **Debug ▸ Renderer**: *Auto* or *CPU only*); Approximated Input and the
Debug views always use the CPU path. `effectcraft-helper-olm --selftest` compares GPU and CPU.

## OLM Radial Blur (added in 1.9.0; CPU, GPU for Zoom)

**Blur & Sharpen ▸ OLM Radial Blur**: Zoom or Rotation blur around Center with inner/outer Strength, Offset (+Mode),
Edge Fade, Repeat Border, Ellipse Ratio/Angle, Quality, Brightness Gain, Size Variation and Noise (Smooth/Block/Layer).
CPU reference (all cores, about 0.13 s for a 1280×720 Zoom blur at Quality 5 on two cores) plus a
GPU path for the Zoom blur step (`src/radial.wgsl` + `src/radialgpu.rs`). The polar canvas, noise
planes and the mapping back to the frame stay on the CPU; the GPU runs Edge Fade and the scatter.
The original adds every source into its targets in ascending source order; the shader does it as
a gather over the same ascending order, so each float sum is formed in the same order (checked on
the CPU: bit-identical). The GPU's own arithmetic (fused multiply-add, division) can still move
the last bits, so `--selftest` allows 2e-3 against the CPU reference. Rotation always runs on the
CPU. If the GPU is missing or refuses (shader, memory, buffer limits), the CPU reference renders;
the reason is printed to stderr. **The GPU path has not been compiled or run by the author yet; run
`--selftest` first.** `OLM_TIMING=1` prints the GPU timing.

### How it was ported

The original (`OLMRadialBlur.aex`, v1.5.0, a 64-bit Windows DLL) was reverse-engineered from the binary; the
code in `src/radial.rs` is a re-implementation, not a copy. The pipeline is the original's:

1. Un-premultiply the layer, then resample it into a **polar canvas**: Zoom → one row per angle step
   (`360 · Quality` rows, 0.2° at Quality 5) and one column per pixel of radius; Rotation → the transposed layout.
   The same sampling positions are used for the colour, the *Size Variation* plane and the *Noise* plane.
2. **Pass 1** (Edge Fade) smooths the alpha along each row with the Gaussian tables of the original
   (`exp(-i² / (2(n/3)² + ε))`, built with the original's evaluation order).
3. **Pass 2** scatters every pixel along its row with a per-pixel length (strength × size plane × noise plane),
   keeping the largest contributing weight as the output alpha; the colour is normalised afterwards.
4. The canvas is mapped back to the frame with `atan2` and a bilinear lookup; Brightness Gain is applied on straight colour.

The Noise parameters are the original's value noise: a Mersenne-Twister grid (a 100-entry phase table, seed, Offset
in degrees, Thickness = cell size), Smooth (cubic) or Block interpolation. *Noise Layer* uses the luma of another layer.
Like the other helpers, the maths follows the original's **float evaluation order** (including the plug-in's own vector
`sinf`, and `atan2f` computed in double precision as the MSVC runtime does), because many of the differences between
a naive port and After Effects are a few float ulps that a steep alpha edge amplifies into visible pixels.

### A bug in the original, reproduced on purpose

The *Size Variation* and *Noise* planes are looked up with a one-channel bilinear sampler. In the **Repeat Border**
version of that sampler (`0x9A20` in the 32-bit-float path) the right-hand taps are read one element too far:

```
original:  (1 - fx) * p[x0]  +  fx * p[x0 + 2]          (the last column even reads into the next row)
correct:   (1 - fx) * p[x0]  +  fx * p[x0 + 1]
```

The effect is that, wherever a plane is not flat, After Effects' noise/size multiplier is shifted by about
0.65 px along x relative to the picture, and the shift repeats in every noise cell. The version without Repeat Border is
a normal bilinear sampler. `sample_plane_clamped` in `src/radial.rs` copies the off-by-one (reads past the buffer
return 0).

How it was found: for weeks the noise renders differed from After Effects by up to 0.1 while the noise plane itself
was provably right (a noise generator that matches the original's memory to 5e-7). An empirical "average of x-1 and x
plus a plane shift of +1" reduced the error but never to zero. We then attached a debugger (x64dbg) to After Effects,
logged the sampling position `(x, y)` and the returned value of 3 784 calls of the plane sampler, and compared them
with a bilinear lookup in a plane dumped from memory. A fit with a right tap of `x0 + 2` matched all 3 294 points to
1.1e-7. After replacing the empirical rules by this exact behaviour, the Size Variation and Noise (Smooth, Block)
cases match After Effects with no pixel above 1e-3.

### Status against After Effects renders (1280×720, 32-bit float EXR, tolerance 1e-3)

* Zoom, Rotation, Offset/Mode, Edge Fade, Quality, Repeat Border on/off, Gain, off-centre Center: **identical**.
* Size Variation, Noise Smooth and Block (several seeds, Thickness, Offset): **identical** (largest difference ~2e-4).
* *Ellipse* (Ratio 2, Angle 30°, off-centre Center): **identical** (largest difference 5e-7) once the Center is the one the
  After Effects project really had: its Y was 400.00003, not 400 (a 1-ulp difference that flips the rounding of the
  size/noise plane lookup and so the kernel length of a few pixels). Typed as 400.0 the same render differs in about
  110 pixels of alpha ≈ 0.01; this is a property of the test input, not of the port.
* *Noise Layer* on a hard-edged layer (cases 23/24, a black/white step) matches too: the luma of a white pixel must be exactly 1.0 (double-precision weights), 0.99999994 shortens the kernel by one pixel on the step's edge.
* Test with `tools/compare_exr.py ours.exr ae.exr --premult`.

### Parameters and how they map

| EffectCraft | Original | Notes |
|---|---|---|
| Blur Type | Blur Type | Zoom / Rotation. |
| Center | Center | Point in layer pixels; default is the middle of the frame. Its exact float value matters (see the ellipse note above). |
| Strength / Offset Mode / Offset / Edge Fade (Outer, Inner) | same | Integers 0–2000 / 0–500 / 0–100. Offset and Mode only act in Rotation (as in the original). Zoom lengths scale with the preview resolution; Rotation lengths are angle steps and do not. |
| Repeat Border | Repeat Border | Also selects which plane sampler is used (the buggy one when on). |
| Ratio / Angle | Ellipse | Ratio 1–5; Angle in degrees. |
| Quality | Quality | 1–50 (rounded to an integer). More rows in the polar canvas: 360 · Quality. |
| Brightness Gain | Brightness Gain | Applied to straight colour, clamped at 1.0 from above only. |
| Size Variation, Noise Variation, Noise Type, Noise Layer, Seed, Offset (angle), Thickness | same | Offset is degrees converted to radians (OLM Directional Blur divides differently). |

### Things to know (so there are no surprises)

* **Values above 1 are clamped.** The original limits the coloured output to 1.0 after the gain, so HDR highlights (>1)
  are limited too, exactly like in After Effects.
* **Nothing happens** when Strength, Offset and Edge Fade are all 0 (outer and inner); the layer is passed through.
* **Frame size limit:** the polar canvas must stay under 40 million cells (e.g. very large frames at Quality 50 are
  refused with an error message; what EffectCraft then shows for the layer is up to the host). Memory grows with the cell count.
* **Noise Layer** reads the luma `0.299 R + 0.587 G + 0.114 B` of the *premultiplied* layer (so transparent areas are
  0), in double precision. If the layer has another size than the frame, it is resampled with nearest neighbour;
  the original works in the layer's own pixel grid, so differently sized noise layers can differ slightly (not
  compared against After Effects). If the layer is missing, Noise Type Layer behaves as "no noise".
* **Colour space:** the helper works on whatever the host hands over (linear in EffectCraft's float pipeline). The
  After Effects comparison renders were 32-bit linear; an 8/16-bit project in After Effects applies the effect on
  gamma-encoded values, which gives different results for the same layer by design. EffectCraft has no such mode.
* **GPU vs CPU:** the CPU path is the reference and matches After Effects; the GPU path (Zoom only) is checked against
  the CPU in `--selftest` with a small tolerance and can differ by a few ulps.
* **Reading past the buffer:** the Repeat Border sampler of the original reads one element beyond the plane in the
  last column of the last row (garbage memory in After Effects). We use 0; the value cannot be reproduced and only
  affects a pixel at the bottom-right corner of the polar canvas, which is outside the frame in practice.

### What has and has not been compared with After Effects

Compared (and identical): everything in "Status" above, including Zoom/Rotation, Offset modes, Edge Fade, Quality,
Repeat Border, Gain, Ellipse, Size Variation, Noise Smooth/Block/Layer (hard-edged layer).
Not compared: Noise Layer with a soft or coloured layer in Rotation mode, Rotation together with Noise, Quality values
other than 5 together with Noise, preview scales other than 1, layers of a different size than the comp, and the
GPU path. The code handles them by the same rules, but there is no AE render to confirm them. If you find a
difference, send the AE and EffectCraft EXRs plus the parameter values: with `tools/compare_exr.py` the error pattern
usually points straight at the cause (a ring of wrong pixels at a step edge = a one-pixel kernel length; a
uniform shift = a sampler/centre difference).

### Troubleshooting

* *The helper prints "using the CPU"*: the GPU or its shader was refused; the message names the reason. The result
  is still correct (just slower).
* *"frame too large for OLM Radial Blur"*: lower Quality or the preview resolution.
* *A render differs from After Effects by about 0.01 along a few pixels*: check that Center, Angle, Seed and Thickness
  are bit-identical to the AE project (typing 400 vs an animated 400.00003 changes kernel lengths by one pixel).
