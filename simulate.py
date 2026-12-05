#!/usr/bin/env python3
"""
Math Garden: Psychedelic Wing.

A Gray-Scott reaction-diffusion culture grows a little every run. The
chemistry is only the seed. The art is what you see when you look at it
through a randomly generated "trip":

  * a complex-plane lens: kaleidoscope, wormhole, vortex, z^n bloom,
    sin(z) lattice or Joukowski inversion (the culture lives on a torus,
    so any mapping tiles it seamlessly)
  * liquid domain warping, partly driven by the culture itself
  * cosine rainbow palettes that cycle with height, angle and radius
  * holographic sheen from the surface normals, neon contour lines,
    black voids, chromatic aberration, bloom and video-feedback echoes

Every run draws a fresh random seed. Set MATH_GARDEN_SEED to force one.
State persists in state.npz.
"""

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
SIZE = 224             # simulation grid (wraps as a torus)
STEPS = 7000           # chemistry steps per run
RENDER_PX = 1100       # full-size plate
ARCHIVE_PX = 900       # archived plate
THUMB_PX = 320         # gallery strip thumbnail
MAX_ARCHIVE = 90       # keep this many past works on disk

DU, DV = 0.16, 0.08
DT = 1.0

FEED_SPREAD = 0.0040   # how far feed drifts across the canvas
KILL_SPREAD = 0.0020   # how far kill drifts across the canvas

UPSAMPLE = 3                                  # spectral upsample before sampling
MIP_SIGMAS = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0)  # anti-alias pyramid, in upsampled cells
TAU = 2.0 * math.pi

DOCS = "docs"
ARCHIVE_DIR = os.path.join(DOCS, "archive")
STATE_FILE = "state.npz"
MANIFEST_FILE = os.path.join(DOCS, "archive.json")

LOCAL_TZ = ZoneInfo("America/Chicago")
EARLIEST_LOCAL_HOUR = 2   # scheduled runs before 2am local time are skipped

# ----------------------------------------------------------------------
# Chemistry regimes (Pearson's map). One is drawn at random each run.
# ----------------------------------------------------------------------
REGIMES = [
    ("Labyrinth",   0.0290, 0.0570),
    ("Perforation", 0.0390, 0.0580),
    ("Turbulence",  0.0260, 0.0510),
    ("Fingerprint", 0.0300, 0.0560),
    ("Ripple",      0.0180, 0.0510),
    ("Migration",   0.0140, 0.0450),
    ("Vesicle",     0.0300, 0.0620),
    ("Pulse",       0.0250, 0.0600),
]

# ----------------------------------------------------------------------
# Cosine palettes: colour(t) = a + b * cos(2pi * (c*t + d))
# ----------------------------------------------------------------------
PALETTES = [
    ("Acid Rainbow",      (.50, .50, .50), (.50, .50, .50), (1.0, 1.0, 1.0), (.00, .33, .67)),
    ("Toxic Sunset",      (.50, .50, .50), (.50, .50, .50), (1.0, 1.0, 1.0), (.00, .10, .20)),
    ("Electric Koi",      (.50, .50, .50), (.50, .50, .50), (1.0, 1.0, 0.5), (.80, .90, .30)),
    ("Candy Ultraviolet", (.50, .50, .50), (.50, .50, .50), (1.0, 0.7, 0.4), (.00, .15, .20)),
    ("Mercury Glitch",    (.50, .50, .50), (.50, .50, .50), (2.0, 1.0, 0.0), (.50, .20, .25)),
    ("Deep Sea Rave",     (.80, .50, .40), (.20, .40, .20), (2.0, 1.0, 1.0), (.00, .25, .25)),
    ("Lysergic Bloom",    (.50, .50, .50), (.50, .50, .50), (1.0, 1.0, 1.0), (.30, .20, .20)),
    ("Hologram",          (.60, .50, .70), (.40, .50, .30), (1.0, 1.0, 1.0), (.85, .55, .15)),
    ("Vaporwave",         (.66, .50, .75), (.34, .40, .25), (1.0, 1.0, 1.0), (.60, .90, .30)),
    ("Infrared Dream",    (.55, .35, .45), (.45, .35, .45), (1.0, 1.5, 1.0), (.00, .50, .75)),
]

LENSES = ["Kaleidoscope", "Wormhole", "Vortex", "Bloom", "Lattice", "Inversion"]
LENS_BLURB = {
    "Kaleidoscope": "Kaleidoscope",
    "Wormhole":     "Log-polar wormhole",
    "Vortex":       "Singular vortex",
    "Bloom":        "z<sup>n</sup> bloom",
    "Lattice":      "sin(z) lattice",
    "Inversion":    "Joukowski inversion",
}

# ----------------------------------------------------------------------
# Title vocabulary
# ----------------------------------------------------------------------
ADJECTIVES = [
    "Lysergic", "Hyperbolic", "Melting", "Fractal", "Electric", "Infinite",
    "Liquid", "Prismatic", "Astral", "Holographic", "Feral", "Ultraviolet",
    "Cosmic", "Dissolving", "Spiralling", "Iridescent", "Neon", "Molten",
    "Radiant", "Unbound", "Humming", "Sixth", "Breathing", "Inside-Out",
]
NOUNS = [
    "Mandala", "Wormhole", "Bloom", "Cathedral", "Jellyfish", "Signal",
    "Kaleidoscope", "Fever", "Lotus", "Vortex", "Hologram", "Serpent",
    "Eye", "Orchard", "Nebula", "Daydream", "Frequency", "Labyrinth",
    "Sunrise", "Overture", "Hive", "Choir", "Reactor", "Garden",
]


# ----------------------------------------------------------------------
# Chemistry
# ----------------------------------------------------------------------
def laplacian(Z):
    """9-point kernel: center -1, orthogonal 0.2, diagonal 0.05 (sums to zero)."""
    up, dn = np.roll(Z, 1, 0), np.roll(Z, -1, 0)
    return (
        -Z
        + 0.20 * (up + dn + np.roll(Z, 1, 1) + np.roll(Z, -1, 1))
        + 0.05 * (
            np.roll(up, 1, 1) + np.roll(up, -1, 1)
            + np.roll(dn, 1, 1) + np.roll(dn, -1, 1)
        )
    )


def step(A, B, feed, kill):
    reaction = A * B * B
    A += DT * (DU * laplacian(A) - reaction + feed * (1.0 - A))
    B += DT * (DV * laplacian(B) + reaction - (feed + kill) * B)
    np.clip(A, 0.0, 1.0, out=A)
    np.clip(B, 0.0, 1.0, out=B)
    return A, B


def parameter_field(base_feed, base_kill, rng):
    """Smooth variation of feed/kill so regions of one canvas sit in different regimes."""
    def field(amplitude):
        n = blur(rng.random((SIZE, SIZE)).astype(np.float32), 70)
        n -= n.min()
        span = n.max() or 1.0
        return ((n / span) * 2.0 - 1.0) * amplitude

    feed = np.clip(base_feed + field(FEED_SPREAD), 0.008, 0.075).astype(np.float32)
    kill = np.clip(base_kill + field(KILL_SPREAD), 0.040, 0.070).astype(np.float32)
    return feed, kill


def sow(A, B, rng, count=7):
    """Drop circular seed blobs of B into the medium (wrapping at the edges)."""
    axis = np.arange(SIZE)
    for _ in range(count):
        cy, cx = rng.integers(0, SIZE, 2)
        r = int(rng.integers(3, 8))
        dy = np.minimum(np.abs(axis - cy), SIZE - np.abs(axis - cy))
        dx = np.minimum(np.abs(axis - cx), SIZE - np.abs(axis - cx))
        disc = (dy[:, None] ** 2 + dx[None, :] ** 2) <= r * r
        A[disc] = 0.50
        B[disc] = 0.25
    noise = rng.uniform(-0.02, 0.02, (SIZE, SIZE)).astype(np.float32)
    np.clip(A + noise, 0, 1, out=A)
    np.clip(B + noise, 0, 1, out=B)
    return A, B


def fresh_medium(rng):
    A = np.ones((SIZE, SIZE), dtype=np.float32)
    B = np.zeros((SIZE, SIZE), dtype=np.float32)
    return sow(A, B, rng, count=70)


def evolve(A, B, feed, kill, rng):
    """Run the chemistry, resuscitating the system if it dies out."""
    chunk = 400
    for _ in range(0, STEPS, chunk):
        for _ in range(chunk):
            A, B = step(A, B, feed, kill)
        if not np.isfinite(B).all():
            A, B = fresh_medium(rng)
        elif B.mean() < 0.004:          # medium has gone sterile
            A, B = sow(A, B, rng, count=40)
    return A, B


# ----------------------------------------------------------------------
# Image helpers
# ----------------------------------------------------------------------
def blur(Z, passes):
    """Separable [1,2,1] blur over axes 0 and 1, repeated. Wraps at the edges."""
    out = Z
    for _ in range(passes):
        for axis in (0, 1):
            out = 0.25 * (np.roll(out, 1, axis) + 2.0 * out + np.roll(out, -1, axis))
    return out


def resize_rgb(img, size, resample):
    """Resize a float RGB array channel by channel (Pillow 'F' images)."""
    return np.stack([
        np.asarray(Image.fromarray(np.ascontiguousarray(img[..., c])).resize((size, size), resample))
        for c in range(3)
    ], axis=-1)


def glow(img, factor, passes):
    """Cheap wide blur: shrink, blur, grow back."""
    px = img.shape[0]
    small = resize_rgb(img, max(px // factor, 8), Image.BILINEAR)
    return resize_rgb(blur(small, passes), px, Image.BICUBIC)


def smooth_noise(rng, px, cells=5, octaves=3):
    """Low-frequency fractal noise in [-1, 1]."""
    out = np.zeros((px, px), np.float32)
    amp, total = 1.0, 0.0
    for _ in range(octaves):
        g = rng.standard_normal((cells, cells)).astype(np.float32)
        out += amp * np.asarray(Image.fromarray(g).resize((px, px), Image.BICUBIC))
        total += amp
        amp *= 0.5
        cells *= 2
    out /= total
    return out / (np.abs(out).max() + 1e-6)


# ----------------------------------------------------------------------
# Sampling the culture through a lens
# ----------------------------------------------------------------------
def field_pyramid(B):
    """Normalize B, upsample it spectrally (stays seamless), and build blurred levels.

    The levels are a mip pyramid: where a lens squeezes many cells into one
    pixel we read from a blurrier level instead of getting moire noise.
    """
    n = B.shape[0]
    N = n * UPSAMPLE
    pad = (N - n) // 2
    lo, hi = np.percentile(B, 2.0), np.percentile(B, 98.5)
    h = (B.astype(np.float64) - lo) / max(hi - lo, 1e-6)

    spec = np.zeros((N, N), np.complex128)
    spec[pad:pad + n, pad:pad + n] = np.fft.fftshift(np.fft.fft2(h))
    f = np.fft.fftshift(np.fft.fftfreq(N))
    f2 = f[None, :] ** 2 + f[:, None] ** 2

    levels = []
    for s in MIP_SIGMAS:
        g = np.exp(-2.0 * math.pi ** 2 * s * s * f2)
        lvl = np.fft.ifft2(np.fft.ifftshift(spec * g)).real * UPSAMPLE * UPSAMPLE
        levels.append(lvl.astype(np.float32))
    return levels


def sample(G, X, Y):
    """Bilinear lookup in a periodic grid. X, Y are in periods (1.0 = once around)."""
    n = G.shape[0]
    gx = np.mod(X, 1.0) * n
    gy = np.mod(Y, 1.0) * n
    x0, y0 = np.floor(gx), np.floor(gy)
    fx, fy = gx - x0, gy - y0
    x0 = x0.astype(np.intp) % n
    y0 = y0.astype(np.intp) % n
    x1, y1 = (x0 + 1) % n, (y0 + 1) % n
    top = G[y0, x0] * (1 - fx) + G[y0, x1] * fx
    bot = G[y1, x0] * (1 - fx) + G[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def lod_map(X, Y, N):
    """Pyramid level per pixel, from how many field cells one pixel covers."""
    def d(A, axis):
        g = np.diff(A, axis=axis)
        g -= np.round(g)                # ignore whole-period jumps at branch cuts
        return np.concatenate([g, g.take([-1], axis=axis)], axis=axis)

    jx = d(X, 1) ** 2 + d(Y, 1) ** 2
    jy = d(X, 0) ** 2 + d(Y, 0) ** 2
    footprint = N * np.sqrt(np.maximum(jx, jy))
    return np.clip(np.log2(footprint + 1e-6) + 0.3, 0, len(MIP_SIGMAS) - 1)


def sample_mip(levels, X, Y, lod):
    out = np.zeros(X.shape, np.float32)
    for i, G in enumerate(levels):
        w = 1.0 - np.abs(lod - i)
        m = w > 1e-3
        if m.any():
            out[m] += w[m] * sample(G, X[m], Y[m])
    return out


def lens(trip, z):
    """Map screen points z (complex, roughly |z| <= 1.4) into field space."""
    z = z * np.complex64(np.exp(1j * trip["rot"]))

    if trip["fold"]:                    # mirror-fold into a kaleidoscope wedge
        r = np.abs(z)
        th = np.angle(z) + trip["twist"] * r
        wedge = TAU / trip["fold"]
        th = np.abs(np.mod(th, wedge) - wedge / 2)
        z = r * np.exp(1j * th)

    kind, zoom = trip["lens"], trip["zoom"]
    if kind == "Wormhole":
        # Log-polar spiral. Integer n, m keep the seam at theta = pi invisible.
        r = np.maximum(np.abs(z), 1e-5)
        th, lr = np.angle(z), np.log(r)
        X = trip["n"] * th / TAU + trip["a"] * lr
        Y = trip["m"] * th / TAU + trip["b"] * lr
        return X + trip["ox"], Y + trip["oy"]
    if kind == "Vortex":
        r = np.abs(z)
        w = zoom * r ** 0.85 * np.exp(1j * (np.angle(z) + trip["swirl_k"] / (r + 0.2)))
    elif kind == "Bloom":
        w = zoom * (z ** trip["power"] + complex(trip["mix_re"], trip["mix_im"]) * z)
    elif kind == "Lattice":
        w = zoom * 2.0 * np.sin(trip["freq"] * z) / trip["freq"]
    elif kind == "Inversion":
        safe = np.where(np.abs(z) < 1e-4, 1e-4, z)
        w = zoom * (z + complex(trip["k_re"], trip["k_im"]) / safe)
    else:                               # Kaleidoscope: the fold does the work
        w = zoom * z
    return w.real + trip["ox"], w.imag + trip["oy"]


# ----------------------------------------------------------------------
# The trip: every visual decision for one plate, drawn from the RNG
# ----------------------------------------------------------------------
def design_trip(rng, seed, lens_name=None):
    u = rng.uniform
    kind = lens_name or LENSES[int(rng.integers(len(LENSES)))]
    pal_name, pa, pb, pc, pd = PALETTES[int(rng.integers(len(PALETTES)))]
    fold = int(rng.choice([5, 6, 7, 8, 9, 10, 12])) if (kind in ("Kaleidoscope", "Wormhole") or u() < 0.3) else 0

    n, m = u(0.04, 0.12), u(-0.05, 0.05)   # wormhole is always folded, so any scale is seamless
    a, b = u(-0.04, 0.04), u(0.05, 0.11)
    kmag, kang = u(0.08, 0.3), u(0, TAU)

    return dict(
        seed=int(seed), lens=kind, palette=pal_name, fold=fold,
        rot=u(0, TAU), twist=u(-1.5, 1.5) if fold else 0.0,
        zoom=u(0.10, 0.22), ox=u(), oy=u(),
        n=n, m=m, a=a, b=b,
        swirl_k=float(rng.choice([-1.0, 1.0])) * u(1.0, 3.0),
        power=int(rng.integers(2, 5)), mix_re=u(-0.5, 0.5), mix_im=u(-0.5, 0.5),
        freq=u(1.8, 3.2), k_re=kmag * math.cos(kang), k_im=kmag * math.sin(kang),
        warp=u(0.005, 0.02), liquid=u(0.0, 0.03), liquid_freq=u(0.5, 2.5),
        pa=list(pa), pb=list(pb), pc=[x * u(0.8, 1.25) for x in pc], pd=list(pd),
        bands=u(0.6, 1.6), spin=int(rng.choice([-2, -1, 0, 1, 2])), radial=u(-1.2, 1.2),
        drift=u(0.1, 0.6), iri=u(0.2, 0.9), phase=u(),
        lines=int(rng.choice([0, 0, 3, 5, 7])),
        void=u(0.25, 0.5) if u() < 0.55 else 0.0, void_invert=bool(u() < 0.5),
        relief=u(0.15, 0.35), aberration=u(0.003, 0.009),
        core=u(0.2, 0.6) if kind in ("Wormhole", "Inversion", "Vortex") else u(0.0, 0.25),
        echo=bool(u() < 0.5), echo_zoom=u(0.08, 0.2), echo_turn=u(-12, 12),
        sat=u(1.1, 1.45),
    )


# ----------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------
def render(B, trip, px=RENDER_PX):
    rng = np.random.default_rng(trip["seed"])
    levels = field_pyramid(B)
    N = levels[0].shape[0]

    ax = ((np.arange(px, dtype=np.float32) + 0.5) / px) * 2 - 1
    zx, zy = np.meshgrid(ax, ax)
    z0 = (zx + 1j * zy).astype(np.complex64)
    r0, th0 = np.abs(z0), np.angle(z0)
    n1, n2, n3 = (smooth_noise(rng, px) for _ in range(3))

    def value(z):
        X, Y = lens(trip, z)
        X = np.nan_to_num(X + trip["warp"] * n1, posinf=0.0, neginf=0.0).astype(np.float32)
        Y = np.nan_to_num(Y + trip["warp"] * n2, posinf=0.0, neginf=0.0).astype(np.float32)
        # Liquid self-warp: the culture pushes its own coordinates around
        ang = TAU * trip["liquid_freq"] * sample(levels[4], X, Y)
        X += trip["liquid"] * np.cos(ang)
        Y += trip["liquid"] * np.sin(ang)
        return np.clip(sample_mip(levels, X, Y, lod_map(X, Y, N)), 0.0, 1.0)

    # Chromatic aberration: each channel looks through a slightly different lens
    ca = trip["aberration"]
    chans = [value(z0 * (1 + ca)), value(z0), value(z0 * (1 - ca))]
    v = chans[1]

    # Surface normals from the height field
    gy, gx = np.gradient(v)
    relief = px * trip["relief"]
    nx, ny = -gx * relief, -gy * relief
    nz = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
    nx, ny = nx * nz, ny * nz
    lx, ly, lz = -0.42, -0.58, 0.70
    k = 1.0 / math.sqrt(lx * lx + ly * ly + lz * lz)
    lx, ly, lz = lx * k, ly * k, lz * k
    diffuse = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    hx, hy, hz = lx, ly, lz + 1.0
    k = 1.0 / math.sqrt(hx * hx + hy * hy + hz * hz)
    spec = np.clip((nx * hx + ny * hy + nz * hz) * k, 0.0, 1.0) ** 60.0

    # Colour: rainbow cycles with height, angle, radius, noise and surface tilt
    pa, pb, pc, pd = (np.array(trip[key], np.float32) for key in ("pa", "pb", "pc", "pd"))
    # Angular spin sits outside the c multiplier: integer spin keeps the seam invisible
    ang = trip["spin"] * th0 / TAU
    hue = (trip["radial"] * r0 + trip["drift"] * n3
           + trip["iri"] * 0.7 * (nx - ny) + trip["phase"])
    col = np.empty((px, px, 3), np.float32)
    for ch in range(3):
        t = chans[ch] * trip["bands"] + hue
        col[..., ch] = pa[ch] + pb[ch] * np.cos(TAU * (pc[ch] * t + pd[ch] + ang))
    col = np.clip(col, 0.0, 1.0) ** 1.7   # deeper, more saturated colour

    # Voids: drop part of the height range into black
    if trip["void"] > 0:
        mval = 1.0 - v if trip["void_invert"] else v
        s = np.clip((mval - trip["void"] + 0.08) / 0.16, 0.0, 1.0)
        col *= (0.04 + 0.96 * s * s * (3 - 2 * s))[..., None]

    img = col * (0.5 + 0.7 * diffuse)[..., None] + spec[..., None] * 0.55

    # Neon contour lines in the complementary colour, constant pixel width
    if trip["lines"]:
        f = v * trip["lines"] + trip["phase"]
        dist = np.abs(f - np.round(f))
        width = np.sqrt(gx * gx + gy * gy) * trip["lines"] * 1.3 + 1e-4
        line = (np.clip(1.0 - dist / width, 0.0, 1.0) ** 1.5)[..., None]
        tn = (v * trip["bands"] + hue + 0.5)[..., None]
        neon = pa + pb * np.cos(TAU * (pc * tn + pd + ang[..., None]))
        img = img * (1.0 - 0.7 * line) + line * neon * 1.6

    # A light at the centre of the trip
    if trip["core"] > 0:
        halo = pa + pb * np.cos(TAU * (pc * trip["phase"] + pd))
        img += (np.exp(-(r0 / 0.05) ** 2) * trip["core"] * 1.2)[..., None]
        img += (np.exp(-(r0 / 0.25) ** 2) * trip["core"] * 0.3)[..., None] * halo

    # Bloom at two scales
    bright = np.clip(img - 0.75, 0.0, None)
    img = img + glow(bright, 4, 4) * 0.5 + glow(bright, 16, 4) * 0.6

    # Exposure curve and a saturation kick
    img = 1.0 - np.exp(-1.3 * np.clip(img, 0.0, None))
    luma = (img @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
    img = np.clip(luma + (img - luma) * trip["sat"], 0.0, 1.0).astype(np.float32)

    # Video-feedback echoes: shrunken, rotated ghosts glow in the dark parts
    if trip["echo"]:
        base = Image.fromarray((img * 255).astype(np.uint8))
        c = px / 2.0
        for k in (1, 2, 3):
            s = 1.0 + trip["echo_zoom"] * k
            phi = math.radians(trip["echo_turn"] * k)
            a_, b_ = s * math.cos(phi), -s * math.sin(phi)
            d_, e_ = s * math.sin(phi), s * math.cos(phi)
            data = (a_, b_, c - a_ * c - b_ * c, d_, e_, c - d_ * c - e_ * c)
            ghost = np.asarray(base.transform((px, px), Image.AFFINE, data, Image.BICUBIC),
                               np.float32) / 255.0
            fade = np.clip((1.0 / s - r0) * 5.0, 0.0, 1.0)[..., None]   # soft round edge, no square seams
            img = np.maximum(img, ghost * fade * (0.62 ** k))

    # Vignette and a whisper of grain
    img *= (1.0 - 0.45 * np.clip(r0 / 1.414, 0.0, 1.0) ** 2.5)[..., None]
    img += np.random.default_rng(trip["seed"] + 7).normal(0.0, 0.008, (px, px, 1)).astype(np.float32)
    return Image.fromarray((np.clip(img, 0.0, 1.0) * 255 + 0.5).astype(np.uint8))


# ----------------------------------------------------------------------
# Naming
# ----------------------------------------------------------------------
def name_work(seed):
    digest = hashlib.sha256(str(seed).encode()).digest()
    return f"{ADJECTIVES[digest[0] % len(ADJECTIVES)]} {NOUNS[digest[1] % len(NOUNS)]}"


# ----------------------------------------------------------------------
# Gallery page
# ----------------------------------------------------------------------
def build_page(current, works):
    strip = "".join(
        f'<a class="past" href="archive/{w["file"]}" '
        f'title="{w["title"]} - generation {w["generation"]:,}">'
        f'<img loading="lazy" src="archive/{w["thumb"]}" alt="{w["title"]}">'
        f'<span>{w["title"]}</span></a>'
        for w in works
    )
    strip_block = (
        f'<section class="series" aria-label="Earlier works">'
        f'<h2>Previous trips</h2><div class="strip">{strip}</div></section>'
        if works else ""
    )
    lens_text = LENS_BLURB.get(current["lens"], current["lens"])
    if current.get("fold"):
        lens_text += f' &times; {current["fold"]}-fold mirror'
    img = f"current.jpg?v={current['generation']}"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#06030c">
<meta http-equiv="refresh" content="21600">
<title>{current['title']} - Math Garden</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Syne:wght@500;800&family=Space+Mono&display=swap" rel="stylesheet">
<style>
  @property --a {{syntax:"<angle>"; inherits:false; initial-value:0deg}}
  *{{box-sizing:border-box}}
  body{{
    margin:0; min-height:100vh; background:#06030c; color:#ddd6ff; overflow-x:hidden;
    font-family:"Space Mono",ui-monospace,monospace; -webkit-font-smoothing:antialiased;
    padding:clamp(2rem,6vw,4.5rem) clamp(1rem,5vw,3rem) 4rem;
    display:flex; flex-direction:column; align-items:center;
  }}
  /* The artwork itself, blurred into the room's light */
  .aura{{
    position:fixed; inset:-25%; z-index:0; pointer-events:none;
    background:url("{img}") center/cover;
    filter:blur(90px) saturate(2) brightness(.5);
    animation:aura 36s ease-in-out infinite alternate;
  }}
  @keyframes aura{{to{{transform:rotate(30deg) scale(1.2); filter:blur(90px) saturate(2) brightness(.55) hue-rotate(140deg)}}}}
  main{{position:relative; z-index:1; width:100%; max-width:680px; text-align:center}}
  .eyebrow{{font-size:.66rem; letter-spacing:.5em; text-transform:uppercase; color:#fff9; margin:0 0 2.2rem}}

  /* Spinning rainbow portal */
  .portal{{
    position:relative; margin:0; padding:5px; border-radius:22px;
    background:conic-gradient(from var(--a),#ff00c8,#ffe600,#00ffa2,#00b3ff,#8a00ff,#ff00c8);
    animation:spin 7s linear infinite, rise 1.2s cubic-bezier(.16,.84,.34,1) both;
  }}
  .portal::before{{
    content:""; position:absolute; inset:-6px; border-radius:28px; z-index:-1;
    background:inherit; filter:blur(28px); opacity:.85;
  }}
  @keyframes spin{{to{{--a:360deg}}}}
  @keyframes rise{{from{{opacity:0; transform:scale(.94) rotate(-2deg)}}}}
  .plate{{display:block; width:100%; height:auto; border-radius:18px; background:#000}}
  .portal:hover .plate{{animation:trip 5s linear infinite}}
  @keyframes trip{{to{{filter:hue-rotate(360deg) saturate(1.3)}}}}

  h1{{
    font-family:Syne,system-ui,sans-serif; font-weight:800; line-height:1;
    font-size:clamp(2.4rem,9vw,4.2rem); letter-spacing:-.02em; margin:2.6rem 0 .6rem;
    background:linear-gradient(90deg,#ff00c8,#ffe600,#00ffa2,#00b3ff,#8a00ff,#ff00c8) 0 0/300% 100%;
    -webkit-background-clip:text; background-clip:text; color:transparent;
    animation:flow 9s linear infinite; filter:drop-shadow(0 0 18px #ff00c855);
  }}
  @keyframes flow{{to{{background-position:300% 0}}}}
  .sub{{margin:0 0 2rem; font-size:.78rem; color:#fffa; letter-spacing:.06em}}
  .specs{{display:flex; flex-wrap:wrap; gap:.55rem; justify-content:center; margin:0; padding:0; list-style:none}}
  .specs li{{
    padding:.5rem .85rem; border-radius:999px; font-size:.7rem;
    background:#ffffff0f; border:1px solid #ffffff26; backdrop-filter:blur(8px);
  }}
  .specs b{{font-weight:400; color:#fff8; text-transform:uppercase; letter-spacing:.14em; margin-right:.45rem}}

  .series{{margin-top:5rem; width:100%}}
  .series h2{{
    font-family:Syne,sans-serif; font-weight:500; font-size:.7rem; letter-spacing:.42em;
    text-transform:uppercase; color:#fff9; margin:0 0 1.4rem;
  }}
  .strip{{display:flex; gap:1rem; overflow-x:auto; padding:.5rem .25rem 1rem; scroll-snap-type:x mandatory}}
  .past{{flex:0 0 auto; width:120px; text-decoration:none; scroll-snap-align:start; transition:transform .4s}}
  .past img{{width:100%; height:auto; display:block; border-radius:12px; box-shadow:0 0 0 1px #ffffff26, 0 10px 24px -10px #000}}
  .past:hover,.past:focus-visible{{transform:translateY(-4px) rotate(-2deg)}}
  .past:hover img{{animation:trip 3s linear infinite}}
  .past:focus-visible{{outline:2px solid #00ffa2; outline-offset:6px; border-radius:12px}}
  .past span{{display:block; margin-top:.5rem; font-size:.66rem; color:#fffa}}
  footer{{margin-top:4rem; font-size:.6rem; letter-spacing:.24em; text-transform:uppercase; color:#fff6; line-height:2}}
  @media (prefers-reduced-motion:reduce){{
    *,.aura{{animation:none!important; transition:none!important}}
  }}
</style>
</head>
<body>
<div class="aura" aria-hidden="true"></div>
<main>
  <p class="eyebrow">Math Garden &middot; Psychedelic Wing</p>

  <figure class="portal">
    <img class="plate" src="{img}"
         alt="{current['title']}: a psychedelic {current['lens'].lower()} view of a reaction-diffusion culture"
         width="{RENDER_PX}" height="{RENDER_PX}">
  </figure>

  <h1>{current['title']}</h1>
  <p class="sub">Plate No. {current['run']} &middot; {current['date_long']}</p>
  <ul class="specs">
    <li><b>Lens</b>{lens_text}</li>
    <li><b>Palette</b>{current['palette']}</li>
    <li><b>Chemistry</b>{current['regime']}</li>
    <li><b>Generation</b>{current['generation']:,}</li>
    <li><b>Seed</b>{current['seed']}</li>
  </ul>

  {strip_block}

  <footer>
    The culture is never repainted &mdash; only seen differently<br>
    Last trip {current['date_stamp']}
  </footer>
</main>
</body>
</html>"""


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def already_ran_today():
    """True if a plate already exists for today's Chicago date, or it is before 2am.

    The workflow fires several times each night so a delayed or skipped run
    gets picked up later; this keeps it to one plate per day. FORCE=1 skips it.
    """
    if os.environ.get("FORCE") == "1":
        return False
    now = datetime.now(LOCAL_TZ)
    if now.hour < EARLIEST_LOCAL_HOUR:
        print(f"Too early ({now:%H:%M} local); waiting for a later run.")
        return True
    try:
        with open(MANIFEST_FILE) as f:
            stamp = json.load(f)[0]["date_stamp"]          # "YYYY-MM-DD HH:MM UTC"
        last = datetime.strptime(stamp, "%Y-%m-%d %H:%M UTC").replace(tzinfo=timezone.utc)
    except (OSError, ValueError, KeyError, IndexError):
        return False
    if last.astimezone(LOCAL_TZ).date() == now.date():
        print("Today's plate already exists; nothing to do.")
        return True
    return False


def main():
    if already_ran_today():
        return
    os.makedirs(ARCHIVE_DIR, exist_ok=True)

    # --- load or create state ---
    A = B = None
    generation = run = 0
    if os.path.exists(STATE_FILE):
        try:
            d = np.load(STATE_FILE)
            keys = set(d.files)
            if {"A", "B"} <= keys:
                a = d["A"].astype(np.float32)
                b = d["B"].astype(np.float32)
                if (a.shape == (SIZE, SIZE)
                        and np.isfinite(a).all() and np.isfinite(b).all()):
                    A, B = a, b
                    generation = int(d["generation"]) if "generation" in keys else 0
                    run = int(d["run"]) if "run" in keys else 0
        except (OSError, ValueError, KeyError):
            pass    # unreadable state; start fresh

    run += 1
    seed = int(os.environ.get("MATH_GARDEN_SEED") or int.from_bytes(os.urandom(4), "little"))
    rng = np.random.default_rng(seed)

    if A is None:
        A, B = fresh_medium(rng)

    # --- roll the dice: chemistry regime and the whole visual trip ---
    regime, base_feed, base_kill = REGIMES[int(rng.integers(len(REGIMES)))]
    feed, kill = parameter_field(base_feed, base_kill, rng)
    trip = design_trip(rng, seed)

    A, B = sow(A, B, rng, count=int(rng.integers(3, 12)))
    A, B = evolve(A, B, feed, kill, rng)
    generation += STEPS

    # --- save state (float16 keeps the repo light) ---
    np.savez_compressed(
        STATE_FILE,
        A=A.astype(np.float16), B=B.astype(np.float16),
        generation=generation, run=run,
    )

    # --- render ---
    plate = render(B, trip)
    plate.save(os.path.join(DOCS, "current.jpg"),
               quality=94, progressive=True, subsampling=0)

    archive_name = f"plate-{run:05d}.jpg"
    thumb_name = f"plate-{run:05d}-t.jpg"
    plate.resize((ARCHIVE_PX, ARCHIVE_PX), Image.LANCZOS).save(
        os.path.join(ARCHIVE_DIR, archive_name), quality=90, progressive=True
    )
    plate.resize((THUMB_PX, THUMB_PX), Image.LANCZOS).save(
        os.path.join(ARCHIVE_DIR, thumb_name), quality=82, optimize=True
    )

    now = datetime.now(timezone.utc)
    current = {
        "run": run,
        "generation": generation,
        "regime": regime,
        "feed": base_feed,
        "kill": base_kill,
        "lens": trip["lens"],
        "fold": trip["fold"],
        "palette": trip["palette"],
        "seed": seed,
        "title": name_work(seed),
        "file": archive_name,
        "thumb": thumb_name,
        "date_long": f"{now:%B} {now.day}, {now.year}",
        "date_stamp": now.strftime("%Y-%m-%d %H:%M UTC"),
    }

    # --- manifest ---
    works = []
    if os.path.exists(MANIFEST_FILE):
        try:
            with open(MANIFEST_FILE) as f:
                works = json.load(f)
        except (json.JSONDecodeError, OSError):
            works = []
    works.insert(0, current)

    for stale in works[MAX_ARCHIVE:]:
        for key in ("file", "thumb"):
            path = os.path.join(ARCHIVE_DIR, stale.get(key, ""))
            if os.path.isfile(path):
                os.remove(path)
    works = works[:MAX_ARCHIVE]

    with open(MANIFEST_FILE, "w") as f:
        json.dump(works, f, indent=1)
    with open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8") as f:
        f.write(build_page(current, works[1:]))

    print(f'Plate {run}: "{current["title"]}" - {trip["lens"]} / {trip["palette"]} / {regime} '
          f'- seed {seed} - generation {generation:,} - B mean {B.mean():.4f}')


if __name__ == "__main__":
    main()
