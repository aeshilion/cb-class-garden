"""The bearded iris in the ground: lifting, dividing and setting it (shot divide) and how deep it sits (shot depth).
Same block of soil, same gardener and same command line as scene.py; a picture is a function of its number.
run.sh rhizome.py --shot divide --out DIR --frames 0:48 [--size 1920x1080] [--samples 128] [--every 12]
The flowers above ground come from iris.py; IRIS names the folder it lies in (default: this one)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.environ.get("IRIS", HERE))
import bpy
import numpy as np
from mathutils import Matrix, Quaternion
from mesh import *
import films, gardener
from films import move, turn, lathe, carry, path
from plants import FRONT, ground

W, REAR, LOW = films.W, 0.36, films.LOW
A = np.array


# ---------------------------------------------------------------- parts that remember where they grew
class Part(Bag):
    """A bag whose points also keep their place on the plant, so that the grain stays on it when it is carried about."""

    def __init__(self):
        super().__init__()
        self.r = []

    def add(self, v, f, c, rest=None):
        v = np.asarray(v, np.float32).reshape(-1, 3)
        if len(v):
            super().add(v, f, c)
            self.r.append(np.array(v if rest is None else rest, np.float32).reshape(-1, 3))

    def sheet(self, pts, col, rest, close=True):
        """pts (a, b, 3): one sheet."""
        a, b, _ = pts.shape
        i = np.arange(a * b).reshape(a, b)
        if close:
            i = np.concatenate([i, i[:, :1]], 1)
        self.add(pts, np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4), np.broadcast_to(np.clip(col, 0, 1), pts.shape).reshape(-1, 3), np.broadcast_to(rest, pts.shape))

    def moved(self, R=np.eye(3), o=(0, 0, 0)):
        out = Part()
        out.v, out.f, out.c, out.r, out.n = [(v @ np.asarray(R).T + np.asarray(o)).astype(np.float32) for v in self.v], list(self.f), list(self.c), list(self.r), self.n
        return out

    def join(self, other):
        for v, f, c, r in zip(other.v, other.f, other.c, other.r):
            self.v.append(v); self.c.append(c); self.r.append(r)
        self.f += [f + self.n for f in other.f]
        self.n += other.n


def place(put, name, part, mat):
    ob = put(name, part, mat)
    if part.n:
        ob.data.attributes.new("Rest", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", np.concatenate(part.r).ravel())
    return ob


def living(name, rough, scale, tint=0.2, bump=0.0006, through=0.0, spec=0.3, sheen=0.0, detail=5, coat=0.0):
    """Colour of the points times a grain that is fixed to the plant."""
    m = bpy.data.materials.new(name)
    if not m.node_tree:
        m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    p, out = N["Principled BSDF"], N["Material Output"]
    col, rest = N.new("ShaderNodeAttribute"), N.new("ShaderNodeAttribute")
    col.attribute_name, rest.attribute_name = "Col", "Rest"
    mp = N.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = scale; L.new(rest.outputs["Vector"], mp.inputs["Vector"])
    n = N.new("ShaderNodeTexNoise"); n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = 1.0, detail
    L.new(mp.outputs[0], n.inputs["Vector"])
    f = N.new("ShaderNodeMapRange"); f.inputs["From Min"].default_value, f.inputs["From Max"].default_value = 0.3, 0.7
    f.inputs["To Min"].default_value, f.inputs["To Max"].default_value = 1 - tint, 1 + tint
    L.new(n.outputs["Fac"], f.inputs["Value"])
    mul = N.new("ShaderNodeVectorMath"); mul.operation = "SCALE"
    L.new(col.outputs["Color"], mul.inputs[0]); L.new(f.outputs["Result"], mul.inputs["Scale"])
    L.new(mul.outputs[0], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value, p.inputs["Specular IOR Level"].default_value = rough, spec
    p.inputs["Sheen Weight"].default_value, p.inputs["Coat Weight"].default_value = sheen, coat
    if bump:
        b = N.new("ShaderNodeBump"); b.inputs["Strength"].default_value, b.inputs["Distance"].default_value = 0.8, bump
        L.new(n.outputs["Fac"], b.inputs["Height"]); L.new(b.outputs["Normal"], p.inputs["Normal"])
    if through:
        tr, ms = N.new("ShaderNodeBsdfTranslucent"), N.new("ShaderNodeMixShader")
        L.new(mul.outputs[0], tr.inputs["Color"]); ms.inputs[0].default_value = through
        L.new(p.outputs[0], ms.inputs[1]); L.new(tr.outputs[0], ms.inputs[2]); L.new(ms.outputs[0], out.inputs["Surface"])
    return m


def spline(x, *pts):
    """Smooth, never overshooting curve through the points."""
    xs, ys = A([p[0] for p in pts], float), A([p[1] for p in pts], float)
    h, d = np.diff(xs), np.diff(ys) / np.diff(xs)
    m = np.concatenate([[d[0]], [0 if a * b <= 0 else 2 * a * b / (a + b) for a, b in zip(d[:-1], d[1:])], [d[-1]]])
    x = np.clip(np.asarray(x, float), xs[0], xs[-1])
    i = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, len(xs) - 2)
    t = (x - xs[i]) / h[i]
    return (2 * t**3 - 3 * t**2 + 1) * ys[i] + (t**3 - 2 * t**2 + t) * h[i] * m[i] + (-2 * t**3 + 3 * t**2) * ys[i + 1] + (t**3 - t**2) * h[i] * m[i + 1]


def curved(points, n):
    """Catmull-Rom line through the points, evenly spaced."""
    p = A(points, float)
    q = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    s = np.linspace(0, len(p) - 1, 40 * len(p)); i = np.minimum(s.astype(int), len(p) - 2); f = (s - i)[:, None]
    a, b, c, d = q[i], q[i + 1], q[i + 2], q[i + 3]
    l = 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f**2 + (3 * b - a - 3 * c + d) * f**3)
    g = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(l, axis=0), axis=1))])
    t = np.linspace(0, g[-1], n)
    return np.stack([np.interp(t, g, l[:, j]) for j in range(3)], -1), t


# ---------------------------------------------------------------- the rhizome
TAN, DARK, CREAM, GREY = lin("#b5966b"), lin("#6f5437"), lin("#f1e3c6"), lin("#8f877b")


def rhizome(points, radius, seed, old=0.0, cut=(True, False), year=0.045, tip=0.0, neck=0.0):
    """A thick creeping stem: a bulge for each year, a ring where each leaf sat. radius: (share, metres) points.
    cut: which ends are cut flat and cream; the others are round. tip: green breath at the young end."""
    rng = np.random.default_rng(seed)
    total = curved(points, 9)[1][-1]
    n, m = int(total / 0.00055), 88
    line, s = curved(points, n)
    t = unit(np.gradient(line, axis=0))
    side = unit(np.cross(t, UP)); up = np.cross(side, t)
    a = np.arange(m) / m * TAU
    u = s / total
    R = spline(u, *radius)
    for k in np.arange(year * rng.uniform(0.75, 0.95), total - 0.012, year):  # waists between the years
        R = R * (1 - 0.17 * np.exp(-((s - k * 1.0) / 0.0045) ** 2))
    round_ = np.ones(n)
    for end, flat in ((0, cut[0]), (1, cut[1])):
        d = s if end == 0 else total - s
        if not flat:
            round_ = round_ * np.sqrt(np.clip(1 - np.clip(1 - d / 0.011, 0, 1) ** 2, 0.0004, 1))
    S, AA = np.meshgrid(s, a, indexing="ij")
    ph = rng.uniform(0, 9)
    q = np.stack([S * 60, np.cos(AA) * 1.1 + ph, np.sin(AA) * 1.1], -1)
    way = S + 0.0016 * np.sin(AA + ph) + 0.0010 * noise(q * [0.8, 2, 2], seed)
    gap = 0.0056
    x = way / gap + 0.35 * noise(np.stack([way * 90, 0 * S + seed, 0 * S], -1), 4)
    g = x - np.floor(x)
    scar = np.exp(-(g / 0.16) ** 2) + np.exp(-((1 - g) / 0.07) ** 2)  # steep on one side, like roof tiles
    broken = np.clip(0.75 + 0.8 * noise(np.stack([np.floor(x) * 3.7, np.cos(AA) * 2, np.sin(AA) * 2], -1), 9), 0.15, 1.3)
    lump = fbm(q * [0.7, 1.4, 1.4], 3, seed + 2)
    r = R[:, None] * (1 + 0.075 * lump) + (0.00085 * scar * broken + 0.0003 * fbm(q * [5, 7, 7], 2, seed + 5)) * (1 - 0.55 * old)
    fur = 0
    if old:  # shrivelled along its length
        w = noise(np.stack([S * 34, np.cos(AA) * 4.2 + ph, np.sin(AA) * 4.2], -1), seed + 7)
        fur = np.exp(-(w / 0.20) ** 2)
        r = r - old * (0.0021 * fur + 0.0009 * np.abs(fbm(q * [2, 6, 6], 3, seed + 8)))
    r = r * round_[:, None]
    p = line[:, None] + side[:, None] * (np.cos(a) * 1.07)[None, :, None] * r[..., None] + up[:, None] * (np.sin(a) * 0.92)[None, :, None] * r[..., None]
    top = np.clip(0.5 + 0.6 * np.sin(AA), 0, 1)
    c = mix(DARK * 1.05, TAN, np.clip(0.30 + 0.62 * top + 0.28 * lump, 0, 1))
    c = mix(c, DARK * 0.62, np.clip(np.exp(-((g - 0.24) / 0.10) ** 2) * broken * 0.62, 0, 1))
    c = mix(c, lin("#d9bf90"), 0.5 * np.exp(-(g / 0.12) ** 2) * broken * top)
    if tip:
        c = mix(c, lin("#9fae6e"), tip * ramp(u, 0.55, 1.0)[:, None] * top * 0.75)
    if old or neck:
        fur = fur + 0.0 * S
        gr = mix(GREY * 0.62, GREY * 1.12, np.clip(0.35 + 0.5 * top + 0.35 * lump, 0, 1))
        gr = mix(gr, lin("#3f3830"), 0.75 * fur)
        c = mix(c, gr, old if old else np.clip(ramp(S + 0.010 * lump + 0.004 * np.sin(AA * 3), neck, 0.2 * neck), 0, 0.75))
    b = Part()
    rest = np.stack([S, np.cos(AA) * 0.016, np.sin(AA) * 0.016 + seed * 0.31], -1)
    b.sheet(p, c, rest)
    for end, flat in ((0, cut[0]), (1, cut[1])):
        if flat:
            j = 0 if end == 0 else -1
            k = np.linspace(1, 0, 14)[:, None, None]
            disc = line[j] + (p[j] - line[j])[None] * k + t[j] * (1 if end else -1) * 0.0008 * np.sin(np.linspace(0, np.pi / 2, 14))[:, None, None]
            tone = mix(CREAM, lin("#d9bf8e"), np.clip(np.exp(-((k[..., 0] - 0.70) / 0.05) ** 2) * 0.8 + ramp(k[..., 0], 0.93, 1.0), 0, 1) * np.ones((1, m)))
            spots = np.clip(fbm(np.stack([k[..., 0] * np.cos(a) * 9, k[..., 0] * np.sin(a) * 9, 0 * a + seed * np.ones((14, 1))], -1), 2, 3), 0, 1)
            b.sheet(disc, mix(tone, lin("#e0cb9c"), 0.6 * spots), np.stack([k[..., 0] * np.cos(a) * 0.016, k[..., 0] * np.sin(a) * 0.016, 0 * a + 5 + seed * np.ones((14, 1))], -1))
    b.line, b.radius, b.up = line, R, up
    return b


# ---------------------------------------------------------------- the fan of leaves
LEAVES = (  # foot, lean, length, width, bend, thickness at the foot
    (-0.0085, -22, 0.215, 0.027, -16, 0.0260), (0.0080, 19, 0.245, 0.028, 17, 0.0225), (-0.0060, -13.5, 0.300, 0.031, -11, 0.0190), (0.0055, 11.5, 0.325, 0.032, 12, 0.0158),
    (-0.0030, -6.0, 0.355, 0.033, -6, 0.0125), (0.0030, 4.5, 0.365, 0.032, 8, 0.0092), (0.0, -0.5, 0.30, 0.026, 2, 0.0060))


class Fan:
    """Sword leaves in one plane, each clasping the next. Local axes: x across, z up; the foot at the origin."""

    def __init__(self, seed, size=1.0, tint=0.0):
        rng = np.random.default_rng(seed)
        self.seed, self.leaf = seed, []
        for j, (p, le, L, w, be, T) in enumerate(LEAVES):
            self.leaf.append(dict(p=p, lean=np.radians(le + rng.normal(0, 1.3)), L=L * size * rng.uniform(0.93, 1.07), w=w * rng.uniform(0.94, 1.06), bend=np.radians(be * rng.uniform(0.6, 1.5)), T=T,
                                  sway=rng.normal(0, 0.030), id=seed * 7 + j, tone=1 + rng.normal(0, 0.05), dry=0.5 if j < 2 else 0.15))
        self.tint = tint

    def raw(self, l, u, a, stretch=0.0, down=0.0):
        """Points of one leaf at the shares u (any shape) and angles a round its flat section."""
        fine = np.linspace(0, 1, 240)
        th = l["lean"] + l["bend"] * fine**2.2
        L = l["L"] + stretch
        cp = np.concatenate([[0], np.cumsum(np.sin((th[1:] + th[:-1]) / 2))]) / 239 * L
        cq = np.concatenate([[0], np.cumsum(np.cos((th[1:] + th[:-1]) / 2))]) / 239 * L
        w = l["w"] * spline(fine, (0, 0.86), (0.25, 1.0), (0.55, 0.96), (0.78, 0.70), (0.92, 0.30), (1, 0.01))
        at = lambda y: np.interp(u, fine, y)
        h = u * L  # at the foot the leaves draw together and vanish in the sheath
        T = l["T"] * (1 - ramp(h, 0.0, 0.14)) * spline(h, (0, 0.50), (0.018, 0.90), (0.030, 1)) + 0.0026 * (1 - 0.65 * u)
        v = np.cos(a)
        half = at(w) / 2 * v * spline(h, (0, 0.40), (0.020, 0.74), (0.050, 1))
        thk = T / 2 * np.sin(a)
        ang = at(th)
        ripple = 0.0012 * np.sin(u * 9 + l["id"]) * ramp(u, 0.2, 0.5)
        return np.stack([l["p"] * spline(h, (0, 0.25), (0.045, 1)) + at(cp) + np.cos(ang) * half, thk + l["sway"] * u**2 + ripple, at(cq) - np.sin(ang) * half - 0.008 - down], -1), v

    def part(self, l, lo, hi, a, stretch, down, n):
        """lo, hi: shares per angle."""
        s = np.linspace(0, 1, n)[:, None]
        u = lo[None] * (1 - s) + hi[None] * s
        p, v = self.raw(l, u, np.broadcast_to(a, u.shape), stretch, down)
        L = l["L"] + stretch
        h = u * L
        pale = stretch * 0.75
        c = mix(lin("#e9e4c4"), lin("#a9bf98"), ramp(h - pale, 0.0, 0.035))
        c = mix(c, lin("#86a488"), ramp(h - pale, 0.02, 0.085))
        c = mix(c, lin("#7a9c7c"), ramp(u, 0.45, 0.8))
        c = mix(c, lin("#a8bcae"), 0.35 * np.clip(noise(np.stack([h * 26, v * 0.8 + l["id"], 0 * u], -1), 3) + 0.2, 0, 1))
        c = mix(c, lin("#5f8464"), 0.42 * np.abs(v) ** 9)
        c = mix(c, lin("#b49a63"), ramp(u + 0.012 * noise(np.stack([v * 5, u * 30, 0 * u + l["id"]], -1), 6), 1 - 0.05 * l["dry"], 1.0))
        rest = np.stack([v * l["w"] / 2, h, 0 * u + l["id"] * 0.37 + 0.2 * (np.sin(a) > 0)], -1)
        return p, c * l["tone"], rest

    def draw(self, cut=None, stretch=0.0, down=0.0, n=64, m=28):
        """Returns the leaves as (below the cut, above the cut) parts; cut is the height of the cut above the foot."""
        a = np.arange(m) / m * TAU
        out = []
        for l in self.leaf:
            one, zero = np.ones(m), np.zeros(m)
            low, high = Part(), Part()
            c = one
            if cut is not None:
                f = np.linspace(0, 1, 300)[:, None] * np.ones((1, m))
                z = self.raw(l, f, np.broadcast_to(a, f.shape), stretch, down)[0][..., 2]
                hit = z > cut + 0.10 * (self.raw(l, f, np.broadcast_to(a, f.shape), stretch, down)[0][..., 0])
                i = np.where(hit.any(0), np.argmax(hit, 0), 299)
                c = np.clip(i / 299, 0.01, 1)
            for part, lo, hi, k in ((low, zero, c, n if cut is None else n // 2), (high, c, one, n // 2)):
                if (hi - lo).max() < 1e-6:
                    continue
                p, col, rest = self.part(l, lo, hi, a, stretch, down, k)
                part.sheet(p, col, rest)
                if cut is not None:  # the cut itself: a pale line
                    e = p[-1] if part is low else p[0]
                    o = np.roll(e[::-1], 1, 0)
                    part.sheet(np.stack([e, (e + o) / 2]), lin("#c9d8b4"), rest[:2])
            out.append((low, high))
        out[0][0].join(self.sheath())
        return out

    def sheath(self, n=44, m=64):
        """The closed pale foot: the leaf bases wrapped round each other and round the young end of the stem."""
        z = np.linspace(-0.015, 0.034, n)[:, None]
        a = np.arange(m) / m * TAU
        x = spline(z, (-0.015, 0.003), (-0.012, 0.0105), (-0.004, 0.0158), (0.004, 0.0156), (0.012, 0.0150), (0.022, 0.0125), (0.034, 0.005))
        y = spline(z, (-0.015, 0.003), (-0.012, 0.0095), (-0.004, 0.0150), (0.004, 0.0142), (0.012, 0.0116), (0.022, 0.0070), (0.034, 0.002))
        rib_ = 1 + 0.012 * np.sin(a * 17 + self.seed) + 0.010 * np.sin(a * 31 + z * 40)
        # two old leaf bases show as low edges that run round slantwise
        c = mix(lin("#c3a673"), lin("#e9e4c4"), ramp(z + 0.002 * np.sin(a * 2 + self.seed), -0.008, 0.009))
        for k, (h, t) in enumerate(((0.001, 0.0045), (0.010, 0.0060))):
            d = z - h - t * np.cos(a - 1.2 - 2.6 * k)
            rib_ = rib_ + 0.018 * (1 - ramp(d, -0.0006, 0.0010))
            c = mix(c, lin("#b39a6a"), 0.55 * np.exp(-((d - 0.0008) / 0.0011) ** 2))
        c = mix(c, lin("#a9bf98"), ramp(z, 0.002, 0.030))
        b = Part()
        p = np.stack([x * rib_ * np.cos(a), y * rib_ * np.sin(a), z * np.ones(m)], -1)
        b.sheet(p, c, np.stack([np.cos(a) * 0.014 * np.ones((n, 1)), z * np.ones(m), np.sin(a) * 0.014 + self.seed * np.ones((n, 1))], -1))
        return b


# ---------------------------------------------------------------- roots
class Roots:
    """Roots as chains of directions: they can hang, or lie down a hill, and never change their length."""

    def __init__(self, feet, seed, length=(0.15, 0.19), k=44):
        rng = np.random.default_rng(seed)
        self.feet = A(feet, float); n = self.n = len(self.feet)
        self.k, self.s = k, (np.arange(k) + 0.5) / k
        self.len = rng.uniform(*length, n)
        self.thick = rng.uniform(0.0011, 0.00155, n)
        self.wob = rng.uniform(0, 9, (n, 3))
        self.out = unit(np.stack([rng.normal(0, 0.45, n), rng.normal(0, 0.55, n), np.full(n, -1.0)], -1))
        self.tone = vary(rng, lin("#d8c69c"), n, 0.03, 0.10)
        self.seed = seed
        self.side = rng.uniform(0.12, 0.93, (n, 7)); self.sidelen = rng.uniform(0.008, 0.022, (n, 7)); self.sidedir = rng.normal(0, 1, (n, 7, 3))

    def wiggle(self, amp):
        s = self.s[None, :, None]
        w = self.wob[:, None]
        return amp * (np.sin(s * 11 + w * 3.1) + 0.7 * np.sin(s * 23 + w * 5.3))

    def hang(self, R):
        s = self.s[None, :, None]
        d = (self.out @ np.asarray(R).T)[:, None]
        g = ramp(s, 0.0, 0.75) * 0.85
        return unit(d * (1 - g) + A([0, 0, -1.0]) * g + self.wiggle(0.17))

    def lines(self, R, o, dirs_):
        p = self.feet @ np.asarray(R).T + np.asarray(o)
        step = dirs_ * (self.len / self.k)[:, None, None]
        return np.concatenate([p[:, None], p[:, None] + np.cumsum(step, 1)], 1)

    def draw(self, b, line, lo=0.0, hi=1.0, seedy=0.0):
        """Between the shares lo and hi of their length, with the fine side roots."""
        n, k = self.n, 40
        q, d = along(line, (np.linspace(lo, hi, k)[None] * np.ones((n, 1))))
        m = 8
        u = lo + (hi - lo) * np.linspace(0, 1, k)[None]
        r = self.thick[:, None] * (1 - 0.62 * u**1.3) * (1 + 0.10 * np.sin(u * 60 + self.wob[:, :1]))
        self.tube(b, q, r, self.tone, m)
        sq, sd = along(line, self.side)
        ok = (self.side > lo) & (self.side < hi)
        if ok.any():
            f, t = sq[ok], unit(self.sidedir[ok] - np.sum(self.sidedir[ok] * sd[ok], -1, keepdims=True) * sd[ok] + sd[ok] * 0.7)
            e = np.linspace(0, 1, 6)[None, :, None]
            g = f[:, None] + (t[:, None] * e + A([0, 0, -0.5]) * e**2) * self.sidelen[ok][:, None, None]
            self.tube(b, g, 0.00042 * (1 - 0.6 * e[..., 0]) * np.ones((len(f), 1)), np.repeat(self.tone, 7, 0).reshape(n, 7, 3)[ok], 5)

    def tube(self, b, pts, r, tone, m):
        n, k, _ = pts.shape
        d = dirs(pts)
        ref = np.where(np.abs(d[:, 0, 2:3]) > 0.9, A([1.0, 0, 0]), UP)
        x = np.empty_like(pts); x[:, 0] = unit(np.cross(ref, d[:, 0]))
        for j in range(1, k):
            x[:, j] = unit(x[:, j - 1] - d[:, j] * np.sum(x[:, j - 1] * d[:, j], -1, keepdims=True))
        y = np.cross(d, x); a = np.arange(m) / m * TAU
        ring = (x[:, :, None] * np.cos(a)[None, None, :, None] + y[:, :, None] * np.sin(a)[None, None, :, None]) * r[:, :, None, None]
        v = pts[:, :, None] + ring
        i = np.arange(k * m).reshape(k, m); i = np.concatenate([i, i[:, :1]], 1)
        f = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
        f = (f[None] + (np.arange(n) * k * m)[:, None, None]).reshape(-1, 4)
        shade = np.linspace(1.0, 0.86, k)[None, :, None, None]
        u = np.linspace(0, 1, k)[None, :, None] * np.ones((n, 1, m))
        rest = np.stack([u * 0.15, np.arange(n)[:, None, None] * 0.03 + 0 * u, a[None, None] * 0.0015 + 0 * u], -1)
        b.add(v, f, (tone[:, None, None] * shade * np.ones((1, 1, m, 1))).reshape(-1, 3), rest.reshape(-1, 3))


# ---------------------------------------------------------------- the soil
class Bed:
    """The block of soil with a hole at x = hx, a small hill in it and a heap of loose soil. Finer where the camera comes close."""

    def __init__(self, hx, heap=(-0.66, -0.44), bare=(0.22, 0.20), wide=0.150, crumbs=2300, fine=9000, W=W, board=None):
        rng = np.random.default_rng(6)
        self.W, self.board = W, board
        self.hx, self.hy, self.wide, self.heap = hx, FRONT + 0.02, wide, heap
        dense = lambda lo, hi, a, b, d, e: np.unique(np.concatenate([np.arange(lo, a, d), np.arange(a, b, e), np.arange(b, hi, d), [hi]]).round(5))
        self.x = dense(-W, W, hx - 0.25, hx + 0.25, 0.0045, 0.0017)
        self.y = dense(FRONT, REAR, FRONT, FRONT + 0.20, 0.007, 0.0020)
        self.gx, self.gy = np.meshgrid(self.x, self.y, indexing="ij")
        self.rough = self.micro(self.gx, self.gy)
        self.fx = self.micro(self.x, np.full(len(self.x), FRONT))
        ys = np.linspace(FRONT, REAR, 160); self.ys = ys
        self.fl, self.fr = self.micro(np.full(160, -W), ys), self.micro(np.full(160, W), ys)
        n = crumbs
        xy = np.stack([rng.uniform(-W + 0.012, W - 0.012, n), rng.uniform(FRONT + 0.012, REAR - 0.012, n)], -1)
        size = 0.003 + 0.010 * rng.random(n) ** 3
        r, a = 0.30 * np.sqrt(rng.random(fine)), rng.uniform(0, TAU, fine)
        near = np.stack([hx + r * np.cos(a) * 0.95, FRONT + 0.004 + np.abs(r * np.sin(a)) * 0.95], -1)
        self.xy, self.size = np.concatenate([xy, near]), np.concatenate([size, 0.0012 + 0.0052 * rng.random(fine) ** 3.2])
        self.tone = vary(rng, lin("#574536"), n + fine, 0.05, 0.24)
        if board:
            under = (self.xy[:, 0] > board[0] - 0.006) & (self.xy[:, 0] < board[1] + 0.006) & (self.xy[:, 1] > board[2] - 0.006) & (self.xy[:, 1] < board[3] + 0.006)
            self.xy[under, 1] = REAR - 0.02 - 0.2 * (self.xy[under, 1] - board[2]) / DEEP
        self.crumbh = self.micro(self.xy[:, 0], self.xy[:, 1])
        self.flat = rng.uniform(0.65, 1.0, (n + fine, 2))
        n = 150
        d = rng.uniform(0.05, 0.4, n)
        self.stone = np.stack([rng.uniform(-W, W, n), np.full(n, FRONT + 0.003), -d], -1)
        self.stonesize = (0.005 + 0.020 * rng.random(n) ** 3) * (0.5 + 1.4 * d)
        self.stonetone = vary(rng, lin("#a89a86"), n, 0.04, 0.16)
        ok = (np.abs(self.stone[:, 0] - hx) > bare[0] + self.stonesize) | (d > bare[1] + self.stonesize)  # one mask for the whole film
        self.stone, self.stonesize, self.stonetone = self.stone[ok], self.stonesize[ok], self.stonetone[ok]
        n = 420
        r, a = np.sqrt(rng.random(n)) * 0.155, rng.uniform(0, TAU, n)
        self.lump = np.stack([heap[0] + r * np.cos(a), heap[1] + r * np.sin(a)], -1)
        self.lumpsize = 0.005 + 0.014 * rng.random(n) ** 2
        self.lumptone = mix(vary(rng, lin("#4b3c30"), n, 0.04, 0.2), lin("#725a45"), rng.random(n) * 0.5)

    @staticmethod
    def level(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        tilt = 0.05 * (y - FRONT) / 1.5
        return tilt + 0.42 * (ground(x, y) - tilt)

    @staticmethod
    def micro(x, y):
        q = np.stack([x, y, 0 * x], -1)
        return 0.0075 * fbm(q * 19, 3, 3) + 0.0032 * fbm(q * 70, 3, 13) + 0.0011 * np.abs(fbm(q * 230, 2, 23))

    def height(self, x, y, st, micro):
        x, y = np.asarray(x, float), np.asarray(y, float)
        g = self.level(x, y)
        dx, dy = x - self.hx, (y - self.hy) * 1.12
        edge = 0.014 * noise(np.stack([x * 17, y * 17, 0 * x], -1), 9)
        r = np.hypot(dx, dy) + edge
        hole = st["hole"] * ramp(self.wide + 0.035 - r, 0, 0.075)
        rr = np.hypot(dx / 1.18, dy) + 0.4 * edge
        hill = st["hill"] * ramp(0.118 - rr, 0, 0.098)
        h = np.hypot(x - self.heap[0], (y - self.heap[1]) * 1.05)
        pile = st["heap"] * 0.115 * np.exp(-(h / 0.115) ** 2 * 1.1) * (1 + 0.25 * noise(np.stack([x * 30, y * 30, 0 * x], -1), 21))
        z = g + micro * st.get("rough", 1.0) - hole + hill + pile
        for d in st.get("dents", ()):  # (x, y, radius, depth): what lies on the soil sinks in a little
            z = z - d[3] * np.exp(-(np.hypot(x - d[0], y - d[1]) / d[2]) ** 2)
        if self.board:  # flat under the board
            x0, x1, y0, y1, bed = self.board
            out = np.hypot(np.maximum(np.maximum(x0 - x, x - x1), 0), np.maximum(np.maximum(y0 - y, y - y1), 0))
            z = z + (bed - z) * ramp(out, 0.030, 0.002)
        return z

    def draw(self, put, M, st):
        wet = st.get("wet", 0.0)

        def tone(q, z0, seed, face):
            d = z0 - q[..., 2] + 0.03 * noise(q * 6, 12)
            c = mix(lin("#4a3a2e"), lin("#6b5341"), ramp(d, 0.09, 0.21))
            c = mix(c, lin("#9b8060"), ramp(d, 0.21, 0.34))
            c = mix(c, lin("#b39a77"), ramp(d, 0.33, 0.42))
            if wet:
                near = np.exp(-(np.hypot(q[..., 0] - self.hx, (q[..., 1] - self.hy)) / 0.20) ** 4) * ramp(d, 0.03 + 0.13 * wet, 0.0)
                c = c * (1 - 0.48 * np.minimum(wet * 1.6, 1) * near)[..., None]
            return np.clip(c * (1 + 0.20 * fbm(q * 23, 2, seed) + 0.13 * noise(q * 160, seed + 5))[..., None], 0, 1)
        soil = Bag()
        z = self.height(self.gx, self.gy, st, self.rough)
        q = np.stack([self.gx, self.gy, z], -1)
        soil.grid(q[None], tone(q, np.minimum(self.level(self.gx, self.gy), z + 0.5), 8, False)[None])
        h = (np.linspace(0, 1, 150) ** 1.5)[None]
        for ax, ay, mi, inward in ((self.x, np.full(len(self.x), FRONT), self.fx, A([0, 1.0, 0])), (np.full(160, self.W), self.ys, self.fr, A([-1.0, 0, 0])), (np.full(160, -self.W), self.ys, self.fl, A([1.0, 0, 0]))):
            z = self.height(ax, ay, st, mi)[:, None] * (1 - h) + LOW * h
            q = np.stack([ax[:, None] + 0 * h, ay[:, None] + 0 * h, z], -1)
            q = q + inward * (np.abs(0.008 * fbm(q * 9, 3, 2) + 0.004 * fbm(q * 40, 2, 6) + 0.0016 * noise(q * 170, 7)) * np.minimum(1, h * 60))[..., None]
            soil.grid(q[None], tone(q, self.level(ax, ay)[:, None], 20, True)[None])
        put("face", soil, M["soil"])
        small = Bag()
        z = self.height(self.xy[:, 0], self.xy[:, 1], st, self.crumbh)
        near = np.exp(-(np.hypot(self.xy[:, 0] - self.hx, self.xy[:, 1] - self.hy) / 0.20) ** 4)
        balls(small, np.stack([self.xy[:, 0], self.xy[:, 1], z + self.size * 0.35], -1), np.stack([self.size, self.size * self.flat[:, 0], self.size * self.flat[:, 1]], -1), self.tone * (1 - 0.48 * min(wet * 1.6, 1) * near)[:, None], a=6, b=9, rough=0.55)
        balls(small, self.stone, np.stack([self.stonesize * 1.25, self.stonesize, self.stonesize * 0.8], -1), self.stonetone, a=10, b=16, rough=0.3)
        k = np.clip(st["heap"] * 1.6, 0, 1)
        if k > 0.02:
            z = self.height(self.lump[:, 0], self.lump[:, 1], st, 0 * self.lump[:, 0])
            s = self.lumpsize * k
            balls(small, np.stack([self.lump[:, 0], self.lump[:, 1], z], -1), np.stack([s, s, s * 0.8], -1), self.lumptone, a=6, b=9, rough=0.5)
        put("crumbs", small, M["soil"])


# ---------------------------------------------------------------- one piece: stem, fan and roots
class Piece:
    """Along x: the neck at -0.06, the fan at the other end. Origin on the axis in the middle."""

    def __init__(self, seed, size=1.0, bow=0.0, fan=0.0, length=0.118, roots=15, cut=True, fat=1.0, neck=None):
        rng = np.random.default_rng(seed + 100)
        h = length / 2
        self.neck = A([-h, -bow, 0.0])
        self.stem = rhizome([(-h, -bow, 0.0), (-h * 0.45, -bow * 0.2, 0.0005), (h * 0.3, bow * 0.15, 0.0), (h, 0, 0.004)], [(u, r * fat) for u, r in ((0, 0.0105), (0.10, 0.0125), (0.28, 0.0165), (0.62, 0.0178), (0.88, 0.0160), (1, 0.0125))], seed, cut=(cut, False), tip=1.0, neck=(0.0 if cut else 0.045) if neck is None else neck)
        self.fan, self.foot = Fan(seed, size), A([h - 0.017, 0, 0.007])
        self.turn = turn("z", fan)
        x = np.linspace(-h * 0.78, h * 0.86, roots) + rng.normal(0, 0.002, roots)
        i = np.clip(((x + h) / (2 * h) * (len(self.stem.line) - 1)).astype(int), 0, len(self.stem.line) - 1)
        c, r = self.stem.line[i], self.stem.radius[i]
        a = np.radians(np.where(np.arange(roots) % 2, 1, -1) * rng.uniform(8, 55, roots))
        self.a = a
        self.roots = Roots(c + np.stack([0 * a, np.sin(a) * r * 1.0, -np.cos(a) * r * 0.86], -1), seed)
        self.roots.out = unit(np.stack([rng.normal(0, 0.35, roots), np.sin(a) * 0.9, -np.cos(a)], -1))

    def solid(self, stretch=0.0, cut=None):
        """Stem and fan in place; also the cut-off tips, still in place."""
        green, tips = Part(), []
        for low, high in self.fan.draw(cut=cut, stretch=stretch):
            green.join(low.moved(self.turn, self.foot)); tips.append(high.moved(self.turn, self.foot))
        return self.stem, green, tips


def drape(piece, R, o, soil, st):
    """Directions of the roots when the piece sits on the hill: half of them run down in the cut, the others over the hill behind it."""
    ro = piece.roots
    rng = np.random.default_rng(ro.seed + 5)
    p = ro.feet @ R.T + o
    out = np.empty((ro.n, ro.k, 3))
    for i in range(ro.n):
        left = p[i, 0] < o[0] + 0.004 * (1 if i % 3 else -1)
        sg = -1 if left else 1
        q = p[i].copy(); step = ro.len[i] / ro.k
        front = np.sin(piece.a[i]) * R[1, 1] < 0 or not st["hill"]
        slope, bend = np.radians(rng.uniform(16, 62)), np.radians(rng.uniform(-6, 26))
        az = np.radians(rng.uniform(12, 62))
        for j in range(ro.k):
            s = ro.s[j]
            wig = 0.13 * np.sin(s * 13 + ro.wob[i, 0] * 3) + 0.09 * np.sin(s * 27 + ro.wob[i, 1] * 3)
            if front:
                e = slope + bend * s + wig - 0.5 * (1 - ramp(s, 0, 0.16))
                want = FRONT - 0.0030 - 0.0022 * (i % 3)
                d = A([sg * np.cos(e), np.clip((want - q[1]) / step, -0.8, 0.8) * 0.9, -np.sin(e)])
            else:
                h = A([sg * np.cos(az + wig), np.sin(az + wig)])
                n_ = q[:2] + h * step
                z = float(soil.height(n_[0], n_[1], st, 0.0)) + 0.002
                d = A([h[0] * step, h[1] * step, np.clip(z - q[2], -3 * step, 0.4 * step)])
            d = d / np.linalg.norm(d); out[i, j] = d; q = q + d * step
    for _ in range(3):
        out[:, 1:-1] = unit(out[:, :-2] + 2 * out[:, 1:-1] + out[:, 2:])
    return out


# ---------------------------------------------------------------- light and paper
def materials(M, scene):
    films.materials(M, scene.material)
    M["stem"] = living("stem", 0.62, (300, 300, 300), 0.22, 0.0009, spec=0.28)
    M["green"] = living("green", 0.46, (1100, 16, 40), 0.17, 0.0004, through=0.16, spec=0.38, sheen=0.25)
    M["root"] = living("root", 0.7, (500, 500, 700), 0.18, 0.0004, spec=0.2)
    M["stalk"] = living("stalk", 0.5, (900, 14, 900), 0.14, 0.0003, through=0.05, spec=0.3)
    M["board"] = living("board", 0.6, (9, 190, 60), 0.20, 0.0006, spec=0.25)
    M["soil"].node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.10


def air(M, scene, sun=(-0.62, -0.50, 0.78), power=4.2):
    """The light and the paper of the flower pictures; the same for both films."""
    sc = bpy.context.scene
    sc.view_settings.view_transform, sc.view_settings.look = "Khronos PBR Neutral", "None"
    bg = sc.world.node_tree.nodes["Background"]
    bg.inputs[0].default_value, bg.inputs[1].default_value = (*lin("#f1ebe2"), 1), 0.72
    m = M["backdrop"]; N, L = m.node_tree.nodes, m.node_tree.links
    p, g, mp, n, r = N["Principled BSDF"], *(N.new("ShaderNode" + k) for k in ("NewGeometry", "Mapping", "TexNoise", "ValToRGB"))
    mp.inputs["Rotation"].default_value, mp.inputs["Scale"].default_value = (0, 0.75, 0), (0.17, 0.02, 0.05)  # soft slanting bands, as in the flower pictures
    n.inputs["Detail"].default_value = 0
    r.color_ramp.elements[0].position, r.color_ramp.elements[1].position = 0.30, 0.72
    r.color_ramp.elements[0].color, r.color_ramp.elements[1].color = (*lin("#b0a596"), 1), (*lin("#bab0a1"), 1)
    L.new(g.outputs["Position"], mp.inputs[0]); L.new(mp.outputs[0], n.inputs[0]); L.new(n.outputs["Fac"], r.inputs[0]); L.new(r.outputs[0], p.inputs["Base Color"])
    so = bpy.data.objects["sun"]
    from mathutils import Vector
    so.rotation_euler = Vector(sun).to_track_quat("Z", "Y").to_euler()
    so.data.color, so.data.angle, so.data.energy = lin("#fff0d8"), np.radians(2.4), power


def stage(M, scene):
    films.REAR = REAR
    scene.backdrop(M)
    materials(M, scene)
    bpy.data.objects["backdrop"].location.z = LOW - scene.DEEP
    air(M, scene)
    bpy.context.scene.camera.data.clip_start = 0.01


# ---------------------------------------------------------------- the flowers of iris.py, in metres
class Flowers:
    """Every kind of flower is built once in centimetres; the heads on the stalks are linked copies."""
    KINDS = dict(a=dict(seed=4, spin=26), b=dict(seed=8, spin=-52), c=dict(seed=15, spin=78), half=dict(seed=6, open=0.42, spin=10), bud=dict(seed=5, open=0.0, spin=70))

    def __init__(self):
        import iris
        self.kind, self.head = {}, {}
        P = dict(iris.P, clay=0)
        M = iris.materials(P)
        for m in M.values():  # the grain was made for centimetres
            for n in m.node_tree.nodes:
                if n.type == "BUMP": n.inputs["Distance"].default_value *= 0.01
                if n.type == "TEX_NOISE": n.inputs["Scale"].default_value *= 100
        for name, over in self.KINDS.items():
            before = set(bpy.data.objects)
            iris.flower(dict(P, **over), M, name + ".")
            iris.spathes(M, name + ".", np.zeros(3), np.eye(3), 1.0, 11 + over["seed"], *((1.22, 2.35) if name == "bud" else ()))
            self.kind[name] = [o.data for o in bpy.data.objects if o not in before]
            for o in [o for o in bpy.data.objects if o not in before]:
                bpy.data.objects.remove(o)

    def set(self, key, kind, at, R, size):
        """Put the head called key there; at is where the stalk ends."""
        if key not in self.head:
            top = bpy.data.objects.new(key, None); bpy.context.scene.collection.objects.link(top)
            for me in self.kind[kind]:
                o = bpy.data.objects.new(key + me.name, me); o.parent = top; bpy.context.scene.collection.objects.link(o)
            self.head[key] = top
        top = self.head[key]
        s = max(size, 1e-4) * 0.01
        at = np.asarray(at) + R @ A([0, 0, 3.85]) * s
        top.matrix_world = Matrix([[*(R[i] * s), at[i]] for i in range(3)] + [[0, 0, 0, 1]])
        for o in top.children:
            o.hide_render = size < 0.03


def tip(d, spin=0.0):
    """The turn that lets the z axis look along d."""
    d = unit(A(d, float)); x = unit(np.cross([0, 1.0, 0], d)); y = np.cross(d, x)
    return np.stack([x, y, d], 1) @ turn("z", spin)


# ---------------------------------------------------------------- shot: depth
DEEPEST = 0.080
# foot of the stalk (which fan), height, leans, side head (share of the height, side, kind), kind, spin, first and last picture of its going, what is left
STALKS = (
    (0, 0.318, 0.035, (0.60, -1, "b"), "a", 0.1, (46, 95), 0.78), (1, 0.290, -0.060, (0.62, -1, "half"), "b", 0.5, (24, 74), 0), (2, 0.330, -0.018, (0.64, 1, "c"), "c", -0.3, (36, 90), 0),
    (3, 0.272, 0.085, (0.60, 1, "bud"), "b", -0.9, (4, 54), 0), (4, 0.300, -0.020, (0.60, -1, "a"), "c", 0.8, (12, 64), 0), (5, 0.312, 0.012, (0.55, -1, "bud"), "a", 1.0, (18, 70), 0),
    (1, 0.225, -0.115, (0.55, 1, "bud"), "a", 1.6, (0, 48), 0), (5, 0.255, 0.050, (0.60, 1, "half"), "b", 0.2, (8, 60), 0))


def depth_prepare(M, scene):
    stage(M, scene)
    c = dict(scene=scene, soil=Bed(0.0, heap=(-3, 0), bare=(0.36, 0.34), crumbs=3000, W=1.12), flowers=Flowers())
    y = FRONT + 0.006
    top = float(Bed.level(0.0, FRONT)) - 0.0100
    # the old piece in the middle and its offsets: (seed, size, length, foot of the neck, turn)
    c["old"] = rhizome([(-0.075, 0.004, 0.0), (-0.03, 0.0, 0.002), (0.02, 0, 0.0), (0.066, 0.002, 0.0)], [(0, 0.0125), (0.2, 0.0185), (0.6, 0.0205), (1, 0.0170)], 21, old=0.72, cut=(False, False))
    c["old"].at = A([0.0, y, top])
    young = []
    for seed, size, length, (nx, ny), yaw in ((31, 0.76, 0.120, (0.050, 0.002), -5), (32, 0.72, 0.110, (-0.052, 0.002), 185), (33, 0.80, 0.120, (0.012, 0.016), 74), (34, 0.68, 0.105, (0.085, 0.020), 38), (35, 0.70, 0.105, (-0.080, 0.020), 146), (36, 0.74, 0.105, (-0.030, 0.030), 98)):
        q = Piece(seed, size, bow=0.004, length=length, cut=False, fat=1.12, roots=16)
        q.R = turn("z", np.radians(yaw)); q.at = A([nx, y + ny, top + 0.001]) + q.R @ A([length / 2, 0, 0])
        q.turn = q.R.T @ turn("z", np.radians({31: 2, 32: -2, 33: 10, 34: -14, 35: 16, 36: -12}[seed]))  # the fans show their broad side
        if len(young) < 2:  # these two stand in the cut
            q.foot = q.foot + q.R.T @ A([0, -0.006, 0])
            for l in q.fan.leaf:
                l["sway"] = -0.6 * abs(l["sway"])
        young.append(q)
    c["young"] = young
    ro = Part()
    for q in young[:2]:
        q.roots.draw(ro, q.roots.lines(q.R, q.at, drape(q, q.R, q.at, c["soil"], dict(hole=0, hill=0, heap=0))))
    x = np.linspace(-0.055, 0.05, 11)
    own = Roots(np.stack([x, np.where(np.arange(11) % 2, -0.010, 0.006), 0 * x - 0.012], -1), 44)
    own.a = np.where(np.arange(11) % 2, -0.5, 0.4)
    import types
    holder = types.SimpleNamespace(roots=own, a=own.a)
    own.draw(ro, own.lines(np.eye(3), c["old"].at, drape(holder, np.eye(3), c["old"].at, c["soil"], dict(hole=0, hill=0, heap=0))))
    c["roots"] = ro
    return c


def depth_step(M, c, f):
    """0: the back of the rhizome lies free; 95: eight centimetres of soil above it."""
    put, soil = c["scene"].put, c["soil"]
    k = f / 95
    k = k * 0.8 + 0.2 * k * k * (3 - 2 * k)
    sink = DEEPEST * k
    low = A([0, 0, -sink])
    soil.draw(put, M, dict(hole=0, hill=0, heap=0))
    stem, green, stalk = Part(), Part(), Part()
    stem.join(c["old"].moved(np.eye(3), c["old"].at + low))
    feet = []
    for q in c["young"]:
        s, g, _ = q.solid(stretch=sink)
        stem.join(s.moved(q.R, q.at + low)); green.join(g.moved(q.R, q.at + low))
        feet.append(q.at + q.R @ q.foot + low)
    place(put, "stem", stem, M["stem"]); place(put, "green", green, M["green"]); place(put, "root", c["roots"].moved(np.eye(3), low), M["root"])
    for i, (fan, H, lean, side, kind, spin, (a, b), left) in enumerate(STALKS):
        x = float(np.clip((f - a) / (b - a), 0, 1)); ease = lambda t: 1 - float(np.clip(t, 0, 1)) ** 2 * (3 - 2 * float(np.clip(t, 0, 1)))
        # what there is of the stalk, the open flower, the bud: the flower closes first, the bud goes before the stalk sinks among the leaves
        g, bloom, bud = (1 - (1 - left) * (1 - ease(x)), 1.0, 0.0) if left else (ease((x - 0.20) / 0.80), ease(x / 0.36), ease((x - 0.22) / 0.30))
        foot = feet[fan] + A([0, 0.011, 0.02])
        size = g**0.75 * bloom
        h = H * g + sink
        path_, s = curved([foot, foot + A([lean * 0.10 * g, 0, h * 0.4]), foot + A([lean * 0.55 * g, 0.004 + 0.02 * (1 - g), h * 0.75]), foot + A([lean * g, 0.004 + 0.034 * (1 - g), h])], 60)
        if g > 0.03:
            r = (0.0052 - 0.0017 * np.linspace(0, 1, 60)) * (0.35 + 0.65 * g)
            rib(stalk, path_, r, i)
            j = int(side[0] * 59)
            up = path_[-1] - path_[-4]
            c["flowers"].set(f"h{i}", kind, path_[-1], tip(up + A([0, -0.10, 0]) * np.linalg.norm(up), spin), 0.79 * size)
            if not left: c["flowers"].set(f"k{i}", "bud", path_[-1], tip(up + A([0, -0.10, 0]) * np.linalg.norm(up), spin), 0.42 * bud * (1 - bloom))
            b0 = path_[j]
            d = A([side[1] * 0.062, -0.012, 0.055]) * g * (1 if left else 0.12 + 0.88 * bud)
            twig, _ = curved([b0, b0 + d * [0.45, 0.5, 0.35], b0 + d * [0.9, 1, 1.0], b0 + d * [1.05, 1.1, 1.35]], 30)
            rib(stalk, twig, np.linspace(0.0036, 0.0030, 30) * (0.35 + 0.65 * g), i + 9)
            c["flowers"].set(f"s{i}", side[2], twig[-1], tip(unit(twig[-1] - twig[-4]) + A([0, -0.12, 0]), spin + 2), 0.73 * (size if left or side[2] != "bud" else bud))
            if not left and side[2] != "bud": c["flowers"].set(f"t{i}", "bud", twig[-1], tip(unit(twig[-1] - twig[-4]) + A([0, -0.12, 0]), spin + 2), 0.40 * bud * (1 - bloom))
        else:
            c["flowers"].set(f"h{i}", kind, path_[-1], np.eye(3), 0); c["flowers"].set(f"s{i}", side[2], path_[-1], np.eye(3), 0)
            for key in (f"k{i}", f"t{i}"):
                if key in c["flowers"].head: c["flowers"].set(key, "bud", path_[-1], np.eye(3), 0)
    place(put, "stalk", stalk, M["stalk"])
    c["scene"].look(bpy.context.scene.camera, (0.06, -3.7, 0.46), (0.0, FRONT + 0.0, 0.230), 65)


def rib(b, line, r, seed):
    n, m = len(line), 20
    t = unit(np.gradient(line, axis=0)); x = unit(np.cross(t, [0, 1.0, 0])); y = np.cross(t, x)
    a = np.arange(m) / m * TAU
    p = line[:, None] + (x[:, None] * np.cos(a)[None, :, None] + y[:, None] * np.sin(a)[None, :, None]) * r[:, None, None]
    s = np.linspace(0, 1, n)[:, None] * np.ones((1, m))
    b.sheet(p, mix(lin("#7d9a74"), lin("#93ad8b"), s), np.stack([np.cos(a) * 0.005 + 0 * s, s * 0.5, np.sin(a) * 0.005 + 0 * s + seed], -1))



# ---------------------------------------------------------------- tools
STEEL, ASH = lin("#a9b1b4"), lin("#c9a26c")


def fork():
    """Digging fork: tines' tips at the origin, shaft upwards, the grip across x."""
    steel, wood = Bag(), Bag()
    for x in (-0.066, -0.022, 0.022, 0.066):
        z = np.linspace(0, 0.235, 12)
        tubes(steel, np.stack([0 * z + x * (0.94 + 0.06 * np.minimum(z / 0.2, 1)), 0.020 * np.sin(z / 0.235 * np.pi) - 0.004, z], -1)[None], 0.0022, 0.0060, STEEL, m=10)
    tubes(steel, A([[[-0.068, -0.004, 0.232], [0, -0.004, 0.240], [0.068, -0.004, 0.232]]]), 0.0075, 0.0075, STEEL, m=12)
    tubes(steel, A([[[0, -0.004, 0.235], [0, 0.0, 0.29], [0, 0.0, 0.36]]]), 0.0145, 0.0135, STEEL, m=14)
    tubes(wood, A([[[0, 0, 0.34], [0, 0, 0.5], [0, 0, 0.700]]]), 0.0135, 0.0125, ASH, m=14)
    tubes(wood, A([[[-0.058, 0, 0.705], [0, 0, 0.707], [0.058, 0, 0.705]]]), 0.0135, 0.0135, ASH * 0.85, m=14)
    balls(wood, A([[-0.058, 0, 0.705], [0.058, 0, 0.705]]), 0.0136, ASH * 0.85)
    return steel, wood


def knife():
    """Blade along +x from the origin, edge down; the haft along -x."""
    steel, wood = Bag(), Bag()
    u = np.linspace(0, 1, 30)
    low, high = -0.011 + 0.011 * np.clip((u - 0.72) / 0.28, 0, 1) ** 2 * 1.5, 0.011 - 0.0062 * np.clip((u - 0.55) / 0.45, 0, 1) ** 2
    t = 0.0012 * (1 - 0.6 * u)
    x = -0.004 + 0.142 * u
    ring = np.stack([np.stack([x, 0 * u, low], -1), np.stack([x, t, low * 0.2 + high * 0.8], -1), np.stack([x, 0 * u, high], -1), np.stack([x, -t, low * 0.2 + high * 0.8], -1)], 1)
    steel.grid(ring[None], STEEL * 1.12, close=True)
    x = np.linspace(-0.115, 0.0, 26)
    a = np.arange(18) / 18 * TAU
    r = 0.0120 * (1 + 0.10 * np.sin((x + 0.115) / 0.115 * np.pi * 2.0)) * np.sqrt(np.clip(1 - np.clip(1 - (x + 0.1155) / 0.012, 0, 1) ** 2, 0.02, 1))
    wood.grid(np.stack([x[:, None] + 0 * a, 0.80 * r[:, None] * np.cos(a), r[:, None] * np.sin(a) * 1.05], -1)[None], lin("#8a5a36"), close=True)
    return steel, wood


def board(cx, cy, w, d, h=0.018):
    """Three planks; top at z = 0."""
    b = Part()
    n = 3
    for i in range(n):
        y0, y1 = cy - d / 2 + d * i / n + 0.0012, cy - d / 2 + d * (i + 1) / n - 0.0012
        e = 0.0022
        prof = A([(y0, -h), (y0, -e), (y0 + e * 0.3, -e * 0.3), (y0 + e, 0), (y1 - e, 0), (y1 - e * 0.3, -e * 0.3), (y1, -e), (y1, -h)])
        x = cx + w / 2 * A([-1, -1, -0.996, 0.996, 1, 1]) + (i - 1) * 0.006
        k = A([0.0, 1, 1, 1, 1, 0.0])
        mid = A([(y0 + y1) / 2, -h / 2])
        p = np.stack([np.concatenate([np.full((8, 1), q), mid + (prof - mid) * s], 1) for q, s in zip(x, k)])
        b.sheet(p, lin(("#c7a477", "#bd9868", "#caa97e")[i]), p + [i * 3.1, 0, 0])
    return b


def stalk_scar(at, R, r=0.0072):
    b = Bag()
    lathe(b, [(0.0, 0.0010), (r * 0.55, 0.0008), (r * 0.8, 0.0018), (r, 0.0030), (r * 1.15, 0.0014), (r * 1.25, -0.002)], [lin("#a08f78"), lin("#8d7c66"), lin("#6f604e"), lin("#a3947f"), lin("#8b7f70"), lin("#7c7266")], at, R, m=28)
    v, f, c = b.arrays()
    p = Part(); p.add(v, f, c)
    return p


# ---------------------------------------------------------------- shot: divide
CUT = dict(lift=0, middle=150, piece=284, trim=384, hill=492, sun=588, water=744, end=864)
HX = -0.22                                  # the hole
TABLE = A([0.53, -0.545, 0.022])            # middle of the board, its top
WIDTH, DEEP = 0.66, 0.385
FAN_CUT, ROOT_CUT = 0.150, 0.68
FLAT = np.radians(-90)


def lying(ro, R, o, floor, spread=0.55):
    """Directions of roots that lie on something flat, away from the leaves."""
    rng = np.random.default_rng(ro.seed + 9)
    p = ro.feet @ R.T + o
    out = np.empty((ro.n, ro.k, 3))
    mid = p[:, 0].mean()
    for i in range(ro.n):
        az = (p[i, 0] - mid) / 0.05 * spread * 0.55 + rng.normal(0, 0.16)
        z, step = p[i, 2], ro.len[i] / ro.k
        rest = floor + 0.0014 + 0.0024 * (i % 3)
        for j in range(ro.k):
            s = ro.s[j]
            a = az + 0.16 * np.sin(s * 9 + ro.wob[i, 0] * 3) * ramp(s, 0, 0.4) + 0.10 * np.sin(s * 21 + ro.wob[i, 1] * 3)
            dz = np.clip((rest - z) / step, -0.75, 0.3) * min(1, 0.25 + s * 5)
            d = unit(A([np.sin(a), -np.cos(a), dz])); out[i, j] = d; z += d[2] * step
    for _ in range(3):
        out[:, 1:-1] = unit(out[:, :-2] + 2 * out[:, 1:-1] + out[:, 2:])
    return out


def divide_prepare(M, scene):
    stage(M, scene)
    soil = Bed(HX, heap=(-0.575, -0.46), bare=(0.24, 0.24), wide=0.150, W=0.90, fine=9500, board=(TABLE[0] - WIDTH / 2, TABLE[0] + WIDTH / 2, TABLE[1] - DEEP / 2, TABLE[1] + DEEP / 2, TABLE[2] - 0.019))
    base = float(Bed.level(HX, FRONT))
    c = dict(scene=scene, soil=soil, base=base, fork=fork(), knife=knife(), can=films.can(), G=gardener.materials(scene.material))
    c["board"] = board(TABLE[0], TABLE[1], WIDTH, DEEP).moved(np.eye(3), (0, 0, TABLE[2]))
    # the clump: a grey middle without leaves and two young ends
    old = rhizome([(-0.054, 0.003, 0.0), (-0.02, 0.0, 0.002), (0.02, 0, 0.0), (0.054, 0.002, 0.0)], [(0, 0.0125), (0.16, 0.0178), (0.5, 0.0200), (0.82, 0.0182), (1, 0.0125)], 21, old=0.72, cut=(True, True), year=0.040)
    old.join(stalk_scar(A([0.004, -0.0125, 0.0125]), turn("x", np.radians(46))))
    c["old"] = old
    c["oldroots"] = Roots(np.stack([np.linspace(-0.042, 0.042, 7), np.where(np.arange(7) % 2, -0.010, 0.004), 0 * np.arange(7) - 0.012], -1), 44, length=(0.09, 0.13))
    parts = {}
    for key, seed, size, length, nx, yaw in (("A", 31, 0.80, 0.112, 0.0525, -4), ("B", 32, 0.77, 0.106, -0.0525, 184)):
        q = Piece(seed, size, bow=0.003, length=length, fat=1.10, roots=16, neck=0.040)
        q.L = turn("z", np.radians(yaw)); q.off = A([nx, 0.002, 0.001]) + q.L @ A([length / 2, 0, 0])
        q.turn = q.L.T @ turn("z", np.radians(2 if key == "A" else -2))
        q.foot = q.foot + q.L.T @ A([0, -0.004, 0])
        q.roots.len *= 0.90
        for l in q.fan.leaf:
            l["sway"] = -0.35 * abs(l["sway"])
        q.stem_, q.low, q.high = Part(), Part(), Part()
        for lo, hi in q.fan.draw(cut=FAN_CUT):
            q.low.join(lo.moved(q.turn, q.foot)); q.high.join(hi.moved(q.turn, q.foot))
        parts[key] = q
    c.update(parts)
    c["start"] = A([HX, FRONT + 0.006, base - 0.0100])
    c["rest"] = A([0.485, -0.555, TABLE[2] + 0.0205])         # the clump on the board
    c["seat"] = A([HX - 0.012, FRONT + 0.006, base - 0.0092])  # the young piece in its place
    flat = dict(hole=0, hill=0, heap=0)
    lay = turn("x", FLAT)
    for q in parts.values():
        R0, o0 = q.L, c["start"] + q.off
        q.d0 = drape(q, R0, o0, soil, flat)
        q.d1 = lying(q.roots, lay @ q.L, c["rest"] + lay @ q.off, TABLE[2])
    import types
    own = c["oldroots"]; own.a = np.where(np.arange(7) % 2, -0.5, -0.3)
    own.d0 = drape(types.SimpleNamespace(roots=own, a=own.a), np.eye(3), c["start"], soil, flat)
    own.d1 = lying(own, lay, c["rest"], TABLE[2])
    q = parts["A"]
    q.d2 = drape(q, q.L, c["seat"], soil, dict(hole=0.10, hill=0.079, heap=0))
    rng = np.random.default_rng(77)
    c["fall"] = dict(t=rng.uniform(44, 132, 260), at=rng.normal(0, 1, (260, 3)), size=0.0014 + 0.0045 * rng.random(260) ** 2.5, tone=vary(rng, lin("#574536"), 260, 0.05, 0.22))
    c["push"] = dict(t=rng.random(420), a=rng.uniform(0, TAU, 420), r=rng.random(420), size=0.002 + 0.007 * rng.random(420) ** 2.2, tone=vary(rng, lin("#4b3c30"), 420, 0.05, 0.2), h=rng.uniform(0.4, 1.2, 420))
    return c


def blend(*pairs):
    s = sum(w * d for w, d in pairs)
    return unit(s)


def keys(f, *k):
    """Eased way through places: (picture, (x, y, z ...))."""
    return A([move(f, *((q[0], np.atleast_1d(q[1])[j]) for q in k)) for j in range(len(np.atleast_1d(k[0][1])))])


def divide_state(c, f):
    """Where everything is at picture f, without drawing it."""
    s = {}
    st, re, base = c["start"], c["rest"], c["base"]
    # the clump: levered, lifted, carried over and laid down
    s["roll"] = move(f, (36, 0), (62, 0.20), (74, 0.20), (96, 0))
    lever = move(f, (36, 0), (62, 1))
    s["o"] = keys(f, (36, st), (62, st + [0.006, 0, 0.040]), (76, st + [0.006, 0, 0.040]), (104, st + [0.02, 0.02, 0.235]), (112, st + [0.02, 0.02, 0.235]), (136, re + [-0.02, -0.02, 0.150]), (156, re))
    s["lay"] = move(f, (112, 0), (152, FLAT))
    R = turn("x", s["lay"]) @ turn("y", s["roll"])
    s["R"] = R
    # the fork: pushed in on the left, levered, pulled out and put into the ground at the back
    in_ = move(f, (6, 0.02), (30, 0.175), (74, 0.175))
    lean = move(f, (0, 0.20), (30, 0.20), (36, 0.20), (62, 0.66), (72, 0.60), (86, 0.35))
    p0 = A([HX - 0.215, FRONT + 0.090, base])                       # where it enters
    ax = A([-np.sin(lean), 0, np.cos(lean)])
    tip1 = p0 - ax * in_
    out = move(f, (74, 0), (90, 1)); go = move(f, (86, 0), (108, 1)); down = move(f, (106, 0), (116, 1))
    stand = A([-0.80, -0.20, base + 0.05])
    tip1 = tip1 + ax * 0.27 * out
    tip_ = tip1 * (1 - go) + stand * go + A([0, 0, 0.10 * np.sin(np.pi * go) - 0.19 * down])
    lean = lean * (1 - go) + 0.10 * go
    s["fork"] = (turn("y", -lean) @ turn("z", np.pi / 2 * (1 - go) + 0.25 * go), tip_)
    # cuts and pieces on the board
    lay = turn("x", FLAT)
    rA, rB = re + lay @ c["A"].off, re + lay @ c["B"].off
    s["cutA"], s["cutB"] = move(f, (188, 0), (206, 1)), move(f, (224, 0), (242, 1))
    a1, b1 = rA + [0.012, 0, 0], rB + [-0.012, 0, 0]
    aA, bB = rA + [-0.035, 0.0, 0], A([0.262, rB[1], rB[2]])   # apart on the board
    up = aA + [-0.095, -0.045, 0.088]
    seat = c["seat"]
    if f < 188:
        s["A"] = (R @ c["A"].L, s["o"] + R @ c["A"].off)
    else:
        o = keys(f, (188, rA), (206, a1), (298, a1), (316, aA), (322, aA), (342, up), (360, up), (380, aA), (600, aA), (618, aA + [-0.18, -0.02, 0.24]), (634, seat + [0.0, -0.004, 0.150]), (640, seat + [0.0, -0.004, 0.150]), (658, seat))
        l = move(f, (322, FLAT), (342, np.radians(-38)), (360, np.radians(-38)), (380, FLAT), (600, FLAT), (628, 0))
        y = move(f, (322, 0), (342, -0.32), (360, -0.32), (380, 0))
        s["A"] = (turn("z", y) @ turn("x", l) @ c["A"].L, o)
    if f < 224:
        s["B"] = (R @ c["B"].L, s["o"] + R @ c["B"].off)
    else:
        s["B"] = (lay @ c["B"].L, keys(f, (224, rB), (242, b1), (298, b1), (316, bB)))
    # the grey middle is taken out and laid on the soil between hole and board
    g = move(f, (262, 0), (282, 1))
    away = A([0.085, -0.62, float(Bed.level(0.085, -0.62)) + 0.021])
    mid = re * (1 - g) + away * g + A([0, -0.02, 0.16]) * np.sin(np.pi * g)
    s["old"] = ((turn("z", -1.25 * g) @ lay if f >= 206 else R), mid if f >= 206 else s["o"])
    s["og"] = g
    # roots: in the soil, hanging, lying, hanging, down the hill
    s["w"] = (move(f, (56, 1), (92, 0)), move(f, (128, 0), (158, 1)))
    s["wA"] = (move(f, (322, 0), (342, 1), (360, 1), (382, 0)), move(f, (600, 0), (622, 1)), move(f, (640, 0), (662, 1)))
    # the knife
    kn = c["knife"]
    ja, jb = re + [0.0535, 0, 0], re + [-0.0535, 0, 0]
    saw = lambda a, b, n: 0.014 * np.sin((f - a) / (b - a) * TAU * n) * np.clip(min(f - a, b - f) / 5, 0, 1) if a < f < b else 0.0
    side = A([0.795, -0.588, TABLE[2] + 0.0118])
    zt = TABLE[2] + 0.011
    blade = lambda p, z: A([p[0], p[1] + 0.070, z])
    fan_c = aA + turn("x", FLAT) @ (c["A"].L @ (c["A"].foot + [0, 0, FAN_CUT]))
    fy, ry = fan_c[1], aA[1] - 0.112
    k0, k1 = fan_c[0] + 0.080, aA[0] + 0.070
    D, L = -np.pi / 2, -np.pi                                    # the blade points at us, or to the left
    kx, ky, kz, kyaw, kroll = keys(f, (170, (*side, D, np.pi / 2)), (184, (*blade(ja, 0.14), D, 0)), (188, (*blade(ja, 0.085), D, 0)), (206, (*blade(ja, zt), D, 0)), (214, (*blade(ja, 0.13), D, 0)),
                                   (220, (*blade(jb, 0.13), D, 0)), (224, (*blade(jb, 0.085), D, 0)), (242, (*blade(jb, zt), D, 0)), (250, (*blade(jb, 0.16), D, 0)), (260, (0.68, -0.50, 0.24, D, 0.8)), (272, (*side, D, np.pi / 2)),
                                   (394, (*side, D, np.pi / 2)), (410, (k0, fy, 0.13, L, 0)), (416, (k0, fy, 0.075, L, 0)), (434, (k0, fy, zt, L, 0)), (442, (k0, fy + 0.030, zt, L, 0)), (450, (k0 + 0.04, fy - 0.10, 0.17, L, 0)), (456, (k1, ry, 0.13, L, 0)), (460, (k1, ry, 0.075, L, 0)), (476, (k1, ry, zt, L, 0)),
                                   (481, (k1 + 0.02, ry - 0.003, 0.12, L, 0)), (494, (*side, D, np.pi / 2)))
    Rk = turn("z", kyaw) @ turn("x", kroll)
    p = A([kx, ky, kz]) + Rk @ A([saw(188, 206, 2.5) + saw(224, 242, 2.5) + saw(416, 434, 2) + saw(460, 476, 2), 0, 0])
    s["knife"] = (Rk, p)
    s["fancut"], s["rootcut"] = move(f, (434, 0), (442, 1)), move(f, (476, 0), (484, 1))
    # the soil
    hole = move(f, (38, 0), (62, 0.030), (76, 0.030), (102, 0.072), (520, 0.072), (553, 0.100), (686, 0.100), (716, 0))
    s["hill"] = move(f, (558, 0), (582, 0.079), (686, 0.079), (716, 0))
    s["fill"] = move(f, (684, 0), (716, 1))
    s["soil"] = dict(hole=hole, hill=s["hill"], heap=move(f, (520, 0.12), (553, 0.75), (684, 0.75), (716, 0.32)), wet=move(f, (790, 0), (822, 1)),
                     dents=[(away[0], away[1], 0.045, 0.006 * g)])
    # watering can
    # up on his left, round the apron with the spout to the viewer, over the plant; down again in front of him
    w, back = move(f, (756, 0), (780, 1)), move(f, (824, 0), (843, 1))
    s["tilt"] = move(f, (775, 0), (787, 0.60), (816, 0.60), (826, 0))
    home = A([-0.52, -0.03, float(Bed.level(-0.52, -0.03)) + 0.002])
    over = A([HX - 0.355, FRONT + 0.345, base + 0.165])
    round_ = [home, home + [-0.34, 0.0, 0.10], A([-0.80, -0.36, base + 0.20]), over]
    at = sum(k * q for k, q in zip(((1 - w)**3, 3 * w * (1 - w)**2, 3 * w * w * (1 - w), w**3), round_))
    yaw = 2.9 + (1.75 - 2.9) * float(ramp(w, 0.22, 0.62)) + (2.45 - 1.75) * float(ramp(w, 0.62, 1.0))
    a = np.linspace(0, TAU, 24, endpoint=False); px, py = -0.62, -0.42
    down = A([px, py, float(np.mean(c["soil"].height(px + 0.085 * np.cos(a), py + 0.085 * np.sin(a), s["soil"], 0))) + 0.002])
    at = at * (1 - back) + down * back + A([0, 0, 0.04 * np.sin(np.pi * back)])
    s["can"] = (turn("z", yaw * (1 - back) + 1.85 * back) @ turn("y", -s["tilt"]), at)
    s["away"] = away
    return s


def divide_step(M, c, f):
    put, soil, base = c["scene"].put, c["soil"], c["base"]
    s = divide_state(c, f)
    soil.draw(put, M, s["soil"])
    stem, green, root = Part(), Part(), Part()
    lift0, lie0 = s["w"]
    # pieces
    for key in "AB":
        q = c[key]; R, o = s[key]
        stem.join(q.stem.moved(R, o)); green.join(q.low.moved(R, o))
        hang = q.roots.hang(R)
        if key == "B" or f < 322:
            d = blend((lift0, q.d0), ((1 - lift0) * (1 - lie0), hang), (lie0, q.d1))
        else:
            a, b, e = s["wA"]
            h = max(a, b)
            d = blend(((1 - h) * (1 - e), q.d1), (h * (1 - e), hang), (e, q.d2))
        line = q.roots.lines(R, o, d)
        if key == "B":
            green.join(q.high.moved(R, o)); q.roots.draw(root, line)
            continue
        # what is cut off stays where it fell
        k = s["fancut"]
        RT, oT = divide_state(c, 430)["A"] if f > 430 else (R, o)
        green.join(q.high.moved(RT, oT + A([0.004, 0.034, 0.0]) * k))
        q.roots.draw(root, line, 0.0, ROOT_CUT)
        k = s["rootcut"]
        if f > 470:
            line = q.roots.lines(RT, oT, q.d1)
        q.roots.draw(root, line + A([0, -0.012, 0.0]) * k, ROOT_CUT, 1.0)
    ro = c["oldroots"]; R, o = s["old"]
    stem.join(c["old"].moved(R, o))
    g = s["og"]; h = np.sin(np.pi * g) ** 0.5
    d = blend((lift0, ro.d0), ((1 - lift0) * (1 - lie0) + 1.2 * h * lie0, ro.hang(R)), (lie0 * (1 - h) + 1e-3, ro.d1 @ turn("z", -1.25 * g).T))
    ro.draw(root, ro.lines(R, o, d))
    place(put, "stem", stem, M["stem"]); place(put, "green", green, M["green"]); place(put, "root", root, M["root"]); place(put, "board", c["board"], M["board"])

    steel, wood, paint, drops, loose = (Bag() for _ in range(5))
    for (st, wd), (R, o) in ((c["fork"], s["fork"]), (c["knife"], s["knife"])):
        carry(steel, st, o, R); carry(wood, wd, o, R)
    body, mouth, dd = c["can"]
    Rc, oc = s["can"]
    carry(paint, body, oc, Rc)
    bow = oc + Rc @ A([0.080, 0, 0.196])
    if 780 < f < 834:
        rng = np.random.default_rng(31); n = 340; life = 13.0
        ph = (rng.random(n) + f / life) % 1; born = f - ph * life
        v = (Rc @ dd) * 0.22 + rng.normal(0, 0.05, (n, 3))
        q = Rc @ mouth + oc + rng.normal(0, 0.012, (n, 3)) + v * ph[:, None] + A([0, 0, -1.0]) * (0.52 * ph**2)[:, None]
        ok = (born > 783) & (born < 818) & (q[:, 2] > base + 0.004)
        if ok.any():
            balls(drops, q[ok], np.tile([0.0032, 0.0032, 0.0095], (ok.sum(), 1)), lin("#bfe0ee"), a=5, b=6)
    # crumbs that fall off the lifted clump
    e = c["fall"]; age = (f - e["t"]) / 24
    ok = (age > 0) & (age < 0.6)
    if ok.any():
        from_ = A([divide_state(c, t)["o"] for t in e["t"][ok]])
        q = from_ + e["at"][ok] * [0.085, 0.012, 0.03] + [0, 0, -0.04]
        q[:, 2] -= 4.9 * age[ok] ** 2 * 0.8
        lo = np.where(q[:, 0] > TABLE[0] - WIDTH / 2, TABLE[2], base - 0.05)
        k = q[:, 2] > lo
        if k.any():
            balls(loose, q[k], e["size"][ok][k], e["tone"][ok][k], a=5, b=8, rough=0.4)
    # soil under the hands: out of the hole, up the hill, back over the roots
    e = c["push"]
    for (t0, t1), way in (((520, 554), "out"), ((558, 583), "hill"), ((686, 716), "in")):
        k = np.clip(((f - t0) / (t1 - t0) - e["t"] * 0.72) / 0.28, 0, 1)
        ok = (k > 0.01) & (k < 0.99)
        if not ok.any():
            continue
        r, a = e["r"][:, None], e["a"]
        ring = np.stack([np.cos(a), np.abs(np.sin(a))], -1)
        if way == "out":
            p, q = A([HX, soil.hy + 0.02]) + ring * r * [0.10, 0.09], A(soil.heap) + np.stack([np.cos(a), np.sin(a)], -1) * r * 0.12
        elif way == "hill":
            p, q = A([HX, soil.hy]) + ring * (0.135 + 0.03 * r), A([HX, soil.hy]) + ring * r * 0.055
        else:
            b = np.pi / 2 + (a / TAU - 0.5) * 1.5                     # from behind, between the hands
            ring = np.stack([np.cos(b), np.sin(b)], -1)
            p, q = A([HX, soil.hy]) + ring * (0.17 + 0.09 * r), A([HX, soil.hy]) + ring * (0.06 + 0.09 * r)
        xy = p + (q - p) * k[:, None]
        z = soil.height(xy[:, 0], xy[:, 1], s["soil"], 0) + e["h"] * (0.10 if way == "out" else 0.030) * 4 * k * (1 - k) + e["size"] * 0.5
        balls(loose, np.concatenate([xy, z[:, None]], 1)[ok], e["size"][ok], e["tone"][ok], a=5, b=8, rough=0.45)
    for name, bag, mat in (("steel", steel, "steel"), ("wood", wood, "wood"), ("paint", paint, "paint"), ("drops", drops, "drop"), ("loose", loose, "soil")):
        put(name, bag, M[mat])
    hands(put, c, s, f, bow)
    divide_camera(c, f)


def kneel(left, right, upright=0.0):
    """As gardener.kneel, but he leans on until both hands really arrive: the shoulders are taken where gardener.gardener puts them."""
    l, r = left["at"], right["at"]
    m = (l + r) / 2
    sx = float(np.clip(m[0] * 0.42, -0.2, 0.2))
    low = float(np.clip((0.45 - m[2]) / 0.45, 0, 1)) * (1 - upright)
    neck = A([sx, -0.33 - 0.10 * low + 0.13 * upright, 0.74 - 0.075 * low + 0.055 * upright])
    twist = sx * 0.7

    def body(neck):
        pelvis = A([sx * 0.25, 0.02, 0.33]); span = neck - pelvis; n = np.linalg.norm(span)
        pelvis = neck - span / n * float(np.clip(n, 0.50, 0.60)); pelvis[2] = max(pelvis[2], 0.30)
        return pelvis
    for _ in range(40):
        for sg, h in ((-1, left), (1, right)):
            up = unit(neck - body(neck)); side = unit(A([np.cos(twist), np.sin(twist), 0.0])); side = unit(side - (side @ up) * up)
            front = np.cross(up, side); front = front if front[1] < 0 else -front
            d = h["at"] - h["along"] * 0.06 - (neck - up * 0.075 + side * sg * 0.165 - front * 0.008); n = np.linalg.norm(d)
            neck = neck + d / n * max(0.0, n - 0.531)
    d = unit(m - (neck + [0, -0.03, 0.13]) + [0, -0.12, 0])
    look = unit(A([np.clip(d[0], -0.3, 0.3) + 0.06, -1, -0.50])) * (1 - upright) + unit(A(gardener.VIEWER) - (neck + [0, -0.03, 0.13])) * upright
    return gardener.gardener(body(neck), neck, [left, right], [(-0.15, -0.32, 0.075), (0.15, -0.32, 0.075)], [(-0.13, 0.10, 0.07), (0.13, 0.10, 0.07)], unit(look), twist=twist)


def hands(put, c, s, f, bow):
    """The gardener. His body moves along the bed with the work (bx); by is a little further back at the board."""
    base = c["base"]
    bx = move(f, (92, -0.15), (150, 0.21), (388, 0.21), (404, 0.30), (490, 0.30), (520, -0.31), (584, -0.31), (606, 0.10), (614, 0.10), (642, -0.36), (720, -0.36), (752, -0.20))
    by = move(f, (92, 0.0), (146, 0.13), (388, 0.13), (404, 0.05), (490, 0.05), (520, -0.05), (584, -0.05), (606, 0.04), (614, 0.04), (642, -0.05), (736, -0.05), (756, 0.02))
    up = A([0, 0, 1.0])
    Rf, of = s["fork"]
    dee = lambda sg=0: of + Rf @ A([0, 0, 0.705]) + A([0, 0.028, 0.026])
    shaft = of + Rf @ A([0, 0, 0.44]) + A([0.004, 0.030, 0.004])
    clump = lambda x: s["o"] + s["R"] @ A([x, 0.030, 0.052])            # round the feet of the leaves, from behind
    Ra, oa = s["A"]; Rb, ob = s["B"]; Ro, oo = s["old"]
    A_ = lambda x, y, z: oa + Ra @ A([x, y, z])
    B_ = lambda x, y, z: ob + Rb @ A([x, y, z])
    Rk, ok_ = s["knife"]
    haft = ok_ + Rk @ A([-0.058, 0, 0.004]) + A([0, 0, 0.026])
    IN = lambda sg: (-sg * 1.0, -0.1, -0.15)
    FW = lambda sg: (-sg * 0.12, -0.75, -0.65)
    FLOOR = (0.0, -0.25, -1.0)
    KD = (-0.62, -0.72, -0.35)      # holding the knife that points at us
    KS = (-0.45, -0.85, -0.35)      # holding the knife that points to the left
    knee = lambda sg: A([bx + sg * 0.150, by - 0.285, 0.335])
    kd = (0.1, -1, -0.45)
    HOLD = (0.30, -0.62, -0.85)
    hy = c["soil"].hy
    # out of the hole to the left; up the hill from both sides; back over the roots; press
    pull = 0.5 - 0.5 * np.cos(np.clip((f - 516) / 38, 0, 1) * TAU * 2)
    scoop = lambda sg: A([HX - 0.02 + sg * 0.050 - 0.22 * pull, hy + 0.055 - 0.0 * pull, base - 0.035 + 0.120 * np.sin(np.pi * pull) + 0.075 * pull])
    r = move(f, (558, 0.150), (580, 0.075), (586, 0.070)); pat = 0.012 * np.sin((f - 558) * 0.6) * float(ramp(f, 558, 564) * ramp(f, 590, 583))
    cup = lambda sg: A([HX + sg * (r + 0.030), hy + 0.055, base - 0.045 + 0.055 * float(ramp(f, 558, 582)) + sg * pat])
    comb = move(f, (662, 0.0), (680, 1.0))
    tease = lambda sg: A([HX + sg * (0.062 + 0.075 * comb), hy + 0.050, base + 0.020 - 0.040 * comb])
    fl = s["fill"]
    shove = lambda sg: A([HX + sg * (0.250 - 0.105 * fl), hy + 0.072, base + 0.042 - 0.010 * fl + 0.010 * abs(np.sin((f - 686) * 0.42)) * float(ramp(f, 686, 690) * ramp(f, 716, 712))])
    press = move(f, (716, 0.0), (722, 1), (727, 0.4), (733, 1), (740, 0))
    firm = lambda sg: A([HX + sg * 0.142, hy + 0.055, base + 0.044 - 0.014 * press])
    endA, fanA = A_(-0.082, 0.026, 0.016), A_(0.046, 0.040, 0.080)
    topB = B_(0.036, -0.046, 0.090)
    left = path(f, (0, dee(), (0.35, -0.75, -0.45), (0.15, -0.5, -0.85), 0.9), (116, dee(), (0.35, -0.75, -0.45), (0.15, -0.5, -0.85), 0.9), (136, clump(-0.105), FW(-1), IN(-1), 0.6), (158, clump(-0.105), FW(-1), IN(-1), 0.6),
                (176, topB, FW(-1), FLOOR, 0.35), (248, topB, FW(-1), FLOOR, 0.35), (261, oo + A([-0.004, 0.030, 0.036]), FW(-1), FLOOR, 0.75), (282, oo + A([-0.004, 0.030, 0.036]), FW(-1), FLOOR, 0.75), (290, oo + A([0.02, 0.06, 0.14]), FW(-1), FLOOR, 0.4),
                (298, topB, FW(-1), FLOOR, 0.5), (317, topB, FW(-1), FLOOR, 0.5), (332, knee(-1), kd, FLOOR, 0.2), (388, knee(-1), kd, FLOOR, 0.2), (404, A_(-0.040, -0.034, 0.012), (0.35, -0.75, -0.55), FLOOR, 0.45), (442, A_(-0.040, -0.034, 0.012), (0.35, -0.75, -0.55), FLOOR, 0.45),
                (454, A_(0.034, -0.034, 0.075), (0.35, -0.75, -0.55), FLOOR, 0.35), (478, A_(0.034, -0.034, 0.075), (0.35, -0.75, -0.55), FLOOR, 0.35), (490, A([0.25, -0.40, 0.20]), FW(-1), FLOOR, 0.3),
                (512, scoop(-1), FW(-1), (-0.7, -0.1, -0.6), 0.35), (555, scoop(-1), FW(-1), (-0.7, -0.1, -0.6), 0.35), (563, cup(-1), FW(-1), (0.85, -0.1, -0.45), 0.25), (586, cup(-1), FW(-1), (0.85, -0.1, -0.45), 0.25),
                (600, endA, HOLD, IN(-1), 0.45), (658, endA, HOLD, IN(-1), 0.45), (666, tease(-1), FW(-1), (0.5, -0.2, -0.8), 0.45), (680, tease(-1), FW(-1), (0.5, -0.2, -0.8), 0.45), (688, shove(-1), FW(-1), (0.8, -0.2, -0.5), 0.3), (714, shove(-1), FW(-1), (0.8, -0.2, -0.5), 0.3),
                (720, firm(-1), FW(-1), FLOOR, 0.12), (735, firm(-1), FW(-1), FLOOR, 0.12), (756, bow + A([0, 0.02, 0.028]), FW(-1), FLOOR, 0.85), (842, bow + A([0, 0.02, 0.028]), FW(-1), FLOOR, 0.85), (856, knee(-1), kd, FLOOR, 0.2))
    right = path(f, (0, shaft, FW(1), IN(1), 0.95), (62, shaft, FW(1), IN(1), 0.95), (74, clump(0.105), FW(1), IN(1), 0.6), (158, clump(0.105), FW(1), IN(1), 0.6), (170, haft, KD, FLOOR, 0.9), (252, haft, KD, FLOOR, 0.9), (272, haft, KD, FLOOR, 0.9), (279, haft + A([-0.02, 0.05, 0.10]), FW(1), FLOOR, 0.4),
                 (294, fanA, FW(1), FLOOR, 0.6), (381, fanA, FW(1), FLOOR, 0.6), (387, haft + A([-0.02, 0.05, 0.10]), FW(1), FLOOR, 0.4), (395, haft, KD, FLOOR, 0.9), (408, haft, KS, FLOOR, 0.9), (481, haft, KS, FLOOR, 0.9), (494, haft, KD, FLOOR, 0.9), (503, A([0.42, -0.44, 0.21]), FW(1), FLOOR, 0.4),
                 (514, scoop(1), FW(1), (-0.7, -0.1, -0.6), 0.35), (555, scoop(1), FW(1), (-0.7, -0.1, -0.6), 0.35), (563, cup(1), FW(1), (-0.85, -0.1, -0.45), 0.25), (586, cup(1), FW(1), (-0.85, -0.1, -0.45), 0.25),
                 (600, fanA, FW(1), IN(1), 0.6), (661, fanA, FW(1), IN(1), 0.6), (669, A_(0.046, 0.042, 0.225), FW(1), IN(1), 0.5), (675, A_(0.135, 0.075, 0.150), FW(1), (-0.7, -0.3, -0.6), 0.4), (680, tease(1), FW(1), (-0.5, -0.2, -0.8), 0.45), (688, shove(1), FW(1), (-0.8, -0.2, -0.5), 0.3), (714, shove(1), FW(1), (-0.8, -0.2, -0.5), 0.3),
                 (720, firm(1), FW(1), FLOOR, 0.12), (735, firm(1), FW(1), FLOOR, 0.12), (752, knee(1), (-0.1, -1, -0.45), FLOOR, 0.2))
    off = A([bx, by, 0])
    for h in (left, right):
        h["at"] = h["at"] - off
    parts = kneel(left, right, upright=move(f, (838, 0), (858, 1)))
    gardener.place(put, c["G"], parts, off)


def divide_camera(c, f):
    """Wide for the lifting, down to the board, close to the hill, and back again. The work stays left of the words and above the strip."""
    k = lambda name, eye, target, wide, u, v: (*eye, *target, wide, u, v)
    wide = k("w", (0.30, -4.4, 1.25), (HX, -0.50, 0.30), 2.60, 700, 570)
    # at the board he looks a little to the right, so the paper behind the block fills the corner of the words
    bench = k("b", (-0.10, -2.60, 1.40), (0.53, -0.50, 0.02), 1.15, 560, 660)
    one = k("o", (-0.12, -2.55, 1.30), (0.50, -0.52, 0.04), 1.00, 500, 670)
    trim = k("t", (-0.15, -2.50, 1.35), (0.50, -0.53, 0.02), 0.86, 400, 670)
    hill = k("h", (-0.50, -3.20, 0.42), (HX, FRONT, 0.0), 1.15, 690, 700)
    carry = k("c", (-0.05, -3.40, 0.85), (HX, FRONT, 0.0), 1.95, 330, 720)
    near = k("n", (-0.46, -2.60, 0.165), (HX, FRONT, 0.0), 0.74, 560, 655)
    back = k("e", (-0.05, -4.2, 0.98), (HX, -0.60, 0.30), 2.60, 700, 580)
    q = keys(f, (108, wide), (166, bench), (284, bench), (312, one), (380, one), (404, trim), (496, trim), (526, hill), (580, hill), (603, carry), (616, carry), (654, near), (746, near), (786, back))
    if 496 < f < 530:  # from the board to the hill: first back and down, then across, so no soil runs behind the words
        way = ((496, 518), (496, 518), (496, 518), (500, 526), (504, 530), (504, 530), (496, 514), (502, 528), (496, 526))
        q = A([move(f, (t0, trim[j]), (t1, hill[j])) for j, (t0, t1) in enumerate(way)])
    eye, target, w, u, v = q[:3], q[3:6], q[6], q[7], q[8]
    cam = bpy.context.scene.camera
    c["scene"].look(cam, tuple(eye), tuple(target), 36 * np.linalg.norm(eye - target) / w)
    cam.data.shift_x, cam.data.shift_y = 0.5 - u / 1920, (v - 540) / 1920


films.SHOTS.update({"depth": (depth_prepare, depth_step), "divide": (divide_prepare, divide_step)})
if __name__ == "__main__":
    import scene  # runs its command line
