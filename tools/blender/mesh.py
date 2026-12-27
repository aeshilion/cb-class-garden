"""Leaves, stems, petals and stones as numpy arrays. Every shape is drawn for many instances at once."""
import numpy as np

TAU = 2 * np.pi
UP = np.array([0.0, 0.0, 1.0])


def lin(hexa):
    c = np.array([int(hexa[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def curve(t, *points):
    """Smooth curve through (month, value); the year is a circle."""
    pts = sorted(((p[0] % 12, p[1]) for p in points), key=lambda p: p[0])
    pts = [(pts[-1][0] - 12, pts[-1][1])] + pts + [(pts[0][0] + 12, pts[0][1])]
    t = np.asarray(t, float) % 12
    xs, ys = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float)
    i = np.clip(np.searchsorted(xs, t, side="right") - 1, 0, len(xs) - 2)
    k = np.clip((t - xs[i]) / np.maximum(xs[i + 1] - xs[i], 1e-9), 0, 1)
    k = k * k * (3 - 2 * k)
    return ys[i] + (ys[i + 1] - ys[i]) * k


def ramp(x, a, b):
    k = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return k * k * (3 - 2 * k)


def mix(a, b, k):
    k = np.asarray(k, float)
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a + (b - a) * (k[..., None] if k.ndim else k)


def vary(rng, colour, n, hue=0.06, light=0.14):
    c = np.broadcast_to(colour, (n, 3)) * (1 + rng.normal(0, light, (n, 1))) * (1 + rng.normal(0, hue, (n, 3)))
    return np.clip(c, 0, 1)


def noise(p, seed=0):
    """Value noise in three dimensions, about -1 to 1."""
    p = np.asarray(p, float)
    i = np.floor(p).astype(np.int64)
    f = p - i
    f = f * f * (3 - 2 * f)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = ((i[..., 0] + dx) * 374761393 + (i[..., 1] + dy) * 668265263 + (i[..., 2] + dz) * 1440670441 + seed * 1274126177) & 0xFFFFFFFF
                h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
                h = ((h ^ (h >> 16)) & 0xFFFFFF) / 0xFFFFFF
                w = (f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1]) * (f[..., 2] if dz else 1 - f[..., 2])
                out = out + h * w
    return out * 2 - 1


def fbm(p, octaves=4, seed=0):
    return sum(noise(np.asarray(p) * 2 ** o, seed + o) / 2 ** o for o in range(octaves))


class Bag:
    """Collects quads with one colour per corner point."""

    def __init__(self):
        self.v, self.f, self.c, self.n = [], [], [], 0

    def add(self, v, f, c):
        v = np.asarray(v, np.float32).reshape(-1, 3)
        if not len(v):
            return
        self.v.append(v)
        self.f.append(np.asarray(f, np.int64).reshape(-1, 4) + self.n)
        self.c.append(np.asarray(np.broadcast_to(c, v.shape), np.float32))
        self.n += len(v)

    def grid(self, pts, col, close=False):
        """pts (n, a, b, 3): n sheets of a by b points."""
        n, a, b, _ = pts.shape
        idx = np.arange(a * b).reshape(a, b)
        if close:
            idx = np.concatenate([idx, idx[:, :1]], 1)
        q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
        f = (q[None] + (np.arange(n) * a * b)[:, None, None]).reshape(-1, 4)
        self.add(pts, f, np.broadcast_to(col, pts.shape).reshape(-1, 3))

    def arrays(self):
        if not self.v:
            return np.zeros((0, 3), np.float32), np.zeros((0, 4), np.int64), np.zeros((0, 3), np.float32)
        return np.concatenate(self.v), np.concatenate(self.f), np.concatenate(self.c)


def arr(x, n):
    return np.broadcast_to(np.asarray(x, float), (n,))


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def frame(d):
    """Rotations whose third axis is d."""
    d = unit(np.asarray(d, float))
    ref = np.where(np.abs(d[..., 2:3]) > 0.95, np.array([1.0, 0, 0]), UP)
    x = unit(np.cross(ref, d))
    return np.stack([x, np.cross(d, x), d], -1)


# How wide a leaf is along its length.
def lance(u):
    return np.sin(np.pi * u ** 0.72) ** 0.9 + 0.03 * (1 - u)


def strap(u):
    return np.minimum(1, (1 - u) * 5) ** 0.6 * (0.75 + 0.25 * u)


def spoon(u):
    return np.clip(np.sin(np.pi * np.clip(u, 0, 1) ** 1.7), 0, 1) ** 0.7 + 0.1 * (1 - u)


def petal(u):
    return np.sqrt(np.clip(np.sin(np.pi * (0.06 + 0.9 * u ** 0.85)), 0, 1))


def fan(u):
    return np.clip(0.18 + 1.0 * u ** 0.75, 0, 1) * np.sqrt(np.clip(1 - np.clip((u - 0.72) / 0.28, 0, 1) ** 2.2, 0.02, 1))


def lobed(teeth):
    return lambda u: np.clip(np.sin(np.pi * np.clip(u, 0, 1) ** 0.8), 0, 1) ** 0.7 * (0.38 + 0.62 * np.abs(np.sin(np.pi * teeth * u))) + 0.04


def blades(bag, p, az, el, length, width, bend=0.0, fold=0.0, cup=0.0, twist=0.0, roll=0.0, prof=lance, c0=None, c1=None, rib=None, nu=6, nv=2, wave=0.0, rot=None, tip=1.0):
    """Leaves or petals: start at p, leave at azimuth az and elevation el, curve down by bend.
    c0 is the colour at the base, c1 at the tip, rib the factor along the middle."""
    p = np.asarray(p, float).reshape(-1, 3)
    n = len(p)
    if not n:
        return
    az, el, length, width, bend, fold, cup, twist, roll, wave = (arr(x, n)[:, None] for x in (az, el, length, width, bend, fold, cup, twist, roll, wave))
    u = np.linspace(0, 1, nu + 1)
    v = np.linspace(-1, 1, nv + 1)
    th = el - bend * u[None]
    mid = (th[:, 1:] + th[:, :-1]) / 2
    r = np.concatenate([np.zeros((n, 1)), np.cumsum(np.cos(mid), 1)], 1) * length / nu
    z = np.concatenate([np.zeros((n, 1)), np.cumsum(np.sin(mid), 1)], 1) * length / nu
    ca, sa = np.cos(az), np.sin(az)
    centre = np.stack([r * ca, r * sa, z], -1)
    side = np.stack([-sa * np.ones_like(th), ca * np.ones_like(th), np.zeros_like(th)], -1)
    norm = np.stack([-np.sin(th) * ca, -np.sin(th) * sa, np.cos(th)], -1)
    a = roll + twist * u[None]
    s2 = side * np.cos(a)[..., None] + norm * np.sin(a)[..., None]
    n2 = norm * np.cos(a)[..., None] - side * np.sin(a)[..., None]
    w = width * prof(u)[None] * 0.5
    off = w[..., None] * v
    lift = np.abs(off) * np.tan(fold)[..., None] + cup[..., None] * off * v + wave[..., None] * w[..., None] * np.sin(u[None, :, None] * 17 + v * 3 + az[..., None] * 9) * np.abs(v)
    pts = centre[:, :, None] + s2[:, :, None] * off[..., None] + n2[:, :, None] * lift[..., None]
    if rot is not None:
        pts = np.einsum("nij,nabj->nabi", np.broadcast_to(rot, (n, 3, 3)), pts)
    pts = pts + p[:, None, None]
    c0 = np.broadcast_to(c0, (n, 3))
    c1 = c0 if c1 is None else np.broadcast_to(c1, (n, 3))
    k = (u ** tip)[None, :, None, None]
    col = c0[:, None, None] * (1 - k) + c1[:, None, None] * k
    if rib is not None:
        col = col * (1 + (rib - 1) * (1 - np.abs(v)) ** 2)[None, None, :, None]
    bag.grid(pts, np.broadcast_to(np.clip(col, 0, 1), pts.shape))


def stalk(p, az, el, length, bend=0.0, k=8, wob=0.0, seed=0):
    """Curved stems as paths (n, k + 1, 3)."""
    p = np.asarray(p, float).reshape(-1, 3)
    n = len(p)
    az, el, length, bend = (arr(x, n)[:, None] for x in (az, el, length, bend))
    u = np.linspace(0, 1, k + 1)[None]
    th = el - bend * u
    mid = (th[:, 1:] + th[:, :-1]) / 2
    r = np.concatenate([np.zeros((n, 1)), np.cumsum(np.cos(mid), 1)], 1) * length / k
    z = np.concatenate([np.zeros((n, 1)), np.cumsum(np.sin(mid), 1)], 1) * length / k
    pts = np.stack([p[:, :1] + r * np.cos(az), p[:, 1:2] + r * np.sin(az), p[:, 2:] + z], -1)
    if wob:
        q = np.stack([np.arange(n)[:, None] * 7.3 + seed + 0 * z, u * 3 + 0 * z, 0 * z], -1)
        pts[..., 0] += noise(q, 1) * wob * u
        pts[..., 1] += noise(q, 2) * wob * u
    return pts


def dirs(pts):
    d = np.empty_like(pts)
    d[:, 1:-1] = pts[:, 2:] - pts[:, :-2]
    d[:, 0], d[:, -1] = pts[:, 1] - pts[:, 0], pts[:, -1] - pts[:, -2]
    return unit(d)


def along(pts, s):
    """Point and direction at the shares s (n, m) of the paths pts (n, k, 3)."""
    n, k, _ = pts.shape
    x = np.clip(s, 0, 1) * (k - 1)
    i = np.minimum(x.astype(int), k - 2)
    f = (x - i)[..., None]
    row = np.arange(n)[:, None]
    a, b = pts[row, i], pts[row, i + 1]
    return a + (b - a) * f, unit(b - a)


def tubes(bag, pts, r0, r1, c0, c1=None, m=5):
    n, k, _ = pts.shape
    if not n:
        return
    d = dirs(pts)
    ref = np.where(np.abs(d[:, 0, 2:3]) > 0.9, np.array([1.0, 0, 0]), UP)
    x = np.empty_like(pts)
    x[:, 0] = unit(np.cross(ref, d[:, 0]))
    for j in range(1, k):  # carry the ring along, so that it does not turn over
        x[:, j] = unit(x[:, j - 1] - d[:, j] * np.sum(x[:, j - 1] * d[:, j], -1, keepdims=True))
    y = np.cross(d, x)
    a = np.arange(m) / m * TAU
    u = np.linspace(0, 1, k)[None]
    r = arr(r0, n)[:, None] * (1 - u) + arr(r1, n)[:, None] * u
    ring = (x[:, :, None] * np.cos(a)[None, None, :, None] + y[:, :, None] * np.sin(a)[None, None, :, None]) * r[:, :, None, None]
    c0 = np.broadcast_to(c0, (n, 3))
    c1 = c0 if c1 is None else np.broadcast_to(c1, (n, 3))
    col = c0[:, None, None] * (1 - u[..., None, None]) + c1[:, None, None] * u[..., None, None]
    bag.grid(pts[:, :, None] + ring, np.broadcast_to(col, (n, k, m, 3)), close=True)


def discs(bag, p, d, radius, c0, c1, cup=0.12, seg=16, wave=0.1):
    p = np.asarray(p, float).reshape(-1, 3)
    n = len(p)
    if not n:
        return
    rot = frame(np.broadcast_to(d, (n, 3)))
    radius = arr(radius, n)
    a = np.arange(seg) / seg * TAU
    rr = np.array([0.02, 0.35, 0.7, 1.0])
    ph = np.arange(n)[:, None, None] * 1.7
    R = rr[None, :, None] * (1 + wave * np.sin(a * 5 + ph) * rr[None, :, None]) * np.ones((n, 1, 1))
    z = cup * rr[None, :, None] ** 2 * (1 + 0.8 * np.sin(a * 2 + ph)) * np.ones((n, 1, 1))
    loc = np.stack([R * np.cos(a), R * np.sin(a), z], -1) * radius[:, None, None, None]
    pts = np.einsum("nij,nabj->nabi", rot, loc) + p[:, None, None]
    k = (rr ** 0.8)[None, :, None, None]
    col = np.broadcast_to(c0, (n, 3))[:, None, None] * (1 - k) + np.broadcast_to(c1, (n, 3))[:, None, None] * k
    vein = 1 + 0.16 * (np.arange(seg) % 2 == 0)[None, None, :, None] * (1 - k)
    bag.grid(pts, np.broadcast_to(np.clip(col * vein, 0, 1), pts.shape), close=True)


def flower(bag, p, d, size, petals, el, colour, tipcolour=None, width=0.6, bend=0.2, cup=0.2, prof=petal, nu=4, nv=2, turn=0.0, jitter=0.12, rng=None, rib=None, start=0.0, wave=0.0, tip=1.0, fold=0.0):
    """One whorl of petals on each flower, facing d."""
    p = np.asarray(p, float).reshape(-1, 3)
    n = len(p)
    if not n:
        return
    rot = np.repeat(frame(np.broadcast_to(d, (n, 3))), petals, 0)
    size = np.repeat(arr(size, n), petals)
    el = np.repeat(arr(el, n), petals)
    az = np.tile(np.arange(petals) / petals * TAU, n) + np.repeat(np.arange(n) * 2.4, petals) + turn
    if rng is not None:
        az = az + rng.normal(0, jitter * 0.6, n * petals)
        el = el + rng.normal(0, jitter, n * petals)
        size = size * (1 + rng.normal(0, jitter * 0.5, n * petals))
    c0 = np.repeat(np.broadcast_to(colour, (n, 3)), petals, 0)
    c1 = c0 if tipcolour is None else np.repeat(np.broadcast_to(tipcolour, (n, 3)), petals, 0)
    base = np.repeat(p, petals, 0)
    if start:
        off = np.stack([np.cos(az), np.sin(az), 0 * az], -1) * (start * size)[:, None]
        base = base + np.einsum("nij,nj->ni", rot, off)
    blades(bag, base, az, el, size, size * width, np.repeat(arr(bend, n), petals), fold=fold, cup=cup, prof=prof, c0=c0, c1=c1, rib=rib, nu=nu, nv=nv, rot=rot, wave=wave, tip=tip)


def _ball(a=6, b=10):
    th = np.linspace(0.0, np.pi, a + 1)
    ph = np.arange(b) / b * TAU
    return np.stack([np.sin(th)[:, None] * np.cos(ph), np.sin(th)[:, None] * np.sin(ph), np.cos(th)[:, None] * np.ones(b)], -1)


def balls(bag, p, size, c0, c1=None, rot=None, a=6, b=10, rough=0.0, seed=0, shape=None):
    """Round things: size (n,) or (n, 3). shape(h) widens or narrows from bottom to top."""
    p = np.asarray(p, float).reshape(-1, 3)
    n = len(p)
    if not n:
        return
    size = np.asarray(size, float)
    size = np.broadcast_to(size[:, None] if size.ndim == 1 else size, (n, 3))
    t = np.broadcast_to(_ball(a, b), (n, a + 1, b, 3)).copy()
    h = (t[..., 2] + 1) / 2
    if shape is not None:
        t[..., :2] *= shape(h)[..., None]
    if rough:
        q = t * 1.7 + np.arange(n)[:, None, None, None] * 5.31
        t *= (1 + rough * noise(q, seed))[..., None]
    pts = t * size[:, None, None]
    if rot is not None:
        pts = np.einsum("nij,nabj->nabi", np.broadcast_to(rot, (n, 3, 3)), pts)
    c0 = np.broadcast_to(c0, (n, 3))
    c1 = c0 if c1 is None else np.broadcast_to(c1, (n, 3))
    col = c0[:, None, None] * (1 - h[..., None]) + c1[:, None, None] * h[..., None]
    bag.grid(pts + p[:, None, None], col, close=True)


def blocks(bag, p, size, colour, rough=0.05, k=9, seed=0):
    """Stones with worn edges."""
    n = len(p)
    g = np.linspace(-1, 1, k)
    x, y = np.meshgrid(g, g, indexing="ij")
    one = np.ones_like(x)
    for q in (np.stack(s, -1) for s in ((x, y, one), (y, x, -one), (one, x, y), (-one, y, x), (y, one, x), (x, -one, y))):
        q = q / (np.sum(np.abs(q) ** 9, -1, keepdims=True) ** (1 / 9))
        c = np.broadcast_to(q, (n, k, k, 3)) * size[:, None, None] * 0.5 + p[:, None, None]
        s = np.arange(n)[:, None, None, None] * 3.7
        c = c + q * fbm(c * 7 + s, 3, seed)[..., None] * rough * np.min(size, 1)[:, None, None, None]
        bag.grid(c, np.clip(colour[:, None, None] * (1 + 0.16 * fbm(c * 16 + s, 3, seed + 9)[..., None]), 0, 1))
