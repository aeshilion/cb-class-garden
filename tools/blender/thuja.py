"""Making room: an old thuja hedge comes out by hand and leaves the bare border.
Branches off, a tall trunk stays as a lever, trench, roots cut, rock it, tip the flat root plate out, fill the hole.
A picture is a function of its number, so a run can stop and go on at any time."""
import numpy as np
from mesh import *
import plants
from plants import FRONT, HALF, ground, at, lin
from films import move, turn, carry

XS = np.linspace(-2.04, 2.04, 7)
MID = 3
Y0 = FRONT + 0.27
TALL, LEVER, PLATE = 1.62, 0.86, 0.27
# Chapter starts in pictures; tools/build.mjs reads the same numbers from data/films.json.
CUT = dict(look=0, strip=48, trench=204, roots=324, rock=420, out=528, fill=624, rest=708, end=756)
SAWN = (0, 9, 18, 27, 36, 45, 55, 67, 79)  # when the saw comes to each root


def bough(rng, length):
    """One branch at the origin along +x: a stem and many flat, scaly sprays."""
    b, w = Bag(), Bag()
    path = stalk(np.zeros((1, 3)), 0, 0.42, length, -0.65, 10)
    tubes(w, path, 0.008, 0.002, lin("#7b553b"), lin("#6b6a3c"), 5)
    n = int(26 * length / 0.3)
    q, d = along(path, np.linspace(0.12, 1.0, n)[None])
    q = q[0]
    side = np.where(np.arange(n) % 2, 1.0, -1.0)
    az = side * rng.uniform(0.25, 1.0, n)
    el = rng.uniform(0.35, 1.15, n)
    ln = length * rng.uniform(0.30, 0.50, n) * np.linspace(1.1, 0.75, n)
    # A spray is a fern-like flat fan: one middle rib with short fingers left and right in one plane.
    fingers = 9
    rib = stalk(q, az, el, ln, 0.25, 5)
    s = np.linspace(0.08, 0.98, fingers)[None] * np.ones((n, 1))
    p, dd = along(rib, s)
    lean = np.where(np.arange(fingers) % 2, 1.0, -1.0)[None] * np.linspace(0.75, 0.2, fingers)[None]
    faz = np.repeat(az, fingers); fel = np.repeat(el, fingers) + (lean * np.ones((n, 1))).ravel()
    fl = np.repeat(ln, fingers) * np.tile(np.linspace(0.52, 0.3, fingers), n) * rng.uniform(0.8, 1.2, n * fingers)
    deep, tip = lin("#2f5230"), lin("#7fa050")
    c = mix(deep, lin("#456b38"), rng.random(n * fingers)[:, None] if False else np.repeat(rng.random(n), fingers))
    c1 = mix(c, tip, np.clip(rng.normal(0.55, 0.2, n * fingers), 0, 1))
    blades(b, p.reshape(-1, 3), faz, fel, fl, fl * 0.20, rng.normal(0.1, 0.25, n * fingers), prof=lobed(3), c0=c, c1=c1, nu=6, nv=1, roll=np.pi / 2)
    return b.arrays(), w.arrays()


class Tree:
    """Branches keep their own numbers: where they sit, when they are cut, where they land."""

    def __init__(self, seed, x):
        rng = np.random.default_rng(seed)
        self.x, self.rng = x, rng
        self.kinds = [bough(np.random.default_rng(100 + k), l) for k, l in enumerate((0.30, 0.34, 0.27, 0.31, 0.25))]
        n = 128
        k = np.linspace(0, 1, n)
        self.z = 0.05 + (TALL - 0.12) * k ** 0.92
        self.az = np.arange(n) * 2.39996 + rng.normal(0, 0.25, n)
        self.size = np.interp(k, [0, 0.15, 0.6, 1], [1.18, 1.34, 1.18, 0.5]) * rng.uniform(0.88, 1.12, n)
        self.kind = rng.integers(0, 5, n)
        self.pitch = rng.normal(0.05, 0.12, n) - 0.35 * k
        self.when = k * 0.72 + rng.uniform(0, 0.06, n)  # from the bottom up, as one stands there with the loppers
        a = rng.uniform(np.pi * 1.05, np.pi * 1.95, n)
        r = rng.uniform(0.18, 0.42, n)
        self.land = np.stack([x + r * np.cos(a) * 1.2, np.maximum(Y0 + r * np.sin(a) * 0.9, FRONT + 0.10), rng.uniform(0, 0.10, n)], -1)
        self.spin = rng.uniform(0, TAU, n)
        self.trunk = None

    def branches(self, leaf, wood, done, cart):
        """done 0..1 cuts from the bottom up, cart 0..1 clears the heap away."""
        for i in range(len(self.z)):
            f = np.clip((done - self.when[i]) / 0.16, 0, 1)
            if f >= 1 and cart >= 1:
                continue
            (v, fa, c), (wv, wf, wc) = self.kinds[self.kind[i]]
            s = self.size[i]
            home = np.array([self.x + 0.03 * np.cos(self.az[i]), Y0 + 0.03 * np.sin(self.az[i]), float(ground(self.x, Y0)) + self.z[i]])
            goal = self.land[i] + [0, 0, float(ground(self.land[i][0], self.land[i][1])) + 0.02]
            fall = f * f
            p = home * (1 - np.array([f, f, fall])) + goal * np.array([f, f, fall])
            R = turn("z", self.az[i] * (1 - f) + self.spin[i] * f) @ turn("y", self.pitch[i] * (1 - f) + 0.42 * f)
            R = R * np.array([1, 1, 1 - 0.55 * f])[:, None] if f > 0 else R
            s = s * (1 - np.clip(cart * 1.5 - 0.5 * ((i * 7) % 11) / 11, 0, 1))
            if s < 0.03:
                continue
            leaf.add((v * s) @ R.T + p, fa, c * (1 - 0.0 * f))
            wood.add((wv * s) @ R.T + p, wf, wc)

    def stem(self, wood, bark, rot, base, height, cutface=True):
        rng = np.random.default_rng(105 + int(self.x * 10))
        z = np.linspace(-0.05, height, 30)
        m = 26
        a = np.arange(m) / m * TAU
        r = (0.050 + 0.030 * np.exp(-np.clip(z, 0, 9) / 0.06) - 0.017 * z / TALL)[:, None]
        ridge = 1 + 0.10 * np.sin(a * 7 + 3 * fbm(np.stack([a * 0 + self.x, a, 0 * a], -1), 2, 3))[None] + 0.06 * noise(np.stack([np.cos(a)[None] * 3 + 0 * r, np.sin(a)[None] * 3 + 0 * r, z[:, None] * 5 + 0 * a[None]], -1), 8)
        p = np.stack([r * ridge * np.cos(a) + 0.012 * np.sin(z * 4)[:, None], r * ridge * np.sin(a), z[:, None] * np.ones((1, m))], -1)
        tone = lin("#74574a") * (0.8 + 0.35 * noise(np.stack([np.cos(a)[None] * 9 + 0 * r, np.sin(a)[None] * 9 + 0 * r, z[:, None] * 2.2 + 0 * a[None]], -1), 4)[..., None] + 0.12 * np.sin(a * 13)[None, :, None])
        bark.grid((p @ rot.T + base)[None], np.clip(tone, 0, 1)[None], close=True)
        if cutface:
            rr = np.linspace(0, 1, 9)[:, None]
            q = np.stack([rr * r[-1] * ridge[-1:] * np.cos(a) + 0.012 * np.sin(height * 4), rr * r[-1] * ridge[-1:] * np.sin(a), np.full((9, m), height)], -1)
            c = mix(lin("#c9925f"), lin("#ecd3a4"), rr[:, 0])[:, None] * (1 - 0.13 * (np.arange(9) % 2))[:, None, None]
            wood.grid((q @ rot.T + base)[None], np.broadcast_to(c, (9, m, 3))[None], close=True)
        n = 22
        s = Bag()
        zz = rng.uniform(0.12, max(0.2, height - 0.05), n); az = rng.uniform(0, TAU, n)
        tubes(s, stalk(np.stack([0.04 * np.cos(az), 0.04 * np.sin(az), zz], -1), az, 0.45, 0.035, 0, 3), 0.007, 0.006, lin("#7b553b"), lin("#e0bd86"), 6)
        carry(wood, s, base, rot)

    def plate(self, earth, roots, rot, base, bare):
        """Thujas root wide and shallow: a flat disc with thick arms and red-brown threads. bare 0..1 shows the threads."""
        rng = np.random.default_rng(131 + int(self.x * 10))
        m, k = 60, 9
        a = np.arange(m) / m * TAU
        prof = np.array([[0.0, 0.012], [0.35, 0.010], [0.75, 0.0], [0.97, -0.03], [1.0, -0.065], [0.9, -0.115], [0.6, -0.150], [0.3, -0.165], [0.0, -0.168]])
        ring = np.stack([prof[:, None, 0] * PLATE * np.cos(a), prof[:, None, 0] * PLATE * np.sin(a), np.repeat(prof[:, 1:2], m, 1)], -1)
        ring = ring * (1 + 0.10 * fbm(ring * 13 + self.x, 3, 3)[..., None] * (prof[:, 0] > 0)[:, None, None])
        ring[..., 2] += 0.018 * fbm(ring * 21 + self.x, 3, 7)
        tone = lin("#4a3424") * (1 + 0.3 * fbm(ring * 30, 3, 9)[..., None])
        earth.grid((ring @ rot.T + base)[None], np.clip(tone, 0, 1)[None], close=True)
        b = Bag()
        n = 15
        az = np.arange(n) / n * TAU + rng.normal(0, 0.12, n)
        arms = stalk(np.stack([0.05 * np.cos(az), 0.05 * np.sin(az), np.full(n, 0.0)], -1), az, rng.uniform(-0.5, -0.1, n), rng.uniform(0.25, 0.32, n), rng.uniform(-0.5, 0.2, n), 9, 0.03, 4)
        tubes(b, arms, rng.uniform(0.013, 0.022, n), rng.uniform(0.006, 0.010, n), lin("#5d4030"), lin("#7a5540"), 8)
        n = 420
        az, r0 = rng.uniform(0, TAU, n), np.sqrt(rng.uniform(0.15, 1.0, n)) * PLATE
        dn = -0.05 - 0.11 * (1 - (r0 / PLATE) ** 3)
        th = stalk(np.stack([r0 * np.cos(az), r0 * np.sin(az), dn], -1), az + rng.normal(0, 0.5, n), rng.uniform(-1.5, -0.1, n), rng.uniform(0.04, 0.13, n) * (0.35 + 0.65 * bare), rng.normal(0, 0.8, n), 7, 0.02, 9)
        tubes(b, th, 0.0024, 0.0008, lin("#8c4a2e"), lin("#b0764f"), 4)
        carry(roots, b, base, rot)


# ---------------------------------------------------------------- the ground of the big border, dug where it is needed
class Bed:
    def __init__(self):
        rng = np.random.default_rng(5)
        n = 5600
        self.xy = np.stack([rng.uniform(-HALF + 0.015, HALF - 0.015, n), rng.uniform(FRONT + 0.012, 0.7, n)], -1)
        self.size = 0.004 + 0.013 * rng.random(n) ** 3
        self.tone = vary(rng, lin("#4d3828"), n, 0.04, 0.22)
        n = 330
        d = rng.uniform(0.06, 0.56, n) ** 0.8
        s = (0.006 + 0.034 * rng.random(n) ** 3) * (0.5 + d)
        self.stone, self.stonesize = np.stack([rng.uniform(-HALF, HALF, n), np.full(n, FRONT + 0.004), -d], -1), s
        self.stonetone = vary(rng, lin("#b39a78"), n, 0.05, 0.2)
        n = 260
        self.needles = np.stack([rng.uniform(-HALF + 0.05, HALF - 0.05, n), rng.uniform(FRONT + 0.03, 0.3, n)], -1)

    def height(self, x, y, trench, hole, mound):
        """trench, hole, mound: one number per tree."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        z = ground(x, y) + 0.012 * fbm(np.stack([x * 19, y * 19, 0 * x], -1), 3, 3)
        for i, cx in enumerate(XS):
            if trench[i] == 0 and hole[i] == 0 and mound[i] == 0:
                continue
            r = np.hypot(x - cx, y - Y0) + 0.014 * fbm(np.stack([x * 13, y * 13, 0 * x + i], -1), 2, 9)
            z = z - 0.19 * trench[i] * ramp(r, PLATE - 0.02, PLATE + 0.015) * ramp(r, PLATE + 0.15, PLATE + 0.055)
            z = z - 0.17 * hole[i] * ramp(r, PLATE + 0.05, PLATE - 0.03)
            z = z + 0.10 * mound[i] * np.exp(-((r - PLATE - 0.25) / 0.075) ** 2) * (y > Y0 - 0.12) * (1 + 0.5 * fbm(np.stack([x * 20, y * 20, 0 * x], -1), 3, 21)) * ramp(y, Y0 - 0.12, Y0 + 0.02)
        return z

    def draw(self, put, M, trench, hole, mound, dark, deep):
        a = (trench, hole, mound)
        top, face, small = Bag(), Bag(), Bag()
        x, y = np.meshgrid(np.linspace(-HALF, HALF, 560), np.concatenate([np.linspace(FRONT, 0.30, 170), np.linspace(0.31, 0.96, 30)]), indexing="ij")
        z = self.height(x, y, *a)
        base = lin("#4a3526") * (1 + 0.28 * fbm(np.stack([x * 11, y * 11, 0 * x], -1), 4, 8)[..., None])
        sunk = ramp(ground(x, y) - z, 0.05, 0.17)
        base = mix(base, lin("#7a5536"), 0.6 * sunk)
        base = base * (1 - 0.35 * dark * np.exp(-((y - Y0) / 0.3) ** 2))[..., None]
        top.grid(np.stack([x, y, z], -1)[None], np.clip(base, 0, 1)[None])
        xs, ys = np.linspace(-HALF, HALF, 620), np.linspace(FRONT, 0.96, 160)
        for ax, ay, inward in ((xs, np.full(620, FRONT), np.array([0, 1.0, 0])), (np.full(160, HALF), ys, np.array([-1.0, 0, 0])), (np.full(160, -HALF), ys, np.array([1.0, 0, 0]))):
            h = np.linspace(0, 1, 80)[None]
            zz = self.height(ax, ay, *a)[:, None] * (1 - h) + deep * h
            q = np.stack([ax[:, None] + 0 * h, ay[:, None] + 0 * h, zz], -1)
            push = 0.014 * fbm(q * 9, 4, 2) + 0.006 * fbm(q * 40, 2, 6)
            q = q + inward * (np.abs(push) * np.minimum(1, h * 30))[..., None]
            d = (ground(ax, ay)[:, None] - zz) + 0.05 * fbm(q * 4, 3, 12)
            c = mix(lin("#3a281b"), lin("#6b4a30"), ramp(d, 0.10, 0.27))
            c = mix(c, lin("#a57c4e"), ramp(d, 0.27, 0.44)); c = mix(c, lin("#b99463"), ramp(d, 0.44, 0.58))
            face.grid(q[None], np.clip(c * (1 + 0.2 * fbm(q * 23, 3, 20)[..., None]), 0, 1)[None])
        zc = self.height(self.xy[:, 0], self.xy[:, 1], *a)
        balls(small, np.stack([self.xy[:, 0], self.xy[:, 1], zc + 0.004], -1), np.stack([self.size, self.size, self.size * 0.8], -1), self.tone, a=4, b=6, rough=0.45)
        ok = self.stone[:, 2] < self.height(self.stone[:, 0], self.stone[:, 1], *a) - 0.035
        s = self.stonesize[ok]
        balls(small, self.stone[ok], np.stack([s * 1.25, s, s * 0.8], -1), self.stonetone[ok], a=6, b=10, rough=0.3)
        put("top", top, M["soil"]); put("face", face, M["soil"]); put("crumbs", small, M["soil"])


def mattock():
    """Blade tip at the origin, handle along +z and a little back."""
    steel, wood = Bag(), Bag()
    u = np.linspace(0, 1, 14)
    v = np.linspace(-1, 1, 7)
    w, th = 0.034 - 0.014 * u, 0.0015 + 0.010 * u
    line = np.stack([0 * u, 0.20 * u - 0.03 * np.sin(u * np.pi), 0.045 * np.sin(u * np.pi * 0.5) + 0.0 * u], -1)
    for sg in (-1, 1):
        steel.grid((line[:, None] + np.stack([w[:, None] * v, 0 * w[:, None] * v, sg * th[:, None] * (1 - 0.3 * v ** 2)], -1))[None], STEEL_)
    tubes(steel, np.array([[[0, 0.19, 0.045], [0, 0.25, 0.045], [0, 0.31, 0.040], [0, 0.36, 0.030]]]), 0.022, 0.006, STEEL_, m=10)
    tubes(steel, np.array([[[0, 0.225, 0.005], [0, 0.225, 0.045], [0, 0.225, 0.085]]]), 0.028, 0.026, STEEL_ * 0.9, m=14)
    tubes(wood, np.array([[[0, 0.225, -0.01], [0, 0.23, 0.25], [0, 0.235, 0.52], [0, 0.23, 0.80]]]), 0.0165, 0.0145, lin("#c49a62"), m=12)
    return steel, wood


STEEL_ = lin("#6f767b")


def saw():
    """Pruning saw: blade along +x from the grip at the origin."""
    steel, grip = Bag(), Bag()
    u = np.linspace(0, 1, 60)
    low = 0.006 * (np.arange(60) % 2)
    for y in (-0.001, 0.001):
        steel.grid(np.stack([np.stack([0.05 + 0.24 * u, 0 * u + y, 0.016 - 0.03 * u ** 2 * 0.5], -1), np.stack([0.05 + 0.24 * u, 0 * u + y, -0.018 + low + 0.012 * u], -1)])[None], lin("#d3d9dc"))
    tubes(grip, np.array([[[-0.09, 0, -0.030], [-0.04, 0, -0.004], [0.02, 0, 0.002], [0.06, 0, 0.0]]]), 0.016, 0.014, lin("#b3432e"), m=12)
    return steel, grip


def prepare(M, scene):
    import films
    scene.block(M); scene.backdrop(M); films.materials(M, scene.material)
    M["bark"] = scene.material("bark", 0.95, 0, 0.9, 45, snow=0, spec=0.15)
    return dict(scene=scene, bed=Bed(), trees=[Tree(200 + i, x) for i, x in enumerate(XS)], mattock=mattock(), saw=saw())


def times(f):
    """How far the work is at each tree. Only the one in the middle comes out in front of the camera; a dissolve does the rest."""
    C = CUT
    s = []
    for i in range(len(XS)):
        o = int(abs(i - MID) * 7 + (i > MID) * 4)
        q = dict(strip=move(f, (C["strip"] + 21 - o * 0.8, 0), (C["trench"] - 32 - o * 0.8, 1)), trench=0.0, loose=0.0, out=0.0, fill=0.0)
        if i == MID:
            q.update(trench=move(f, (C["trench"] + 18, 0), (C["trench"] + 108, 1)), loose=move(f, (C["rock"], 0), (C["out"], 1)),
                     out=float(np.clip((f - C["out"]) / (C["fill"] - C["out"]), 0, 1)), fill=move(f, (C["fill"] + 4, 0), (C["rest"] - 14, 1)))
        if f >= C["end"]:  # the bare border
            q.update(strip=1.0, trench=0.0, out=1.0, fill=1.0)
        s.append(q)
    return s


def step(M, c, f):
    scene, put, C = c["scene"], c["scene"].put, CUT
    sc = scene.bpy.context.scene
    scene.colours(M, 9.4)
    views = [scene.CAMERA, dict(eye=(1.0, -4.3, 1.5), target=(0.02, -0.22, 0.20), lens=50), dict(eye=(0.72, -3.15, 1.12), target=(0.02, -0.40, 0.10), lens=50), dict(eye=(0.95, -3.9, 1.45), target=(0.05, -0.20, 0.20), lens=50)]
    where = [(C["trench"] - 44, 0), (C["trench"] + 8, 1), (C["roots"] - 26, 1), (C["roots"] + 14, 2), (C["rock"] - 6, 2), (C["rock"] + 40, 3), (C["rest"] - 26, 3), (C["rest"] + 26, 0)]
    f_ = min(f, C["end"])
    vals = [move(f_, *[(p, views[v][key] if key == "lens" else views[v][key][j]) for p, v in where]) for key, j in [("eye", 0), ("eye", 1), ("eye", 2), ("target", 0), ("target", 1), ("target", 2), ("lens", 0)]]
    scene.look(sc.camera, vals[:3], vals[3:6], vals[6])
    s = times(f)
    trench = [q["trench"] * (1 - q["fill"]) for q in s]
    hole = [np.clip(q["out"] * 3, 0, 1) * (1 - q["fill"]) for q in s]
    mound = [q["trench"] * (1 - q["fill"]) for q in s]
    shade = 1 - np.mean([q["strip"] for q in s])
    c["bed"].draw(put, M, trench, hole, mound, shade, scene.DEEP)
    leaf, wood, bark, soil, steel, red = (Bag() for _ in range(6))
    base0 = float(ground(0, Y0))
    for i, (t, q) in enumerate(zip(c["trees"], s)):
        cart = move(q["strip"], (0.93, 0), (1.0, 1)) if i != MID else move(f, (C["trench"] - 34, 0), (C["trench"] + 2, 1))
        t.branches(leaf, wood, q["strip"] * 0.96, cart)
        if q["out"] >= 1:
            continue
        # The trunk is topped once the branches are off; the tall rest is the lever.
        h = TALL - (TALL - LEVER) * move(q["strip"], (0.86, 0), (0.93, 1))
        w = 0.0
        if i == MID:
            w = (0.03 + 0.24 * q["loose"]) * np.sin((f - C["rock"]) * TAU / 34) * move(f, (C["rock"], 0), (C["rock"] + 14, 1), (C["out"] - 10, 1), (C["out"], 0))
        # It falls back towards the wall, so that the underside of the plate faces us; then it is dragged off to the right.
        tip = move(q["out"], (0, 0), (0.12, 0.25), (0.34, 1.42), (0.40, 1.36), (0.45, 1.40))
        off = move(q["out"], (0.70, 0), (1.0, 1))
        rot = turn("z", -0.5 * off) @ turn("x", -tip) @ turn("y", w)
        edge = np.array([PLATE * 0.8 * np.sign(w + 1e-9) * (tip == 0), PLATE * 0.72 * min(1, tip * 4), -0.10 * (1 if w or tip else 0)])
        pos = np.array([t.x, Y0, float(ground(t.x, Y0)) - 0.012]) + edge - rot @ edge + np.array([2.6 * off ** 1.5, 0.10 * move(q["out"], (0.12, 0), (0.4, 1)), 0.13 * move(q["out"], (0.12, 0), (0.36, 1))])
        b1, b2, b3, b4 = Bag(), Bag(), Bag(), Bag()
        t.stem(b1, b2, np.eye(3), np.zeros(3), h)
        if q["trench"] > 0.02:
            t.plate(b3, b4, np.eye(3), np.zeros(3), move(q["out"], (0, 0.15), (0.3, 1)))
        for src, dst in ((b1, wood), (b2, bark), (b3, soil), (b4, wood)):
            carry(dst, src, pos, rot)

    # Thick roots still hold the plate until the saw has been there.
    n = 9
    az = np.array([-2.75, -2.25, -1.85, -1.35, -0.95, -0.45, 0.35, 1.6, 2.7])
    rng = np.random.default_rng(12)
    if s[MID]["trench"] > 0.05 and s[MID]["fill"] < 0.6:
        b = Bag()
        for j in range(n):
            cut = f > C["roots"] + SAWN[j] + 6
            r0, r1 = PLATE - 0.03, PLATE + 0.20
            for lo, hi in (((r0, r1),) if not cut else ((PLATE + 0.075, r1),)):
                rr = np.linspace(lo, hi, 8)
                p = np.stack([rr * np.cos(az[j]), Y0 + rr * np.sin(az[j]), base0 - 0.075 - 0.02 * np.sin(rr * 9 + j) - 0.012 * (j % 3)], -1)
                p[:, 1] = np.maximum(p[:, 1], FRONT - 0.012)
                tubes(b, p[None], 0.0105 + 0.004 * (j % 3), 0.0095 + 0.003 * (j % 2), lin("#5d4030"), lin("#73503c"), 9)
                if cut:
                    d = unit(p[0] - p[1])
                    discs(b, p[:1] + d * 0.0005, d, 0.0110 + 0.004 * (j % 3), lin("#f0d3a0"), lin("#d9ab73"), cup=0, seg=12, wave=0)
        carry(wood, b, (0, 0, 0))

    # Mattock strokes round the trunk, then the saw from root to root.
    g = f - C["trench"] - 14
    if -10 < g < 112:
        i = int(np.clip(g // 17, 0, 5)); k = (g - 17 * i) / 17
        spot = np.array([-2.5, -1.95, -1.57, -1.15, -0.6, -0.1])
        ang = move(g / 17, *[(j + (0.0 if j == 0 else -0.25), a) for j, a in enumerate(spot)], (6.6, spot[-1]))
        raise_ = move(k, (0, 1), (0.36, 0), (0.5, 0), (1, 1))
        away = move(g, (-10, 1), (0, 0), (102, 0), (112, 1))
        r = PLATE + 0.055 + 0.15 * raise_  # lifted clear of the trunk
        p = np.array([r * np.cos(ang), Y0 + r * np.sin(ang), base0 - 0.15 * move(g, (0, 0.2), (100, 1)) + 0.02 + 0.10 * raise_ + 0.8 * away])
        rot = turn("z", ang + np.pi / 2 + np.pi) @ turn("x", 0.55 - 1.15 * raise_)
        st, wd = c["mattock"]
        piv = np.array([0, 0.23, 0.8])
        carry(steel, st, p + piv - rot @ piv + rot @ piv * 0 + (rot @ piv - piv) * 0.55, rot); carry(wood, wd, p + piv - rot @ piv + (rot @ piv - piv) * 0.55, rot)
        if 0.36 < k < 0.8 and 0 <= g < 102:
            h = (k - 0.36) / 0.44
            q = np.stack([rng.normal(0, 0.05, 46), rng.normal(0, 0.05, 46), np.zeros(46)], -1) * (1 + 1.6 * h)
            q = q + p + [0, 0, 0.01] + np.outer(rng.uniform(0.3, 1, 46), [0, 0, 0.42]) * (h * (1 - h) * 2.2)
            balls(soil, q, rng.uniform(0.006, 0.017, 46), vary(rng, lin("#4d3828"), 46, 0.04, 0.2), a=4, b=7, rough=0.45)
    g = f - C["roots"]
    if -8 < g < 95:
        ang = move(g, *[(SAWN[j] + k, a) for j, a in enumerate(az) for k in (0, 6)])
        hop = max(np.sin(np.pi * np.clip((g - a - 6) / (b - a - 6), 0, 1)) for a, b in zip(SAWN, SAWN[1:]))  # lifted from root to root
        away = move(g, (-8, 1), (0, 0), (85, 0), (95, 1))
        slide = 0.07 * np.sin(g * 2.1)
        p = np.array([(PLATE + 0.055) * np.cos(ang), Y0 + (PLATE + 0.055) * np.sin(ang), base0 - 0.035 + 0.09 * hop + 0.7 * away])
        rot = turn("z", ang + np.pi / 2) @ turn("y", 0.26)
        st, gr = c["saw"]
        off = rot @ np.array([-0.17 + slide, 0, 0.012])
        carry(steel, st, p + off, rot); carry(red, gr, p + off, rot)

    # The heap goes back into the hole, a boot's work later it is level.
    b = s[MID]["fill"]
    if 0 < b < 1:
        rng = np.random.default_rng(23)
        n = 300
        t0 = rng.uniform(0, 0.8, n); k = np.clip((b - t0) / 0.2, 0, 1)
        a0 = rng.uniform(0, np.pi, n); r = PLATE + 0.25
        von = np.stack([r * np.cos(a0), Y0 + r * np.sin(a0), np.full(n, base0 + 0.08)], -1)
        ziel = np.stack([rng.normal(0, 0.12, n), Y0 + rng.normal(0, 0.10, n), np.full(n, base0 - 0.14 + 0.14 * b)], -1)
        q = von * (1 - k[:, None]) + ziel * k[:, None] + np.array([0, 0, 0.7]) * (k * (1 - k))[:, None]
        ok = (k > 0.01) & (k < 0.99)
        if ok.any():
            balls(soil, q[ok], (0.007 + 0.014 * rng.random(n) ** 2)[ok], vary(rng, lin("#4d3828"), n, 0.04, 0.2)[ok], a=4, b=6, rough=0.45)
    for name, bag, mat in (("leaf", leaf, "leaf"), ("bloom", Bag(), "bloom"), ("wood", wood, "wood"), ("bark", bark, "bark"), ("clods", soil, "soil"), ("steel", steel, "steel"), ("grip", red, "paint")):
        put(name, bag, M[mat])
