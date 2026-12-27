"""The work in the border: planting a perennial and planting tulip bulbs, seen through the cut face of a small block of soil.
A picture is a function of its number, so a run can stop and go on at any time."""
import bpy
import numpy as np
from mesh import *
import gardener
import plants
from plants import FRONT, ground, at, lin

W, REAR, LOW = 0.86, 0.12, -0.40
HOLE = np.array([0.0, FRONT + 0.05])
HEAP = np.array([0.56, -0.24])


def move(f, *points):
    """Value at picture f: rests at each point, eases in between."""
    xs, ys = np.array([p[0] for p in points], float), np.array([p[1] for p in points], float)
    i = int(np.clip(np.searchsorted(xs, f, side="right") - 1, 0, len(xs) - 2))
    k = np.clip((f - xs[i]) / max(xs[i + 1] - xs[i], 1e-9), 0, 1)
    k = k * k * (3 - 2 * k)
    return ys[i] + (ys[i + 1] - ys[i]) * k


def turn(axis, a):
    c, s = np.cos(a), np.sin(a)
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]], "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis], float)


def lathe(bag, profile, colour, place=(0, 0, 0), rot=np.eye(3), m=48, squash=1.0):
    pr = np.array(profile, float)
    a = np.arange(m) / m * TAU
    ring = np.stack([np.cos(a), np.sin(a) * squash], -1)
    p = np.stack([pr[:, None, 0] * ring[None, :, 0], pr[:, None, 0] * ring[None, :, 1], np.repeat(pr[:, 1:2], m, 1)], -1)
    p = p @ np.asarray(rot).T + np.asarray(place)
    bag.grid(p[None], np.asarray(colour) if np.ndim(colour) == 1 else np.asarray(colour)[None, :, None, :] * np.ones((1, 1, m, 1)), close=True)


def carry(bag, part, place, rot=np.eye(3), about=(0, 0, 0)):
    """Moves a finished part as a whole."""
    v, f, c = part.arrays()
    if len(v):
        bag.add((v - about) @ np.asarray(rot).T + np.asarray(about) + np.asarray(place), f, c)


# ---------------------------------------------------------------- soil that can be dug
class Soil:
    def __init__(self, radius, crumbs=1500):
        rng = np.random.default_rng(6)
        self.radius = radius
        self.xy = np.stack([rng.uniform(-W + 0.012, W - 0.012, crumbs), rng.uniform(FRONT + 0.012, REAR - 0.012, crumbs)], -1)
        self.size = 0.003 + 0.010 * rng.random(crumbs) ** 3
        self.tone = vary(rng, lin("#4d3828"), crumbs, 0.04, 0.22)
        n = 130
        d = rng.uniform(0.05, 0.4, n)
        self.stone = np.stack([rng.uniform(-W, W, n), np.full(n, FRONT + 0.003), -d], -1)
        self.stonesize = (0.005 + 0.022 * rng.random(n) ** 3) * (0.5 + 1.4 * d)
        self.stonetone = vary(rng, lin("#b39a78"), n, 0.05, 0.2)
        n = 420
        r = np.sqrt(rng.random(n)) * 0.17
        a = rng.uniform(0, TAU, n)
        self.lump = np.stack([HEAP[0] + r * np.cos(a), HEAP[1] + r * np.sin(a)], -1)
        self.lumpsize = 0.006 + 0.016 * rng.random(n) ** 2
        self.lumptone = mix(vary(rng, lin("#4d3828"), n, 0.04, 0.2), lin("#8a6440"), rng.random(n) * 0.5)

    def height(self, x, y, depth, heap):
        x, y = np.asarray(x, float), np.asarray(y, float)
        z = ground(x, y) + 0.009 * fbm(np.stack([x * 19, y * 19, 0 * x], -1), 3, 3)
        dx = np.maximum(np.abs(x - HOLE[0]) - max(0, self.radius - 0.2), 0)
        r = np.hypot(dx, y - HOLE[1]) + 0.012 * fbm(np.stack([x * 14, y * 14, 0 * x], -1), 2, 9)
        z = z - depth * ramp(min(self.radius, 0.2) - r, 0, 0.055)
        h = np.hypot(x - HEAP[0], (y - HEAP[1]) * 1.05)
        return z + heap * 0.16 * np.exp(-(h / 0.125) ** 2 * 1.1) * (1 + 0.25 * fbm(np.stack([x * 22, y * 22, 0 * x], -1), 3, 21))

    def draw(self, put, M, depth=0.0, heap=0.0, wet=0.0):
        soil = Bag()

        def tone(q, z0, seed):
            d = z0 - q[..., 2] + 0.03 * fbm(q * 5, 3, 12)
            c = mix(lin("#3f2c1e"), lin("#6b4a30"), ramp(d, 0.08, 0.20))
            c = mix(c, lin("#a57c4e"), ramp(d, 0.20, 0.33))
            c = mix(c, lin("#b99463"), ramp(d, 0.33, 0.42))
            near = np.exp(-(np.hypot(q[..., 0] - HOLE[0], q[..., 1] - HOLE[1]) / 0.24) ** 4) * ramp(d, 0.16, 0.05)
            c = c * (1 - 0.5 * wet * near)[..., None]
            return np.clip(c * (1 + 0.22 * fbm(q * 23, 3, seed)[..., None]), 0, 1)
        x, y = np.meshgrid(np.linspace(-W, W, 380), np.linspace(FRONT, REAR, 200), indexing="ij")
        z = self.height(x, y, depth, heap)
        q = np.stack([x, y, z], -1)
        soil.grid(q[None], tone(q, np.minimum(ground(x, y), z + 0.5), 8)[None])
        for ax, ay, inward in ((np.linspace(-W, W, 380), np.full(380, FRONT), np.array([0, 1.0, 0])), (np.full(160, W), np.linspace(FRONT, REAR, 160), np.array([-1.0, 0, 0])), (np.full(160, -W), np.linspace(FRONT, REAR, 160), np.array([1.0, 0, 0]))):
            h = np.linspace(0, 1, 90)[None]
            z = self.height(ax, ay, depth, heap)[:, None] * (1 - h) + LOW * h
            q = np.stack([ax[:, None] + 0 * h, ay[:, None] + 0 * h, z], -1)
            q = q + inward * (np.abs(0.010 * fbm(q * 9, 4, 2) + 0.005 * fbm(q * 40, 2, 6)) * np.minimum(1, h * 30))[..., None]
            soil.grid(q[None], tone(q, ground(ax, ay)[:, None], 20)[None])
        put("face", soil, M["soil"])
        small = Bag()
        z = self.height(self.xy[:, 0], self.xy[:, 1], depth, heap)
        near = np.exp(-(np.hypot(self.xy[:, 0] - HOLE[0], self.xy[:, 1] - HOLE[1]) / 0.24) ** 4)
        balls(small, np.stack([self.xy[:, 0], self.xy[:, 1], z + 0.002], -1), np.stack([self.size, self.size, self.size * 0.8], -1), self.tone * (1 - 0.5 * wet * near)[:, None], a=4, b=6, rough=0.45)
        top = self.height(self.stone[:, 0], self.stone[:, 1], depth, heap)
        ok = self.stone[:, 2] < top - 0.03
        s = self.stonesize[ok]
        balls(small, self.stone[ok], np.stack([s * 1.25, s, s * 0.8], -1), self.stonetone[ok], a=6, b=10, rough=0.3)
        if heap > 0.02:
            s = self.lumpsize * min(1, heap * 1.5)
            z = self.height(self.lump[:, 0], self.lump[:, 1], depth, heap)
            balls(small, np.stack([self.lump[:, 0], self.lump[:, 1], z], -1), np.stack([s, s, s * 0.8], -1), self.lumptone, a=4, b=6, rough=0.45)
        put("crumbs", small, M["soil"])


# ---------------------------------------------------------------- things
CLAY, STEEL, ASH = lin("#b9623a"), lin("#7d858b"), lin("#c49a62")
POT_H, POT_R = 0.17, 0.105


def pot():
    b = Bag()
    lathe(b, [(0.0, -POT_H - 0.006), (0.074, -POT_H - 0.006), (0.078, -POT_H), (0.103, -0.035), (0.113, -0.034), (0.116, 0.012), (0.108, 0.013), (0.104, 0.0), (0.098, -0.03)], CLAY)
    return b


def rootball(loose):
    """The ball as it leaves the pot; loose combs its outer roots free."""
    rng = np.random.default_rng(17)
    b, r = Bag(), Bag()
    lathe(b, [(0, 0.001), (0.05, 0.002), (0.094, -0.004), (0.098, -0.014), (0.088, -0.09), (0.076, -0.155), (0.068, -0.165), (0, -0.166)], lin("#3d2a1c"), m=56)
    n = 120
    a0, z0 = rng.uniform(0, TAU, n), rng.uniform(-0.05, -0.01, n)
    s = np.linspace(0, 1, 16)[None]
    a = a0[:, None] + rng.uniform(-1.5, 1.5, n)[:, None] * s + 0.12 * np.sin(s * 9 + a0[:, None] * 5)
    z = z0[:, None] - rng.uniform(0.08, 0.15, n)[:, None] * s
    rad = 0.098 + (np.clip(z, -0.16, 0)) * 0.155 + 0.0015
    out = loose * rng.uniform(0.01, 0.05, n)[:, None] * s ** 1.6
    z = np.maximum(z - out * 0.5, -0.185)
    tubes(r, np.stack([np.cos(a) * (rad + out), np.sin(a) * (rad + out), z], -1), 0.0019, 0.0008, lin("#e6d6b4"), lin("#d8c39a"), 4)
    return b, r


def newroots(k):
    """Roots that leave the ball and walk through the soil along the cut face."""
    r = Bag()
    if k <= 0.01:
        return r
    rng = np.random.default_rng(19)
    n = 34
    side = np.where(np.arange(n) % 2, 1, -1)
    z0 = rng.uniform(-0.15, -0.02, n)
    s = np.linspace(0, 1, 26)[None]
    run = rng.uniform(0.10, 0.30, n)[:, None] * k
    x = side[:, None] * (0.088 + run * s)
    z = z0[:, None] - run * s * rng.uniform(0.1, 0.85, n)[:, None] + 0.010 * np.sin(s * 11 + z0[:, None] * 90)
    y = np.full_like(x, FRONT - 0.003)
    tubes(r, np.stack([x, y, z + float(ground(0, FRONT))], -1), 0.0024, 0.0009, lin("#eadcbd"), lin("#cdb893"), 4)
    return r


def daisy(grow, bloom_):
    """A young Michaelmas daisy with its crown at the origin."""
    rng = np.random.default_rng(29)
    leaf, bl = Bag(), Bag()
    n = 13
    az, el = np.arange(n) * 2.4 + rng.normal(0, 0.2, n), rng.uniform(1.0, 1.48, n)
    tall = rng.uniform(0.26, 0.38, n) * grow
    foot = np.stack([0.022 * np.cos(az), 0.022 * np.sin(az), 0 * az], -1)
    path = stalk(foot, az, el, tall, rng.uniform(-0.25, 0.1, n), 12)
    green = lin("#6c8a45")
    tubes(leaf, path, 0.0042, 0.0022, green * 0.9, green, 6)
    m = 17
    q, _ = along(path, np.linspace(0.05, 0.96, m)[None] * np.ones((n, 1)))
    q = q.reshape(-1, 3)
    a2 = np.tile(np.arange(m) * 2.4, n) + rng.normal(0, 0.3, n * m)
    ln = rng.uniform(0.05, 0.085, n * m) * np.tile(np.linspace(1.15, 0.6, m), n) * min(1, 0.55 + 0.45 * grow)
    lc = vary(rng, lin("#4f7a3a"), n * m, 0.05, 0.1)
    blades(leaf, q, a2, 0.75, ln, ln * 0.24, 0.6, c0=lc, c1=np.clip(lc * 1.2, 0, 1), nu=6, fold=0.15, rib=1.25)
    if bloom_ > 0.02:
        m = 7
        q, d = along(path, np.linspace(0.74, 1.0, m)[None] * np.ones((n, 1)))
        q, d = q.reshape(-1, 3), d.reshape(-1, 3)
        a3 = np.tile(np.arange(m) * 2.4, n) + rng.normal(0, 0.3, n * m)
        ray = stalk(q, a3, 0.95, rng.uniform(0.03, 0.075, n * m) * min(1.4, grow), -0.3, 5)
        tubes(leaf, ray, 0.0017, 0.0013, green, m=4)
        end, d = ray[:, -1], unit(ray[:, -1] - ray[:, -2] + [0, -0.4, 0.15])
        op = np.clip(bloom_ * 1.5 - rng.uniform(0, 0.5, n * m), 0, 1)
        col = vary(rng, lin("#8a62c6"), n * m, 0.05, 0.08)
        for j, (e, sz) in enumerate(((1.25, 0.021), (1.4, 0.017))):
            flower(bl, end, d, sz * (0.35 + 0.65 * op), 17, e - 1.12 * op + 0.15 * j, col, np.clip(col * 1.15, 0, 1), width=0.24, bend=0.15, rng=rng, start=0.12, nu=3, nv=2, jitter=0.08, turn=j * 0.18)
        balls(bl, end + d * 0.0015, np.tile([0.0058, 0.0058, 0.004], (len(end), 1)), lin("#e9b52c"), rot=frame(d), a=5, b=10)
    return leaf, bl


def spade():
    """Blade tip at the origin, shaft upwards."""
    steel, wood = Bag(), Bag()
    u, v = np.meshgrid(np.linspace(0, 1, 16), np.linspace(-1, 1, 11), indexing="ij")
    w = 0.066 * np.minimum(1, 0.55 + 0.9 * u) * np.where(u > 0.93, 1 - (u - 0.93) * 1.2, 1)
    for off in (0.0, 0.0035):
        steel.grid(np.stack([w * v, 0.016 * (1 - v ** 2) * (0.4 + 0.6 * u) + off, 0.20 * u], -1)[None], STEEL)
    tubes(steel, np.array([[[0, 0.012, 0.17], [0, 0.012, 0.24], [0, 0.012, 0.30]]]), 0.015, 0.013, STEEL, m=14)
    tubes(wood, np.array([[[0, 0.012, 0.28], [0, 0.012, 0.5], [0, 0.012, 0.72]]]), 0.0125, 0.0115, ASH, m=14)
    tubes(wood, np.array([[[-0.058, 0.012, 0.725], [0, 0.012, 0.727], [0.058, 0.012, 0.725]]]), 0.0135, 0.0135, ASH * 0.85, m=14)
    balls(wood, np.array([[-0.058, 0.012, 0.725], [0.058, 0.012, 0.725]]), 0.0136, ASH * 0.85)
    return steel, wood


def trowel():
    """Blade tip at the origin, handle upwards."""
    steel, wood = Bag(), Bag()
    u, v = np.meshgrid(np.linspace(0, 1, 16), np.linspace(-1, 1, 11), indexing="ij")
    w = 0.046 * np.sqrt(np.clip(1 - (1 - np.minimum(u / 0.45, 1)) ** 2, 0.02, 1)) * (1 - 0.18 * u)
    for off in (0.0, 0.003):
        steel.grid(np.stack([w * v, 0.018 * (1 - v ** 2) * (0.4 + 0.6 * u) + off, 0.155 * u], -1)[None], STEEL)
    tubes(steel, np.array([[[0, 0.012, 0.135], [0, 0.018, 0.17], [0, 0.012, 0.205]]]), 0.008, 0.007, STEEL, m=12)
    tubes(wood, np.array([[[0, 0.012, 0.19], [0, 0.012, 0.25], [0, 0.012, 0.325]]]), 0.0135, 0.0145, ASH, m=16)
    balls(wood, np.array([[0, 0.012, 0.325]]), 0.0146, ASH * 0.9)
    return steel, wood


def boot():
    b = Bag()
    col = lin("#4e6b3c")
    s = np.linspace(0, 1, 22)
    n = 28
    a = np.arange(n) / n * TAU
    # The foot runs towards the viewer, the leg goes up.
    foot = np.stack([0.043 * (0.55 + 0.62 * np.sin(np.pi * np.clip(0.18 + 0.72 * s, 0, 1))), 0 * s], -1)[:, 0]
    y = 0.075 - 0.23 * s
    h = 0.036 + 0.028 * (1 - s) ** 1.2
    cap = np.sqrt(np.clip(1 - np.clip((s - 0.78) / 0.22, 0, 1) ** 2, 0.0, 1)) * np.sqrt(np.clip(1 - np.clip((0.1 - s) / 0.1, 0, 1) ** 2, 0.0, 1))
    ring = np.stack([foot[:, None] * cap[:, None] * np.cos(a), np.repeat(y[:, None], n, 1), 0.018 + h[:, None] * cap[:, None] * np.maximum(np.sin(a), -0.25) + 0.004], -1)
    b.grid(ring[None], col, close=True)
    z = np.linspace(0.03, 0.36, 14)
    r = 0.047 + 0.012 * np.clip((z - 0.1) / 0.26, 0, 1)
    leg = np.stack([r[:, None] * np.cos(a), 0.034 + 0.02 * np.clip(0.1 - z, 0, 1)[:, None] + r[:, None] * 1.12 * np.sin(a), np.repeat(z[:, None], n, 1)], -1)
    b.grid(leg[None], col, close=True)
    b.grid((leg[-3:] * [1.06, 1.06, 1] - [0, 0.002, -0.004])[None], lin("#d9cfae"), close=True)
    sole = np.stack([foot[:, None] * 1.1 * cap[:, None] * np.cos(a), y[:, None] * 1.03 + 0.012 * 0, 0 * a[None] + 0 * s[:, None]], -1) if False else None
    k = np.linspace(0, 1, 5)
    out = np.concatenate([np.stack([foot * 1.1 * cap, y * 1.03], -1), np.stack([-foot * 1.1 * cap, y * 1.03], -1)[::-1]])
    edge = np.stack([np.concatenate([out, np.full((len(out), 1), zz)], 1) for zz in (0.0, 0.014)])
    b.grid(edge[None], lin("#2c2f28"), close=True)
    for zz in (0.0, 0.014):
        left, right = np.stack([-foot * 1.1 * cap, y * 1.03, 0 * s + zz], -1), np.stack([foot * 1.1 * cap, y * 1.03, 0 * s + zz], -1)
        b.grid(np.stack([left, right], 1)[None], lin("#2c2f28"))
    return b


def can():
    """Watering can: body at the origin, spout towards -x."""
    b = Bag()
    zinc = lin("#5f8d8a")
    lathe(b, [(0, 0), (0.088, 0), (0.092, 0.006), (0.092, 0.15), (0.086, 0.158), (0.05, 0.172), (0.046, 0.172), (0.046, 0.12)], zinc)
    for z in (0.02, 0.135):
        lathe(b, [(0.0925, z - 0.004), (0.0955, z), (0.0925, z + 0.004)], zinc * 1.15)
    u = np.linspace(0, 1, 14)
    sp = np.stack([-0.085 - 0.19 * u, 0 * u, 0.03 + 0.17 * u ** 1.05], -1)
    tubes(b, sp[None], 0.019, 0.011, zinc, m=16)
    d = unit(sp[-1] - sp[-2])
    f = frame(d)
    lathe(b, [(0.011, 0), (0.036, 0.034), (0.037, 0.038), (0.0, 0.043)], zinc * 1.1, sp[-1], f)
    a = np.linspace(-0.35, np.pi * 0.72, 22)
    tubes(b, np.stack([0.075 + 0.075 * np.cos(a), 0 * a, 0.11 + 0.085 * np.sin(a)], -1)[None], 0.008, 0.008, zinc * 1.1, m=10)
    return b, sp[-1] + d * 0.044, d


def bucket(water):
    b, w = Bag(), Bag()
    zinc = lin("#8c979b")
    lathe(b, [(0, 0), (0.125, 0), (0.13, 0.004), (0.165, 0.19), (0.17, 0.192), (0.17, 0.198), (0.162, 0.198), (0.158, 0.19), (0.124, 0.012), (0, 0.012)], zinc)
    lathe(w, [(0, water), (0.126 + 0.034 * water / 0.19, water)], lin("#4f7d8c"))
    a = np.linspace(0, np.pi, 26)
    tubes(b, np.stack([0.168 * np.cos(a), 0.10 * np.sin(a), 0.185 + 0.0 * a + 0.055 * np.sin(a)], -1)[None], 0.004, 0.004, zinc * 0.7, m=8)
    return b, w


def materials(M, base):
    M["steel"] = base("steel", 0.35, 0, 0, snow=0, spec=0.6)
    M["steel"].node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 0.75
    M["clay"] = base("clay", 0.85, 0, 0.35, 120, snow=0)
    M["rubber"] = base("rubber", 0.32, 0, 0, snow=0, spec=0.5)
    M["paint"] = base("paint", 0.38, 0, 0, snow=0, spec=0.5)
    w = base("water", 0.04, 0, 0, snow=0, spec=0.8)
    M["water"] = w
    drop = bpy.data.materials.new("drop"); drop.use_nodes = True
    p = drop.node_tree.nodes["Principled BSDF"]
    p.inputs["Base Color"].default_value = (0.55, 0.78, 0.92, 1); p.inputs["Roughness"].default_value = 0.05
    M["drop"] = drop


def stage(M, scene, month=9.0):
    scene.backdrop(M)
    materials(M, scene.material)
    scene.colours(M, month)
    # Backdrop floor sits at the bottom of the small block.
    bpy.data.objects["backdrop"].location.z = LOW - scene.DEEP
    scene.look(bpy.context.scene.camera, (0.62, -3.55, 1.12), (0.02, -0.36, 0.10), 56)


# ---------------------------------------------------------------- hands
def path(f, *keys):
    """A hand at picture f: keys are (picture, place, fingers point, palm looks, grip)."""
    xs = [k[0] for k in keys]
    row = lambda j: np.array([np.broadcast_to(np.asarray(k[j], float), 3) for k in keys])
    at_, al, pa, gr = (np.array([move(f, *zip(xs, row(j)[:, i])) for i in range(3)]) for j in (1, 2, 3, 4))
    return dict(at=at_, along=unit(al), palm=unit(pa), grip=float(gr[0]), spread=0.3)


DOWN = (0.0, -0.45, -1.0)
KNEE = [(-0.150, -0.285, 0.335), (0.150, -0.285, 0.335)]  # on the apron, above the knees


def person(put, G, left, right, upright=0.0, look=None):
    parts = gardener.kneel(left, right, upright=upright, look=look)
    gardener.place(put, G, parts)


# ---------------------------------------------------------------- film one: plant a perennial
# Chapter starts in pictures; tools/build.mjs reads the same numbers from data/films.json.
PLANT = dict(soak=0, dig=84, loosen=228, level=312, fill=396, water=516, mulch=600, wait=696, end=792)
CROWN = np.array([0.0, FRONT + 0.05, 0.0])
BUCKET, POT, CAN, TROWEL, CANE = np.array([-0.52, -0.36]), np.array([0.37, -0.57]), np.array([0.345, -0.06]), np.array([0.55, -0.52]), np.array([-0.62, 0.0])


def plant_prepare(M, scene, after=False):
    global REAR
    REAR = 0.36
    stage(M, scene)
    scene.look(bpy.context.scene.camera, (0.80, -4.75, 1.02), (0.02, -0.36, 0.318), 51)
    soil = Soil(0.17, 2200)
    rng = np.random.default_rng(41)
    n = 1500  # a closed layer with a free ring round the stems
    r, a = np.sqrt(rng.uniform(0.12 ** 2, 0.31 ** 2, n)), rng.uniform(0, TAU, n)
    chips = dict(xy=np.stack([HOLE[0] + r * np.cos(a), HOLE[1] + r * np.sin(a)], -1), land=rng.uniform(0, 1, n), az=rng.uniform(0, TAU, n), size=rng.uniform(0.016, 0.034, n), tone=vary(rng, lin("#8a5a34"), n, 0.05, 0.22), tilt=rng.normal(0, 0.35, n), rise=0.008 + 0.045 * np.clip(np.minimum(r - 0.11, 0.32 - r) / 0.05, 0, 1))
    keep = (chips["xy"][:, 1] > FRONT + 0.012) & (np.hypot(*(chips["xy"] - POT).T) > 0.13)
    chips = {k: v[keep] for k, v in chips.items()}
    return dict(scene=scene, soil=soil, pot=pot(), can=can(), trowel=trowel(), chips=chips, after=after, G=None if after else gardener.materials(scene.material))


def plant_step(M, c, f):
    """after: the same border some weeks later, without the gardener and his things."""
    put, P, busy = c["scene"].put, PLANT, not c["after"]
    base = float(ground(0, FRONT + 0.05))
    high = lambda p: float(ground(p[0], p[1]))
    dug = sum(move(f, (P["dig"] + 14 + 44 * i, 0), (P["dig"] + 24 + 44 * i, 1)) for i in range(3)) / 3
    back = move(f, (P["fill"] + 6, 0), (P["fill"] + 58, 1))
    press = move(f, (P["fill"] + 76, 0), (P["fill"] + 84, 0.55), (P["fill"] + 92, 0.55), (P["fill"] + 100, 1))
    depth = 0.176 * dug * (1 - back) - 0.022 * back * (1 - press) + 0.006 * press
    heap = move(f, (P["dig"] + 30, 0), (P["dig"] + 40, 0.34), (P["dig"] + 74, 0.34), (P["dig"] + 84, 0.68), (P["dig"] + 118, 0.68), (P["dig"] + 128, 1)) * (1 - back)
    wet = move(f, (P["water"] + 22, 0), (P["water"] + 70, 1), (P["wait"], 1), (P["end"] - 30, 0.0))
    c["soil"].draw(put, M, depth, heap, wet)

    # The plant travels in the hands: bucket, above the hole, out of its pot, into the hole.
    bx, by = BUCKET
    floor = high(BUCKET)
    x = move(f, (P["loosen"] - 26, bx), (P["loosen"] + 6, 0.0))
    y = move(f, (P["loosen"] - 26, by), (P["loosen"] + 6, CROWN[1]))
    z = move(f, (0, floor + 0.42), (28, floor + 0.215), (P["loosen"] - 44, floor + 0.215), (P["loosen"] - 22, floor + 0.44), (P["loosen"] + 8, base + 0.27), (P["loosen"] + 20, base + 0.35), (P["loosen"] + 32, base + 0.35), (P["loosen"] + 42, base + 0.27), (P["level"] + 6, base + 0.27), (P["level"] + 36, base + 0.004))
    grow = move(f, (P["wait"], 1), (P["end"] - 24, 1.6))
    bl = move(f, (P["wait"] + 4, 0.55), (P["end"] - 24, 1))
    leaf, bloom = Bag(), Bag()
    a, b = daisy(grow, bl)
    for src, dst in ((a, leaf), (b, bloom)):
        carry(dst, src, (x, y, z))
    wood, clay, steel, paint, water, drops, crumbs = (Bag() for _ in range(7))
    ball, roots = rootball(move(f, (P["loosen"] + 40, 0), (P["loosen"] + 72, 1)))
    if f >= P["loosen"] + 8:
        carry(crumbs, ball, (x, y, z))
        carry(wood, roots, (x, y, z))
    carry(wood, newroots(move(f, (P["wait"] + 6, 0), (P["end"] - 20, 1))), (0, 0, 0))

    if busy:
        # The pot is pulled off and set aside.
        t0 = P["loosen"]
        # The plant is lifted, the pot goes down until it is clear of the roots, then aside.
        pp = np.array([move(f, (t0 + 20, x), (t0 + 34, POT[0])), move(f, (t0 + 18, y), (t0 + 30, POT[1])),
                       move(f, (t0 + 8, base + 0.27), (t0 + 20, base + 0.165), (t0 + 28, base + 0.20), (t0 + 36, high(POT) + POT_H + 0.008))])
        if f < t0 + 8:
            pp = np.array([x, y, z])
        tilt = move(f, (t0 + 14, 0), (t0 + 24, 0.18), (t0 + 34, 0))
        carry(clay, c["pot"], pp, turn("y", tilt))

        # Bucket with water, bubbles while the pot soaks.
        b, w = bucket(0.15 + 0.022 * move(f, (18, 0), (30, 1), (t0 - 44, 1), (t0 - 30, 0)))
        carry(steel, b, (bx, by, floor)); carry(water, w, (bx, by, floor))
        if 28 < f < t0 - 44:
            rng = np.random.default_rng(3)
            n = 26
            ph, ang = (rng.random(n) + f / rng.uniform(14, 26, n)) % 1, rng.uniform(0, TAU, n)
            r = rng.uniform(0.122, 0.142, n)
            balls(drops, np.stack([bx + r * np.cos(ang), by + r * np.sin(ang), np.full(n, floor + 0.173)], -1), 0.0065 * np.sin(np.pi * ph) * np.clip(1.2 - (f - 30) / 110, 0.15, 1), lin("#dceff6"), a=5, b=8)

        # Three trowels of soil.
        s0 = P["dig"]
        i = int(np.clip((f - s0) // 44, 0, 2)); g = f - s0 - 44 * i
        # The way back from the heap runs into the next scoop, so it is counted over all three.
        sx = move(f - s0, (41, -0.05), (51, 0.06), (85, 0.06), (95, 0.0))
        side = max(move(f - s0 - 44 * j, (24, 0), (36, 1), (41, 1), (51 if j < 2 else 60, 0)) for j in range(3))
        lift = move(g, *((2, 0.16), (14, -0.165)) if i == 0 else ((6, 0.15), (15, -0.165)), (17, -0.165), (30, 0.15), (41, 0.15), (52, 0.16 if i == 2 else 0.15))
        tip = max(move(f - s0 - 44 * j, (34, 0), (40, 1), (51, 0)) for j in range(3))
        away = max(move(f, (s0 - 16, 1.0), (s0 + 2, 0)), move(f, (s0 + 128, 0), (s0 + 146, 1.0)))
        dig = np.array([sx * (1 - side) + (HEAP[0] - 0.08) * side, (HOLE[1] - 0.012) * (1 - side) + HEAP[1] * side, base + lift])
        still = np.array([*TROWEL, high(TROWEL) - 0.085])
        tp = dig * (1 - away) + still * away + np.array([0, 0, 0.16 * np.sin(np.pi * away)])
        rot = turn("y", (0.25 * side + 1.15 * tip) * (1 - away) + 0.22 * away) @ turn("x", (-0.16 - 0.5 * side * (1 - tip)) * (1 - away))
        st, wd = c["trowel"]
        carry(steel, st, tp, rot); carry(wood, wd, tp, rot)
        haft = tp + rot @ np.array([0, 0.012, 0.262])
        load = move(g, (15, 0), (20, 1), (36, 1), (41, 0)) if s0 < f < s0 + 132 else 0
        if load > 0.02:
            rng = np.random.default_rng(7 + i)
            q = np.stack([rng.normal(0, 0.020, 50), -0.018 + rng.normal(0, 0.012, 50), rng.uniform(0.02, 0.12, 50)], -1)
            balls(crumbs, q @ rot.T + tp + tip * np.array([0, 0, -0.10]), rng.uniform(0.010, 0.022, 50) * load, vary(rng, lin("#4d3828"), 50, 0.04, 0.2), a=5, b=8, rough=0.4)

        # A cane across the hole: the crown has to sit exactly at the level of the ground.
        l0 = P["level"]
        k = move(f, (l0 + 44, 0), (l0 + 60, 1), (l0 + 78, 1), (l0 + 94, 0))
        mid = np.array([*CANE, high(CANE) + 0.012]) * (1 - k) + np.array([0, FRONT - 0.012, base + 0.013]) * k + np.array([0, 0, 0.30 * np.sin(np.pi * k)])
        ang = 0.87 * (1 - k)
        d = np.array([np.cos(ang), np.sin(ang), 0])
        q = mid + np.array([-0.36, 0, 0.36])[:, None] * d
        tubes(wood, q[None], 0.0075, 0.0075, lin("#d8b56a"), m=12)
        balls(wood, q[0] + np.outer(np.array([0.09, 0.24, 0.48, 0.63]), d), 0.0092, lin("#b98f45"), a=6, b=10)

    # Soil goes back under the hands.
    if 0 < back < 1:
        rng = np.random.default_rng(23)
        n = 230
        t0 = rng.uniform(0, 0.8, n); k = np.clip((back - t0) / 0.2, 0, 1)
        a0 = rng.uniform(0, TAU, n)
        ziel = np.stack([HOLE[0] + 0.14 * np.cos(a0), HOLE[1] + np.abs(0.1 * np.sin(a0)), np.full(n, base - 0.10 + 0.1 * back)], -1)
        von = np.stack([HEAP[0] + rng.normal(0, 0.05, n), HEAP[1] + rng.normal(0, 0.05, n), np.full(n, base + 0.10 * (1 - back))], -1)
        q = von * (1 - k[:, None]) + ziel * k[:, None] + np.array([0, 0, 0.35]) * (k * (1 - k))[:, None]
        ok = (k > 0.01) & (k < 0.99)
        if ok.any():
            balls(crumbs, q[ok], (0.007 + 0.014 * rng.random(n) ** 2)[ok], vary(rng, lin("#4d3828"), n, 0.04, 0.2)[ok], a=4, b=6, rough=0.45)

    # Water, then mulch.
    if busy:
        g = f - P["water"]
        away = move(g, (-3, 1), (12, 0), (66, 0), (82, 1))
        tilt = move(g, (6, 0), (20, 0.62), (58, 0.62), (68, 0))
        body, mouth, d = c["can"]
        rot = turn("z", 0.80 * (1 - away)) @ turn("y", -tilt)  # from behind, past the pot, to the foot of the plant
        cp = np.array([HOLE[0] + 0.40, HOLE[1] + 0.41, base + 0.17]) * (1 - away) + np.array([*CAN, high(CAN)]) * away + np.array([0, 0, 0.12 * np.sin(np.pi * away)])
        carry(paint, body, cp, rot)
        bow = cp + rot @ np.array([0.080, 0, 0.196])
        if 16 < g < 64:
            rng = np.random.default_rng(31)
            n = 340
            life = 13.0
            ph = (rng.random(n) + g / life) % 1
            born = g - ph * life
            ok = (born > 17) & (born < 57)
            u = rot @ d
            start = rot @ mouth + cp + rng.normal(0, 0.012, (n, 3))
            v = u * 0.22 + rng.normal(0, 0.05, (n, 3))
            q = start + v * ph[:, None] + np.array([0, 0, -1.0]) * (0.52 * ph ** 2)[:, None]
            ok &= q[:, 2] > base + 0.004
            if ok.any():
                balls(drops, q[ok], np.tile([0.0032, 0.0032, 0.0095], (ok.sum(), 1)), lin("#bfe0ee"), a=5, b=6)
    g = f - P["mulch"]
    if g > 0:
        m = c["chips"]
        t0 = m["land"] * 56
        k = np.clip((g - t0) / 8, 0, 1)
        ok = k > 0
        if ok.any():
            q = np.stack([m["xy"][:, 0], m["xy"][:, 1], c["soil"].height(m["xy"][:, 0], m["xy"][:, 1], depth, heap) + 0.010 + m["rise"] * m["land"] + 0.20 * (1 - k ** 2)], -1)
            age = move(f, (P["wait"], 0), (P["end"], 0.35))
            blades(wood, q[ok], (m["az"] + 5 * (1 - k))[ok], (m["tilt"] * (1 + 4 * (1 - k)))[ok], m["size"][ok] * 1.5, m["size"][ok] * 0.75, 0.25, prof=strap, c0=mix(m["tone"], lin("#5d4a38"), age)[ok], nu=3, nv=1, roll=m["tilt"][ok])
    for name, bag, mat in (("leaf", leaf, "leaf"), ("bloom", bloom, "bloom"), ("wood", wood, "wood"), ("clay", clay, "clay"), ("steel", steel, "steel"), ("paint", paint, "paint"), ("waterline", water, "water"), ("drops", drops, "drop"), ("loose", crumbs, "soil")):
        put(name, bag, M[mat])
    if not busy:
        return

    # ---- his two hands
    A = np.array
    here = A([x, y, z])
    rim = lambda s: here + A([s * 0.132, 0.0, 0.005])                          # both hands at the rim of the pot
    flank = lambda s, h: here + A([s * 0.122, 0.01, -0.055 + h])               # at the ball of roots
    wave = 0.030 * np.sin((f - P["loosen"]) * 0.5) * move(f, (P["loosen"] + 40, 0), (P["loosen"] + 46, 1), (P["loosen"] + 72, 1), (P["loosen"] + 78, 0))
    low = move(f, (P["level"] + 14, 0), (P["level"] + 34, 1))                  # near the ground the hands slide up to the stems
    ball_ = lambda s: flank(s, s * wave) + A([-s * 0.030, 0.02, 0.105]) * low
    grab = lambda p, s: p - A([s * 0.004, -0.028, 0.0])
    F, T = P["fill"], P["water"]
    sweep = lambda s, ph: (1 - np.cos((f - F - 6 - ph) / 52 * TAU * 3)) / 2
    shove = lambda s, ph: (A([0.50, -0.34, base + 0.13]) if s > 0 else A([-0.27, -0.56, base + 0.07])) * (1 - sweep(s, ph)) + A([s * 0.15, -0.63, base + 0.07]) * sweep(s, ph)
    dent = move(f, (F + 66, 0.09), (F + 76, 0), (F + 84, 0), (F + 88, 0.05), (F + 92, 0.05), (F + 96, 0), (F + 104, 0), (F + 112, 0.07))
    flat = lambda s: A([s * 0.125, HOLE[1] + 0.045, base + 0.034 - depth * 0.5 + dent])
    sprinkle = lambda s: A([s * 0.14 + 0.05 * np.sin(f * 0.20 + s), HOLE[1] + 0.06 + 0.045 * np.cos(f * 0.20 + s), base + 0.255 + 0.012 * np.sin(f * 0.9 + s)])
    cane = lambda u: mid + d_ * u + A([0, 0.03, 0.022])
    d_ = A([np.cos(ang), np.sin(ang), 0])
    IN = lambda s: (-s * 1.0, -0.1, -0.15)
    FW = lambda s: (-s * 0.12, -0.75, -0.65)
    FLOOR = (0, -0.25, -1.0)
    s0, lo, le, mu = P["dig"], P["loosen"], P["level"], P["mulch"]
    lean = A([-0.27, -0.52, base + 0.036])
    behind, over = here + A([0.0, 0.18, 0.10]), A([-0.32, -0.36, base + 0.24])  # around the bucket, not through it
    left = path(f, (0, rim(-1), DOWN, IN(-1), 0.35), (34, rim(-1), DOWN, IN(-1), 0.35), (43, behind, DOWN, IN(-1), 0.2), (50, over, FW(-1), FLOOR, 0.1), (60, lean, FW(-1), FLOOR, 0.1), (lo - 62, lean, FW(-1), FLOOR, 0.1), (lo - 56, over, FW(-1), FLOOR, 0.1), (lo - 50, behind, DOWN, IN(-1), 0.2), (lo - 44, rim(-1), DOWN, IN(-1), 0.35),
                (lo + 6, rim(-1), FW(-1), IN(-1), 0.35), (lo + 14, here + A([-0.040, 0.03, 0.045]), FW(-1), IN(-1), 0.75), (lo + 32, here + A([-0.040, 0.03, 0.045]), FW(-1), IN(-1), 0.75), (lo + 40, ball_(-1), FW(-1), IN(-1), 0.35),
                (le + 36, ball_(-1), FW(-1), IN(-1), 0.35), (le + 45, cane(-0.20), FW(-1), FLOOR, 0.75), (le + 94, cane(-0.20), FW(-1), FLOOR, 0.75), (F + 20, shove(-1, 6), FW(-1), (0.8, -0.2, -0.5), 0.3), (F + 58, shove(-1, 6), FW(-1), (0.8, -0.2, -0.5), 0.3),
                (F + 68, flat(-1), FW(-1), FLOOR, 0.1), (F + 108, flat(-1), FW(-1), FLOOR, 0.1), (F + 120, KNEE[0], (0.1, -1, -0.45), FLOOR, 0.2), (mu - 10, KNEE[0], (0.1, -1, -0.45), FLOOR, 0.2),
                (mu + 2, sprinkle(-1), FW(-1), FLOOR, 0.5), (mu + 48, sprinkle(-1), FW(-1), FLOOR, 0.5), (mu + 64, KNEE[0], (0.1, -1, -0.45), FLOOR, 0.2))
    right = path(f, (0, rim(1), DOWN, IN(1), 0.35), (34, rim(1), DOWN, IN(1), 0.35), (s0 - 18, grab(haft, 1), FW(1), IN(1), 0.95), (s0 + 146, grab(haft, 1), FW(1), IN(1), 0.95), (lo - 44 + 24, rim(1), DOWN, IN(1), 0.35) if False else (lo - 2, rim(1), FW(1), IN(1), 0.35),
                 (lo + 8, pp + A([0.13, 0.01, -0.02]), FW(1), IN(1), 0.35), (lo + 36, pp + A([0.13, 0.01, -0.02]), FW(1), IN(1), 0.35), (lo + 44, ball_(1), FW(1), IN(1), 0.35),
                 (le + 36, ball_(1), FW(1), IN(1), 0.35), (le + 58, cane(0.20), FW(1), FLOOR, 0.75), (le + 79, cane(0.20), FW(1), FLOOR, 0.75), (F + 7, shove(1, 0), FW(1), (-0.8, -0.2, -0.5), 0.3), (F + 58, shove(1, 0), FW(1), (-0.8, -0.2, -0.5), 0.3),
                 (F + 68, flat(1), FW(1), FLOOR, 0.1), (F + 100, flat(1), FW(1), FLOOR, 0.1), (T - 3, bow + A([0, 0.02, 0.028]), FW(1), FLOOR, 0.85), (T + 82, bow + A([0, 0.02, 0.028]), FW(1), FLOOR, 0.85),
                 (mu + 6, sprinkle(1), FW(1), FLOOR, 0.5), (mu + 48, sprinkle(1), FW(1), FLOOR, 0.5), (mu + 64, KNEE[1], (-0.1, -1, -0.45), FLOOR, 0.2))
    person(put, c["G"], left, right, upright=move(f, (mu + 46, 0), (mu + 66, 1)))


def _scaled(bag, s):
    out = Bag()
    v, f, c = bag.arrays()
    out.add(v * max(s, 1e-3), f, c)
    return out


# ---------------------------------------------------------------- film two: tulip bulbs
BULB = dict(dig=0, set=96, cover=192, winter=276, end=444)
ROW = np.array([-0.42, -0.21, 0.0, 0.21, 0.42])


def bulb_prepare(M, scene):
    stage(M, scene, 9.9)
    return dict(scene=scene, soil=Soil(0.56), spade=spade(), M=M)


def bulb_step(M, c, f):
    scene, put, P = c["scene"], c["scene"].put, BULB
    month = move(f, (P["winter"], 10.2), (P["end"], 15.98)) if f > P["winter"] else 10.2
    dug = sum(move(f, (14 + 34 * i, 0), (22 + 34 * i, 1)) for i in range(2)) / 2
    back = move(f, (P["cover"] + 4, 0), (P["cover"] + 56, 1))
    depth = 0.172 * dug * (1 - back) - 0.008 * back
    heap = move(f, (24, 0), (34, 0.5), (58, 0.5), (68, 1)) * (1 - back)
    t = month % 12
    scene.colours(M, t)
    s = scene.snow_at(t)
    for node, share in scene.SNOW:
        node.outputs[0].default_value = s * share
    c["soil"].draw(put, M, depth, heap)
    g0 = ground(ROW, np.full(5, FRONT))
    leaf, bloom, wood, steel, crumbs, snow = (Bag() for _ in range(6))
    size = 0.031
    z = g0 - 0.172 + size * 1.22
    k = np.array([move(f, (P["set"] + 4 + 12 * i, 0), (P["set"] + 24 + 12 * i, 1)) for i in range(5)])
    ok = k > 0
    lift = (1 - k) * 0.62
    if ok.any():
        p = np.stack([ROW, np.full(5, FRONT + 0.006), z + lift], -1)
        balls(wood, p[ok], np.tile([size, size * 0.85, size * 1.25], (ok.sum(), 1)), lin("#8a4f27"), lin("#d39a5c"), a=12, b=20,
              shape=lambda h: np.where(h > 0.55, 1 - 0.86 * (np.clip(h - 0.55, 0, 1) / 0.45) ** 1.2, 1.0) * (0.86 + 0.14 * np.clip(h * 4, 0, 1)))
        root = move(f, (P["winter"], 0), (P["winter"] + 40, 1))
        if root > 0.02:
            rng = np.random.default_rng(5)
            n = 5 * 14
            q = np.repeat(p, 14, 0) - [0, 0, size * 1.05]
            az = rng.uniform(np.pi, TAU, n)
            path = stalk(q, az, -1.1 + rng.normal(0, 0.25, n), root * rng.uniform(0.05, 0.10, n), rng.normal(0, 0.8, n), 9, 0.01)
            path[..., 1] = np.minimum(path[..., 1], FRONT - 0.004)
            tubes(wood, path, 0.0018, 0.0007, lin("#efe4cb"), lin("#cdb893"), 4)
        up = move(month, (12.4, 0.05), (14.0, 1)) if month > 11.2 else 0
        if up > 0.02:
            path = stalk(p + [0, -0.008, size * 1.0], 0, np.pi / 2, up * (0.176 - size * 2.2), 0, 7)  # in front of the rough cut, so that it stays whole
            over = move(month, (13.5, 0), (14.1, 1))
            if over > 0.02:  # up over the edge to the leaves
                u = np.linspace(0.25, 1, 4)[None, :, None] * over
                path = np.concatenate([path, path[:, -1:] + u * [0, 0.043, 0] + np.sin(u * np.pi / 2) * [0, 0, 0.024]], 1)
            tubes(leaf, path, size * 0.27, size * 0.19, lin("#f2eed2"), lin("#a9c46a"), 10)
            balls(leaf, path[:, -1], np.tile([size * 0.19, size * 0.19, size * 0.5], (5, 1)), lin("#a9c46a"), lin("#a9c46a"), a=10, b=8)  # a pointed tip
    if month > 13:
        plants.tulip(leaf, bloom, t, ROW)
    if f < 92:
        i = int(np.clip(f // 34, 0, 1)); g = f - 34 * i
        sx = move(f, (31, -0.2), (41, 0.2))
        side = max(move(f, (20, 0), (28, 1), (31, 1), (41, 0)), move(f, (54, 0), (62, 1), (65, 1), (82, 0)))
        lift = move(f, (2, 0.34), (13, -0.165), (15, -0.165), (24, 0.20), (31, 0.20), (39, 0.22), (47, -0.165), (49, -0.165), (58, 0.20), (65, 0.20), (74, 0.34))
        tip = max(move(f, (26, 0), (31, 1), (40, 0)), move(f, (60, 0), (65, 1), (74, 0)))
        enter = move(f, (68, 0), (90, 1.0))
        place = np.array([sx * (1 - side) + (HEAP[0] - 0.06) * side, (HOLE[1] - 0.012) * (1 - side) + HEAP[1] * side, float(g0[2]) + lift + enter * 0.9])
        rot = turn("y", 0.25 * side + 1.15 * tip) @ turn("x", -0.16 - 0.5 * side * (1 - tip))
        st, wd = c["spade"]
        carry(steel, st, place, rot); carry(wood, wd, place, rot)
        load = move(g, (13, 0), (17, 1), (27, 1), (31, 0))
        if load > 0.02:
            rng = np.random.default_rng(7 + i)
            q = np.stack([rng.normal(0, 0.026, 60), -0.022 + rng.normal(0, 0.014, 60), rng.uniform(0.03, 0.15, 60)], -1)
            balls(crumbs, q @ rot.T + place + tip * np.array([0, 0, -0.1]), rng.uniform(0.010, 0.024, 60) * load, vary(rng, lin("#4d3828"), 60, 0.04, 0.2), a=5, b=8, rough=0.4)
    if 0 < back < 1:
        rng = np.random.default_rng(23)
        n = 260
        t0 = rng.uniform(0, 0.8, n); k = np.clip((back - t0) / 0.2, 0, 1)
        ziel = np.stack([rng.uniform(-0.48, 0.48, n), HOLE[1] + rng.uniform(0, 0.12, n), np.full(n, -0.10 + 0.1 * back)], -1)
        von = np.stack([HEAP[0] + rng.normal(0, 0.05, n), HEAP[1] + rng.normal(0, 0.05, n), np.full(n, 0.10 * (1 - back))], -1)
        q = von * (1 - k[:, None]) + ziel * k[:, None] + np.array([0, 0, 0.8]) * (k * (1 - k))[:, None]
        ok = (k > 0.01) & (k < 0.99)
        if ok.any():
            balls(crumbs, q[ok], (0.007 + 0.014 * rng.random(n) ** 2)[ok], vary(rng, lin("#4d3828"), n, 0.04, 0.2)[ok], a=4, b=6, rough=0.45)
    if s > 0.01:
        x, y = np.meshgrid(np.linspace(-W + 0.004, W - 0.004, 200), np.linspace(FRONT + 0.004, REAR - 0.004, 100), indexing="ij")
        q = np.stack([x * 6, y * 6, 0 * x], -1)
        zz = ground(x, y) + 0.006 + 0.075 * s * (0.75 + 0.35 * fbm(q, 3, 40)) - 0.045 * (1 - s) * (0.6 + 0.9 * fbm(q * 0.7, 3, 44)) - scene.thin(s)
        scene.snowcap(snow, x, y, zz)
    for name, bag, mat in (("leaf", leaf, "leaf"), ("bloom", bloom, "bloom"), ("wood", wood, "wood"), ("steel", steel, "steel"), ("loose", crumbs, "soil"), ("snow", snow, "snow")):
        put(name, bag, M[mat])


def _thuja(name):
    def call(*a):
        import thuja
        return getattr(thuja, name)(*a)
    return call


SHOTS = dict(planting=(plant_prepare, plant_step), planted=(lambda M, s: plant_prepare(M, s, True), plant_step), bulbs=(bulb_prepare, bulb_step), thuja=(_thuja("prepare"), _thuja("step")))
