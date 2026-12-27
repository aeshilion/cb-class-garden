"""The gardener: an own small figure of overlapping rounded shapes that Blender melts into one body per piece of clothing.
Hands wear gloves. The figure faces the viewer (-y); all lengths are metres of a 1.70 m adult."""
import numpy as np
from mesh import *

UPPER, FORE, THIGH, SHIN = 0.285, 0.255, 0.43, 0.42


def loft(bag, pts, radii, col, m=16, flat=1.0, side=None, ends=True):
    """A closed rounded shape along a line; flat squeezes it across side."""
    p, r = np.asarray(pts, float), np.asarray(radii, float)
    k = 7
    s = np.linspace(0, len(p) - 1, (len(p) - 1) * k + 1)
    i = np.clip(s.astype(int), 0, len(p) - 2); f = (s - i)[:, None]
    # Catmull-Rom keeps joints soft.
    q = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    a, b, c, d = q[i], q[i + 1], q[i + 2], q[i + 3]
    line = 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - a - 3 * c + d) * f ** 3)
    rad = np.interp(s, np.arange(len(r)), r)
    t = unit(np.gradient(line, axis=0))
    if ends:
        h = np.linspace(0, np.pi / 2, 6)[:-1]
        line = np.concatenate([line[:1] - t[:1] * rad[0] * np.cos(h)[:, None], line, line[-1:] + t[-1:] * rad[-1] * np.sin(h + h[1])[:, None]])
        rad = np.concatenate([rad[0] * np.maximum(np.sin(h), 0.02), rad, rad[-1] * np.maximum(np.cos(h + h[1]), 0.02)])
        t = np.concatenate([np.repeat(t[:1], 5, 0), t, np.repeat(t[-1:], 5, 0)])
    ref = np.array([1.0, 0, 0]) if side is None else np.asarray(side, float)
    u = ref - (t @ ref)[:, None] * t
    bad = np.linalg.norm(u, axis=1) < 0.15
    u[bad] = np.cross(t[bad], [0, 1.0, 0])
    u = unit(u); v = np.cross(t, u)
    a = np.arange(m) / m * TAU
    ring = line[:, None] + rad[:, None, None] * (u[:, None] * np.cos(a)[None, :, None] + v[:, None] * flat * np.sin(a)[None, :, None])
    bag.grid(ring[None], np.asarray(col, float), close=True)


def bend(a, c, l1, l2, hint):
    """The joint between a and c, for bones l1 and l2, towards hint; also c, pulled in if it is out of reach."""
    a, c, hint = (np.asarray(x, float) for x in (a, c, hint))
    d = c - a; n = np.linalg.norm(d)
    if n > (l1 + l2) * 0.995:
        d = d / n * (l1 + l2) * 0.995; c = a + d; n = np.linalg.norm(d)
    e = d / n
    x = (n * n + l1 * l1 - l2 * l2) / (2 * n)
    h = hint - (hint @ e) * e
    return a + e * x + unit(h) * np.sqrt(max(l1 * l1 - x * x, 0)), c


def glove(bag, wrist, along_, palm, grip, mirror, col, spread=0.0):
    """Palm points where the hand works; grip 0 is a flat hand, 1 a fist."""
    y = unit(np.asarray(along_, float)); z = unit(np.asarray(palm, float) - (np.asarray(palm, float) @ y) * y); x = np.cross(y, z) * mirror
    w = np.asarray(wrist, float)
    at = lambda a, b, c: w + x * a + y * b + z * c
    loft(bag, [at(0, -0.055, 0), at(0, -0.02, 0), at(0, 0.03, 0.002), at(0.0, 0.075, 0.004)], [0.036, 0.031, 0.042, 0.040], col, 18, 0.52, x)
    loft(bag, [at(0, -0.075, 0), at(0, -0.05, 0)], [0.043, 0.038], col, 18, 0.9, x)
    for i, (o, ln) in enumerate(((-0.030, 0.062), (-0.010, 0.070), (0.011, 0.066), (0.031, 0.052))):
        p, ang = at(o, 0.078, 0.004), 0.12 + 0.12 * grip
        line = [at(o * 0.95, 0.055, 0.002), p]
        o2 = o * spread * 0.5
        for seg in (0.46, 0.32, 0.26):
            ang += grip * 1.05 * (1.1 if seg > 0.4 else 1.0)
            p = p + (y * np.cos(ang) + z * np.sin(ang) + x * o2 * 8) * ln * seg * 1.15
            line.append(p)
        loft(bag, line, [0.0125, 0.0125, 0.012, 0.0112, 0.0098], col, 10, 1.0, x)
    t = 0.35 + 0.65 * grip
    loft(bag, [at(-0.022, 0.012, 0.006), at(-0.046, 0.038, 0.014 + 0.012 * t), at(-0.046 + 0.018 * t, 0.066, 0.024 + 0.022 * t), at(-0.036 + 0.030 * t, 0.086, 0.028 + 0.028 * t)], [0.017, 0.0145, 0.0128, 0.0105], col, 10, 1.0, y)


def gardener(pelvis, neck, hands, knees, feet, look, twist=0.0):
    """hands: two dicts (left = -x of the picture first) with at, along, palm, grip. Returns the pieces of clothing by name."""
    P, N = np.asarray(pelvis, float), np.asarray(neck, float)
    up = unit(N - P)
    side = unit(np.array([np.cos(twist), np.sin(twist), 0.0])); side = unit(side - (side @ up) * up)
    front = np.cross(up, side) * -1  # towards the viewer
    front = front if front[1] < 0 else -front
    parts = {k: Bag() for k in ("shirt", "trousers", "apron", "glove", "skin", "hat", "band", "sole", "hair")}
    white = np.ones(3)
    s = parts["shirt"]
    L = np.linalg.norm(N - P)
    loft(s, [P + up * 0.02, P + up * L * 0.32 - front * 0.012, P + up * L * 0.62 - front * 0.035, P + up * L * 0.86 - front * 0.035, N - up * 0.01 - front * 0.01], [0.150, 0.142, 0.160, 0.150, 0.066], white, 24, 0.70, side)
    loft(s, [N - up * 0.03, N + up * 0.018 + front * 0.008], [0.060, 0.056], white, 18, 1.0, side)
    out = {}
    for i, sg in enumerate((-1, 1)):
        h = hands[i]
        sh = N - up * 0.075 + side * sg * 0.165 - front * 0.008
        w = np.asarray(h["at"], float) - unit(np.asarray(h["along"], float)) * 0.06
        el, w = bend(sh, w, UPPER, FORE, side * sg * 0.75 - front * 0.55 - np.array([0, 0, 0.25]))
        loft(s, [N - up * 0.06 + side * sg * 0.08 - front * 0.015, sh, (sh + el) / 2, el], [0.070, 0.066, 0.053, 0.049], white, 16)
        cuff = el + (w - el) * 0.34
        loft(s, [el, cuff], [0.048, 0.050], white, 16)
        loft(s, [cuff - (w - el) * 0.05, cuff + (w - el) * 0.02], [0.054, 0.054], white, 16)
        loft(parts["skin"], [el, (el + w) / 2, w], [0.036, 0.036, 0.026], white, 14)
        glove(parts["glove"], w, h["along"], h["palm"], h.get("grip", 0.3), sg, white, h.get("spread", 0.3))
        hip = P + side * sg * 0.088
        kn, ft = np.asarray(knees[i], float), np.asarray(feet[i], float)
        loft(parts["trousers"], [P + side * sg * 0.04 + up * 0.03, hip, (hip + kn) / 2 + np.array([0, 0, 0.012]), kn], [0.115, 0.104, 0.082, 0.066], white, 18)
        shin = ft - kn
        loft(parts["trousers"], [kn, kn + shin * 0.55], [0.066, 0.060], white, 18)
        toe = unit(np.asarray(h.get("toe", unit(shin * [1, 1, 0.0]) if np.linalg.norm(shin[:2]) > 0.2 else [0, -1, 0]), float))
        out[sg] = toe
        loft(parts["sole"], [kn + shin * 0.42, ft - unit(shin) * 0.03], [0.064, 0.050], white, 18)
        loft(parts["sole"], [ft - toe * 0.02, ft + toe * 0.09, ft + toe * 0.17], [0.050, 0.047, 0.040], white, 16, 0.85, np.cross(toe, [0, 0, 1.0]))
    # The apron hangs from the chest over the lap.
    g = 14
    u = np.linspace(0, 1, 26)
    lap = (np.asarray(knees[0], float) + np.asarray(knees[1], float)) / 2
    top, mid, low = P + up * L * 0.74 + front * 0.108, P + up * L * 0.18 + front * 0.128, lap + np.array([0, -0.02, 0.075])
    q = [top, P + up * L * 0.45 + front * 0.118, mid, (mid + low) / 2 + np.array([0, -0.01, 0.03]), low, low + np.array([0, -0.05, -0.07])]
    q = np.array(q); s_ = np.linspace(0, len(q) - 1, 40); line = np.stack([np.interp(s_, np.arange(len(q)), q[:, j]) for j in range(3)], -1)
    for _ in range(6):
        line[1:-1] = (line[:-2] + line[2:] + 2 * line[1:-1]) / 4
    wide = np.interp(s_, [0, 1, 1.4, 2, 5], [0.085, 0.12, 0.165, 0.185, 0.20])
    v = np.linspace(-1, 1, 21)
    nrm = unit(np.cross(np.gradient(line, axis=0), side)); nrm = nrm * np.where(nrm @ front < 0, -1, 1)[:, None]
    for off in (0.0, 0.006):
        pts = line[:, None] + side * (wide[:, None] * v)[..., None] + nrm[:, None] * (off - 0.055 * np.abs(v) ** 2.2 + 0.006 * np.sin(v * 9 + s_[:, None]))[..., None]
        parts["apron"].grid(pts[None], white)
    for sg in (-1, 1):
        a = top + side * sg * 0.075
        loft(parts["apron"], [a, N - up * 0.06 + side * sg * 0.085 + front * 0.066, N - up * 0.005 + side * sg * 0.080 - front * 0.02, N - up * 0.10 + side * sg * 0.05 - front * 0.135], [0.011] * 4, white, 8, 0.4, side)
    # Head under a straw hat.
    f = unit(np.asarray(look, float)); hs = unit(np.cross(f, [0, 0, 1.0])); hu = np.cross(hs, f)
    if hu[2] < 0: hu = -hu
    H = N + up * 0.05 + np.array([0, 0, 0.075]) + front * 0.03
    k = parts["skin"]
    loft(k, [N - up * 0.02, H - hu * 0.05], [0.050, 0.050], white, 16)
    loft(k, [H - hu * 0.070 + f * 0.030, H - hu * 0.01 + f * 0.012, H + hu * 0.055], [0.052, 0.076, 0.074], white, 22, 1.12, hs)
    loft(k, [H + f * 0.088 + hu * 0.012, H + f * 0.106 - hu * 0.020], [0.009, 0.0135], white, 12)
    for sg in (-1, 1):
        loft(k, [H + hs * sg * 0.079 + hu * 0.012 - f * 0.006, H + hs * sg * 0.079 - hu * 0.022], [0.013, 0.010], white, 10, 0.6, f)
        loft(k, [H + hs * sg * 0.034 + f * 0.070 - hu * 0.022, H + hs * sg * 0.040 + f * 0.062 - hu * 0.034], [0.018, 0.016], white, 12)
    loft(parts["hair"], [H + hs * -0.082 + hu * 0.03 - f * 0.02, H - f * 0.075 - hu * 0.005, H + hs * 0.082 + hu * 0.03 - f * 0.02], [0.022, 0.034, 0.022], white, 14)
    loft(parts["hair"], [H - f * 0.085 - hu * 0.035, H - f * 0.095 - hu * 0.050], [0.036, 0.034], white, 14)
    hatup = unit(hu - f * 0.10)
    C = H + hu * 0.050
    a = np.arange(56) / 56 * TAU
    fx, fy = hs, unit(np.cross(hatup, hs))
    prof = [(0.200, -0.020), (0.196, -0.014), (0.150, 0.000), (0.100, 0.010), (0.092, 0.022), (0.088, 0.060), (0.078, 0.092), (0.045, 0.106), (0.001, 0.108)]
    def ring(r, z, wob=0.0):
        zz = z + wob * np.sin(a * 2 + 0.6) * (r / 0.2) ** 3
        return C + fx * (r * np.cos(a))[:, None] + fy * (r * 1.06 * np.sin(a))[:, None] + hatup * np.broadcast_to(zz, a.shape)[:, None]
    straw = np.stack([ring(r, z, 0.014) for r, z in prof] + [ring(max(r - 0.004, 0.0005), z - 0.005, 0.014) for r, z in prof[::-1]])
    tone = np.ones((len(straw), 56, 3)) * (1 + 0.10 * np.sin(np.arange(len(straw)) * 2.4))[:, None, None] * (1 + 0.10 * np.sin(np.arange(56) * TAU / 56 * 28))[None, :, None]
    parts["hat"].grid(straw[None], (lin("#d9b566") * tone)[None], close=True)
    parts["band"].grid(np.stack([ring(0.0945, 0.018), ring(0.0915, 0.045)])[None], lin("#8c3b2c"), close=True)
    return parts


CLOTH = dict(shirt=("#dfe4e0", 0.9), trousers=("#4a5a6e", 0.92), apron=("#5d7a52", 0.9), glove=("#c98f4e", 0.75), skin=("#c58c69", 0.55), sole=("#5b4033", 0.7), hair=("#8d8f92", 0.8))


def materials(base):
    M = {}
    for name in ("shirt", "trousers", "apron", "glove", "skin", "hat", "band", "sole", "hair"):
        c, rough = CLOTH.get(name, ("#ffffff", 0.85))
        m = base("person-" + name, rough, 0, 0.35 if name in ("shirt", "trousers", "apron", "hat", "band") else 0.12, 260, snow=0, spec=0.25, sheen=0.25 if name in ("shirt", "apron") else 0)
        if name not in ("hat", "band"):  # melting drops the colours of the points
            col = next(n for n in m.node_tree.nodes if n.type == "ATTRIBUTE")
            rgb = m.node_tree.nodes.new("ShaderNodeRGB"); rgb.outputs[0].default_value = (*lin(c), 1)
            for l in list(col.outputs["Color"].links):
                m.node_tree.links.new(rgb.outputs[0], l.to_socket)
        if name == "skin":
            p = m.node_tree.nodes["Principled BSDF"]
            p.inputs["Subsurface Weight"].default_value, p.inputs["Subsurface Scale"].default_value = 0.15, 0.02
        M[name] = m
    return M


VOXEL = dict(shirt=0.009, trousers=0.010, glove=0.0035, skin=0.005, sole=0.008, hair=0.008)


def place(put, M, parts, offset=(0, 0, 0)):
    for name, bag in parts.items():
        if parts[name].v if hasattr(bag, "v") else True:
            ob = put("person-" + name, bag, M[name])
            ob.location = offset
            if name in VOXEL and not ob.modifiers:
                r = ob.modifiers.new("melt", "REMESH"); r.mode, r.voxel_size, r.use_smooth_shade = "VOXEL", VOXEL[name], True
                s = ob.modifiers.new("soft", "SMOOTH"); s.factor, s.iterations = 0.5, 7 if name != "glove" else 4


def kneel(l, r, look=None, grip=(0.3, 0.3), palm=((0.35, 0.0, -1), (-0.35, 0.0, -1)), along=((0.15, -0.5, -0.75), (-0.15, -0.5, -0.75)), y=0.0, spread=0.3):
    """Kneeling behind the work; body and head follow the hands."""
    l, r = np.asarray(l, float), np.asarray(r, float)
    m = (l + r) / 2
    sx = float(np.clip(m[0] * 0.42, -0.2, 0.2))
    low = float(np.clip((0.45 - m[2]) / 0.45, 0, 1))
    neck = np.array([sx, y - 0.33 - 0.10 * low, 0.74 - 0.075 * low])
    look = unit(m - (neck + [0, -0.03, 0.13]) + [0, -0.12, 0]) if look is None else look
    hands = [dict(at=l, along=along[0], palm=palm[0], grip=grip[0], spread=spread), dict(at=r, along=along[1], palm=palm[1], grip=grip[1], spread=spread)]
    return gardener((sx * 0.25, y + 0.02, 0.33), neck, hands, [(-0.15, y - 0.32, 0.075), (0.15, y - 0.32, 0.075)], [(-0.13, y + 0.10, 0.07), (0.13, y + 0.10, 0.07)], look, twist=sx * 0.7)
