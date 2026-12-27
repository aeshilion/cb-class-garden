"""The gardener: an own small figure of overlapping rounded shapes that Blender melts into one body per piece of clothing.
Hands wear gloves. The figure faces the viewer (-y); all lengths are metres of a 1.70 m adult."""
import bpy
import numpy as np
import man
from mesh import *

UPPER, FORE, THIGH, SHIN = 0.285, 0.255, 0.43, 0.42


def loft(bag, pts, radii, col, m=16, flat=1.0, side=None, ends=True, folds=0.0):
    """A closed rounded shape along a line; flat squeezes it across side, folds lays cloth in creases around it."""
    p, r = np.asarray(pts, float), np.asarray(radii, float)
    k = 26 if folds else 7
    s = np.linspace(0, len(p) - 1, (len(p) - 1) * k + 1)
    i = np.clip(s.astype(int), 0, len(p) - 2); f = (s - i)[:, None]
    # Catmull-Rom keeps joints soft.
    q = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    a, b, c, d = q[i], q[i + 1], q[i + 2], q[i + 3]
    line = 0.5 * (2 * b + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f ** 2 + (3 * b - a - 3 * c + d) * f ** 3)
    rad = np.interp(s, np.arange(len(r)), r)
    if folds:
        m = 48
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
    if folds:
        n = np.arange(len(rad))[:, None] / len(rad)
        rad = rad[:, None] * (1 + folds * (np.sin(n * 44 + 2.6 * np.sin(a[None] + 1.1)) + 0.6 * np.sin(n * 71 - 2.0 * np.sin(a[None] * 2 + 0.4)) * np.sin(n * np.pi)))
    else:
        rad = np.broadcast_to(rad[:, None], (len(rad), m))
    ring = line[:, None] + rad[..., None] * (u[:, None] * np.cos(a)[None, :, None] + v[:, None] * flat * np.sin(a)[None, :, None])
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


def glove(bag, wrist, along_, palm, grip, mirror, col, spread=0.0, elbow=None):
    """Palm points where the hand works; grip 0 is a flat hand, 1 a fist."""
    y = unit(np.asarray(along_, float)); z = unit(np.asarray(palm, float) - (np.asarray(palm, float) @ y) * y); x = np.cross(y, z) * mirror
    w = np.asarray(wrist, float)
    at = lambda a, b, c: w + x * a + y * b + z * c
    arm = -y if elbow is None else unit(np.asarray(elbow, float) - w)  # the cuff follows the forearm, not the fingers
    loft(bag, [w + arm * 0.052, w + (arm - y) * 0.011, at(0, 0.03, 0.002), at(0.0, 0.075, 0.004)], [0.036, 0.032, 0.042, 0.040], col, 18, 0.62, x)
    flat_ = unit(x - (x @ arm) * arm)
    loft(bag, [w + arm * 0.074, w + arm * 0.046], [0.041, 0.037], col, 18, 0.92, flat_)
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


def collar(bag, N, up, side, front):
    """A shirt collar, open at the throat: it stands around the neck and folds over into two points."""
    a = np.linspace(0.30, TAU - 0.30, 90); near = np.exp(-(np.minimum(a, TAU - a) - 0.30) / 0.42)
    prof = [(0.068, -0.030), (0.069, 0.006), (0.070, 0.028), (0.074, 0.032), (0.079, 0.026), (0.088, 0.002), (0.092, -0.012)]
    rows = []
    for i, (r, z) in enumerate(prof):
        drop = max(0, i - 3) / 3
        open_ = 1 + 0.10 * near * drop
        zz = z - 0.034 * near * drop - 0.012 * near - 0.010 * np.cos(a) + 0.004
        rows.append(N + (side * np.sin(a)[:, None] + front * np.cos(a)[:, None] * 1.06) * (r * open_)[:, None] + up * zz[:, None] + front * (0.012 * near * drop)[:, None])
    bag.grid(np.stack(rows)[None], np.ones(3))


def gardener(pelvis, neck, hands, knees, feet, look, twist=0.0):
    """hands: two dicts (left = -x of the picture first) with at, along, palm, grip. Returns the pieces of clothing by name."""
    P, N = np.asarray(pelvis, float), np.asarray(neck, float)
    up = unit(N - P)
    side = unit(np.array([np.cos(twist), np.sin(twist), 0.0])); side = unit(side - (side @ up) * up)
    front = np.cross(up, side) * -1  # towards the viewer
    front = front if front[1] < 0 else -front
    parts = {k: Bag() for k in ("shirt", "trousers", "apron", "glove", "skin", "hat", "band", "sole", "collar", "strap")}
    white = np.ones(3)
    s = parts["shirt"]
    L = np.linalg.norm(N - P)
    loft(s, [P + up * 0.02, P + up * L * 0.32 - front * 0.012, P + up * L * 0.62 - front * 0.035, P + up * L * 0.86 - front * 0.035, N - up * 0.012 - front * 0.01], [0.146, 0.140, 0.158, 0.146, 0.064], white, 24, 0.70, side, folds=0.012)
    collar(parts["collar"], N - front * 0.012, up, side, front)
    out = {}
    for i, sg in enumerate((-1, 1)):
        h = hands[i]
        sh = N - up * 0.075 + side * sg * 0.165 - front * 0.008
        w = np.asarray(h["at"], float) - unit(np.asarray(h["along"], float)) * 0.06
        el, w = bend(sh, w, UPPER, FORE, side * sg * 0.75 - front * 0.55 - np.array([0, 0, 0.25]))
        loft(s, [N - up * 0.06 + side * sg * 0.08 - front * 0.015, sh, (sh + el) / 2, el], [0.066, 0.061, 0.050, 0.044], white, 16, folds=0.035)
        cuff = el + (w - el) * 0.34
        loft(s, [el, cuff], [0.044, 0.045], white, 16, folds=0.05)
        loft(s, [cuff - (w - el) * 0.09, cuff + (w - el) * 0.02], [0.0485, 0.0495], white, 16)
        loft(parts["skin"], [el, (el + w) / 2, w + unit(el - w) * 0.052], [0.036, 0.036, 0.028], white, 14)  # ends inside the cuff
        glove(parts["glove"], w, h["along"], h["palm"], h.get("grip", 0.3), sg, white, h.get("spread", 0.3), el)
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
    top, mid, low = P + up * L * 0.74 + front * 0.120, P + up * L * 0.18 + front * 0.128, lap + np.array([0, -0.075, 0.085])
    q = [top, P + up * L * 0.45 + front * 0.126, mid, (mid + low) / 2 + np.array([0, -0.01, 0.04]), low, low + np.array([0, -0.035, -0.095])]
    q = np.array(q); s_ = np.linspace(0, len(q) - 1, 40); line = np.stack([np.interp(s_, np.arange(len(q)), q[:, j]) for j in range(3)], -1)
    for _ in range(6):
        line[1:-1] = (line[:-2] + line[2:] + 2 * line[1:-1]) / 4
    wide = np.interp(s_, [0, 1, 1.4, 2, 5], [0.085, 0.12, 0.165, 0.195, 0.225])
    v = np.linspace(-1, 1, 21)
    nrm = unit(np.cross(np.gradient(line, axis=0), side)); nrm = nrm * np.where(nrm @ front < 0, -1, 1)[:, None]
    for _ in range(14):  # the cloth bends softly where he sits
        nrm[1:-1] = unit(nrm[:-2] + nrm[2:] + 2 * nrm[1:-1])
    hang = np.clip((s_ - 1.6) / 1.8, 0, 1)[:, None]  # below, the cloth hangs over the knees and does not turn with his chest
    across = unit(side * (1 - hang) + np.array([1.0, 0, 0]) * hang)
    pts = line[:, None] + across[:, None] * (wide[:, None] * v)[..., None] + nrm[:, None] * (0.004 - (0.055 - 0.030 * hang) * np.abs(v) ** 2.2 + 0.006 * np.sin(v * 9 + s_[:, None]) * np.clip(s_[:, None] / 0.8, 0, 1))[..., None]
    parts["apron"].grid(pts[None], white)
    # Two straps run from the bib over the shoulders and cross on his back; they lie on the shirt (see place).
    for sg in (-1, 1):
        o = N + side * sg * 0.112 - up * 0.066 - front * 0.012
        over = [o + front * 0.076 * np.cos(q) + up * 0.076 * np.sin(q) for q in np.radians([25, 55, 90, 125, 155])]
        way = [top + side * sg * 0.068 - up * 0.030 - front * 0.016, top + side * sg * 0.074 + up * 0.004 - front * 0.014, *over, P + up * L * 0.62 + side * sg * 0.035 - front * 0.165, P + up * L * 0.36 - side * sg * 0.055 - front * 0.160]
        way = np.array(way); s_ = np.linspace(0, len(way) - 1, 90); line = np.stack([np.interp(s_, np.arange(len(way)), way[:, j]) for j in range(3)], -1)
        for _ in range(12):
            line[1:-1] = (line[:-2] + line[2:] + 2 * line[1:-1]) / 4
        t = unit(np.gradient(line, axis=0)); across = unit(side - (t @ side)[:, None] * t)
        parts["strap"].grid((line[:, None] + across[:, None] * np.linspace(-0.0155, 0.0155, 7)[None, :, None])[None], white)
    # Head under a straw hat: the head itself is a finished object, here is only where it sits.
    f = unit(np.asarray(look, float)); hs = unit(np.cross(f, [0, 0, 1.0])); hu = np.cross(hs, f)
    if hu[2] < 0: hu, hs = -hu, -hs
    R = np.stack([np.cross(-f, hu), -f, hu], -1)  # his own x, y and z in the scene
    O = N + up * 0.012 - R @ np.array([0, 0.030, -0.112])
    parts["head"] = (R, O, np.stack([np.cross(-front, up), -front, up], -1), N + up * 0.006 - front * 0.010)
    hatup = unit(R @ np.array([0, 0.34, 1.0])); fx = R[:, 0]; fy = np.cross(hatup, fx)
    C = O + R @ np.array([0, 0.018, 0.092])
    a = np.arange(72) / 72 * TAU
    prof = [(0.176, -0.024), (0.173, -0.017), (0.140, -0.002), (0.100, 0.006), (0.0925, 0.014), (0.0905, 0.045), (0.083, 0.078), (0.060, 0.094), (0.030, 0.090), (0.001, 0.086)]
    def ring(r, z, wob=0.0):
        zz = z + wob * np.sin(a * 2 + 0.6) * (r / 0.18) ** 3
        return C + fx * (r * np.cos(a))[:, None] + fy * (r * 1.12 * np.sin(a))[:, None] + hatup * np.broadcast_to(zz, a.shape)[:, None]
    fine = [(np.interp(s, np.arange(len(prof)), [p[0] for p in prof]), np.interp(s, np.arange(len(prof)), [p[1] for p in prof])) for s in np.linspace(0, len(prof) - 1, 64)]
    straw = np.stack([ring(r, z, 0.012) for r, z in fine] + [ring(max(r - 0.004, 0.0005), z - 0.004, 0.012) for r, z in fine[::-1]])
    k = np.arange(len(straw))[:, None]
    tone = 1 + 0.13 * np.sin(k * 1.9) + 0.10 * np.sin(np.arange(72)[None] * TAU / 72 * 24 + (k % 2) * np.pi)
    parts["hat"].grid(straw[None], np.clip(lin("#dcbc74") * tone[..., None], 0, 1)[None], close=True)
    parts["band"].grid(np.stack([ring(0.0965, 0.010), ring(0.0945, 0.036)])[None], lin("#8c3b2c"), close=True)
    return parts


CLOTH = dict(shirt=("#dfe4e0", 0.9), trousers=("#4a5a6e", 0.92), apron=("#5d7a52", 0.9), glove=("#c98f4e", 0.75), skin=("#d3a083", 0.5), sole=("#5b4033", 0.7))


def materials(base):
    M = {}
    for name in ("shirt", "trousers", "apron", "glove", "skin", "hat", "band", "sole", "collar", "strap"):
        c, rough = CLOTH.get(dict(collar="shirt", strap="apron").get(name, name), ("#ffffff", 0.85))
        m = base("person-" + name, rough, 0, 0.14 if name in ("shirt", "trousers", "apron", "hat", "band", "collar", "strap") else 0.08, 700, snow=0, spec=0.25, sheen=0.25 if name in ("shirt", "apron", "collar", "strap") else 0)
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


VOXEL = dict(shirt=0.0055, trousers=0.010, glove=0.0035, skin=0.005, sole=0.008)

LIES = dict(strap=[("shirt", 0.0035)], apron=[("shirt", 0.006), ("trousers", 0.013)])  # cloth that rests on other cloth


def place(put, M, parts, offset=(0, 0, 0)):
    R, O, B, base = parts.pop("head")
    offset = np.asarray(offset, float)
    man.stand(put, R, O + offset, B, base + offset)
    for name, bag in parts.items():
        if True:
            ob = put("person-" + name, bag, M[name])
            ob.location = offset
            if name in LIES and not ob.modifiers:
                for step in (*LIES[name], None, *LIES[name]):
                    if step is None:
                        e = ob.modifiers.new("even", "SMOOTH"); e.factor, e.iterations = 0.5, 4
                        continue
                    w = ob.modifiers.new("lie", "SHRINKWRAP"); w.wrap_method, w.wrap_mode = "NEAREST_SURFACEPOINT", "OUTSIDE"
                    w.target, w.offset = bpy.data.objects["person-" + step[0]], step[1]
            if name in ("collar", "strap", "apron") and not ob.modifiers.get("cloth"):
                w = ob.modifiers.new("cloth", "SOLIDIFY"); w.thickness, w.offset = 0.0024, 0
                e = ob.modifiers.new("fine", "SUBSURF"); e.levels = e.render_levels = 1
            if name in VOXEL and not ob.modifiers:
                r = ob.modifiers.new("melt", "REMESH"); r.mode, r.voxel_size, r.use_smooth_shade = "VOXEL", VOXEL[name], True
                s = ob.modifiers.new("soft", "SMOOTH"); s.factor, s.iterations = 0.5, 7 if name != "glove" else 4


VIEWER = (0.80, -4.75, 1.02)


def kneel(left, right, look=None, upright=0.0):
    """Kneeling behind the work; body and head follow the hands (dicts with at, along, palm, grip)."""
    l, r = np.asarray(left["at"], float), np.asarray(right["at"], float)
    m = (l + r) / 2
    sx = float(np.clip(m[0] * 0.42, -0.2, 0.2))
    low = float(np.clip((0.45 - m[2]) / 0.45, 0, 1)) * (1 - upright)
    neck = np.array([sx, -0.33 - 0.10 * low + 0.13 * upright, 0.74 - 0.075 * low + 0.055 * upright])
    for _ in range(3):  # he leans towards a hand that would not reach
        for sg, h in ((-1, left), (1, right)):
            wrist = np.asarray(h["at"], float) - unit(np.asarray(h["along"], float)) * 0.06
            d = wrist - (neck + [sg * 0.165, 0, -0.07])
            n = np.linalg.norm(d)
            neck = neck + d / n * max(0.0, n - 0.525)
    if look is None:
        # He bends his head to the work, but never so far that the brim hides his face; at the end he looks at us.
        d = unit(m - (neck + [0, -0.03, 0.13]) + [0, -0.12, 0])
        work = unit([np.clip(d[0], -0.3, 0.3) + 0.06, -1, -0.50])
        look = work * (1 - upright) + unit(np.array(VIEWER) - (neck + [0, -0.03, 0.13])) * upright
    pelvis = np.array([sx * 0.25, 0.02, 0.33])
    span = neck - pelvis
    pelvis = neck - span / np.linalg.norm(span) * float(np.clip(np.linalg.norm(span), 0.50, 0.60))
    pelvis[2] = max(pelvis[2], 0.30)
    return gardener(pelvis, neck, [left, right], [(-0.15, -0.32, 0.075), (0.15, -0.32, 0.075)], [(-0.13, 0.10, 0.07), (0.13, 0.10, 0.07)], unit(look), twist=sx * 0.7)
