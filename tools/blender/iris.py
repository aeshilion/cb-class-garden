"""Bart-Iris (Typ Iris germanica/pallida) mit Hummel, nur numpy + bpy. 1 Einheit = 1 cm, z nach oben,
Nullpunkt = Schlund der Blüte (dort trennen sich die sechs Blütenblätter). Hängeblatt 0 zeigt nach +x.

  run.sh iris.py --shot blute,schnitt,hummel --size 1920x1080 --samples 256 --out ORDNER
  run.sh iris.py --seq iris --frames 0:48 --size 1920x1080 --samples 160 --out ../bilder/iris     (vorhandene Bilder bleiben)
  run.sh iris.py --shot blute --set open=0.5 --set spin=40 --size 640x360 --samples 48 --out ORDNER

Parameter siehe P. Jedes Bild ist eine reine Funktion der Parameter, ein Film ist also eine Schleife über P."""
import argparse, math, os, sys, time
import bpy
import numpy as np
from mathutils import Matrix, Vector

P = dict(
    seed=4,          # Zufall: jedes Blatt ein wenig anders
    open=1.0,        # (d) 0 = Knospe, 1 = offene Blüte
    spin=0.0,        # (a) Blüte um den Stiel drehen, Grad
    fold_fall=0.0,   # (b) Hängeblatt 0 nach unten wegklappen, Grad
    fold_arm=0.0,    # (b) Griffelast 0 nach oben wegklappen, Grad
    lift_arm=0.0,    # Griffelast 0 leicht anheben (die Hummel drückt ihn hoch), Grad
    cut=0,           # 1 = Hängeblatt 0 und Griffelast 0 längs halbiert
    without=(),      # ganze Teile weglassen, z. B. "standard2", "fall2", "arm1"
    bee=-1.0,        # (c) Hummelweg: 0 Anflug, 0.35 gelandet, 0.7 Lippe am Rücken, 1 am Nektar; < 0 = keine Hummel
    air=0.0,         # Flug: 0 = am Blatt, 1 = weit draußen vor dem Bildrand
    out=0,           # 0 = Hinflug/Hineinkriechen, 1 = Rückweg
    fly=0.0,         # Flügel: 0 angelegt, 1 schlagend
    beat=0.0,        # Zeit in Bildern, nur für das Schweben
    rub=-1.0,        # wie viel vom fremden Pollen die Lippe schon abgestreift hat, 0..1; < 0 = aus dem Hummelweg
    fresh=0.0,       # neuer Pollen vom Staubbeutel auf dem Rücken, 0..1
    grow=1.0,        # Größe der Blüte beim Herauswachsen aus dem Hochblatt
    leaves=1, bud=1, clay=0)

TAU = 2 * np.pi
VIEW = ["Khronos PBR Neutral", "None"]  # hält das Violett satt, AgX macht es grau


# ------------------------------------------------------------------ Rechnen
def lin(h):
    c = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def ramp(x, a, b):
    k = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return k * k * (3 - 2 * k)


def mix(a, b, k):
    k = np.asarray(k, float)
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a + (b - a) * (k[..., None] if k.ndim else k)


def spline(x, *pts):
    """Glatte Kurve (monoton kubisch) durch die Punkte."""
    xs, ys = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float)
    h, d = np.diff(xs), np.diff(ys) / np.diff(xs)
    m = np.empty(len(xs)); m[0], m[-1] = d[0], d[-1]
    for i in range(1, len(xs) - 1):
        m[i] = 0 if d[i - 1] * d[i] <= 0 else 3 * (h[i - 1] + h[i]) / ((2 * h[i] + h[i - 1]) / d[i - 1] + (h[i] + 2 * h[i - 1]) / d[i])
    x = np.clip(np.asarray(x, float), xs[0], xs[-1])
    i = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, len(xs) - 2)
    t = (x - xs[i]) / h[i]
    return (2 * t**3 - 3 * t**2 + 1) * ys[i] + (t**3 - 2 * t**2 + t) * h[i] * m[i] + (-2 * t**3 + 3 * t**2) * ys[i + 1] + (t**3 - t**2) * h[i] * m[i + 1]


def noise(p, seed=0):
    p = np.asarray(p, float)
    i = np.floor(p).astype(np.int64)
    f = p - i
    f = f * f * f * (f * (f * 6 - 15) + 10)
    out = 0
    n = p.shape[-1]
    big = (374761393, 668265263, 1440670441)
    for corner in range(2 ** n):
        h, w = seed * 1274126177, 1.0
        for a in range(n):
            b = corner >> a & 1
            h = h + (i[..., a] + b) * big[a]
            w = w * (f[..., a] if b else 1 - f[..., a])
        h = h & 0xFFFFFFFF
        h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
        h = ((h ^ (h >> 16)) & 0xFFFFFF) / 0xFFFFFF
        out = out + h * w
    return out * 2 - 1


def fbm(p, octaves=4, seed=0):
    return sum(noise(np.asarray(p, float) * 2 ** o, seed + o) / 2 ** o for o in range(octaves))


def rows(*a):
    return np.stack(np.broadcast_arrays(*a), -1)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def rot(axis, deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    return np.array({"x": [[1, 0, 0], [0, c, -s], [0, s, c]], "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]], "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis], float)


def cum(y, x):
    """Stammfunktion entlang Achse -1, beginnt bei 0."""
    d = 0.5 * (y[..., 1:] + y[..., :-1]) * np.diff(x, axis=-1)
    return np.concatenate([np.zeros(d.shape[:-1] + (1,)), np.cumsum(d, -1)], -1)


# ------------------------------------------------------------------ Netze, Haare
def clear():
    for o in list(bpy.data.objects):
        if o.type not in ("CAMERA",):
            bpy.data.objects.remove(o)
    for coll in (bpy.data.meshes, bpy.data.hair_curves, bpy.data.lights):
        for d in list(coll):
            if not d.users: coll.remove(d)


def put(name, pts, mat, faces=None, uv=None, col=None, close=False):
    """Gitter (a, b, 3) oder Punkte mit Vierecken als Netz ablegen."""
    pts = np.asarray(pts, np.float32)
    if faces is None:
        a, b = pts.shape[:2]
        i = np.arange(a * b).reshape(a, b)
        if close: i = np.concatenate([i, i[:, :1]], 1)
        faces = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    v, f = pts.reshape(-1, 3), np.asarray(faces).astype(np.int32)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v)); me.vertices.foreach_set("co", v.ravel())
    me.loops.add(f.size); me.loops.foreach_set("vertex_index", f.ravel())
    me.polygons.add(len(f)); me.polygons.foreach_set("loop_start", np.arange(0, f.size, 4, dtype=np.int32))
    if uv is not None:
        me.uv_layers.new(name="UV").data.foreach_set("uv", np.asarray(uv, np.float32).reshape(-1, 2)[f.ravel()].ravel())
    if col is not None:
        c = np.broadcast_to(np.asarray(col, np.float32), pts.shape).reshape(-1, 3)
        me.attributes.new("Col", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.concatenate([c, np.ones((len(c), 1), np.float32)], 1).ravel())
    me.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    me.update(calc_edges=True); me.validate()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def hair(name, root, way, radius, c0, c1, mat, tip=0.35, mid=None, club=0.0):
    """root (n,3), way (n,k,3) = Versatz der k Punkte ab der Wurzel; Farbe läuft von c0 nach c1."""
    n, k = way.shape[:2]
    if not n: return
    pts = root[:, None] + way
    h = bpy.data.hair_curves.new(name); h.add_curves([k] * n)
    h.attributes["position"].data.foreach_set("vector", pts.astype(np.float32).ravel())
    t = np.linspace(0, 1, k)
    r = np.broadcast_to(radius, (n,))[:, None] * (1 - (1 - tip) * t**1.5 + club * np.exp(-((t - 0.88) / 0.13) ** 2))
    h.attributes.new("radius", "FLOAT", "POINT").data.foreach_set("value", r.astype(np.float32).ravel())
    c0, c1 = np.broadcast_to(c0, (n, 3))[:, None], np.broadcast_to(c1, (n, 3))[:, None]
    if mid is None: c = c0 + (c1 - c0) * t[None, :, None]
    else:
        m = np.broadcast_to(mid, (n, 3))[:, None]; q = t[None, :, None]
        c = np.where(q < 0.45, c0 + (m - c0) * q / 0.45, m + (c1 - m) * (q - 0.45) / 0.55)
    h.attributes.new("Col", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.concatenate([c, np.ones((n, k, 1))], -1).astype(np.float32).ravel())
    h.materials.append(mat)
    ob = bpy.data.objects.new(name, h); bpy.context.scene.collection.objects.link(ob)
    return ob


def tube(name, path, radius, mat, col=None, m=24, squash=None, uv=None, lobes=0.0):
    path = np.asarray(path, float); n = len(path)
    r = np.broadcast_to(radius, (n,))
    T = unit(np.gradient(path, axis=0))
    side = np.array([0, 1.0, 0]) if abs(T[0][1]) < 0.9 else np.array([1.0, 0, 0])
    A = np.empty_like(T)
    for i in range(n):
        side = side - T[i] * (side @ T[i]); side /= np.linalg.norm(side); A[i] = side
    B = np.cross(T, A)
    a = np.arange(m) / m * TAU
    wob = 1 + lobes * np.cos(3 * a)
    q = path[:, None] + (r[:, None] * np.cos(a) * wob)[..., None] * A[:, None] + (r[:, None] * np.sin(a) * wob * (squash or 1))[..., None] * B[:, None]
    q = np.concatenate([np.repeat(path[:1, None], m, 1), q, np.repeat(path[-1:, None], m, 1)])
    c = None
    if col is not None:
        c = np.asarray(col, float)
        c = np.broadcast_to(c, (n, 3)) if c.ndim == 1 else c
        c = np.concatenate([c[:1], c, c[-1:]])[:, None] * np.ones((1, m, 1))
    s = np.concatenate([[0], cum(np.ones(n), np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]))]); s = np.append(s, s[-1])
    return put(name, q, mat, col=c, close=True, uv=rows(np.broadcast_to(a / TAU, (n + 2, m)), np.broadcast_to(s[:, None], (n + 2, m))))


def blob(name, at, size, mat, col, R=np.eye(3), a=24, b=36, shape=None):
    e, z = np.linspace(-np.pi / 2, np.pi / 2, a)[:, None], np.arange(b)[None] / b * TAU
    d = rows(np.sin(e) + 0 * z, np.cos(e) * np.cos(z), np.cos(e) * np.sin(z))
    q = d * np.asarray(size)
    if shape is not None: q = shape(q, d)
    return put(name, q @ np.asarray(R).T + at, mat, col=col, close=True)


def specks(name, at, size, col, mat, rng):
    """Viele winzige rundliche Körner in einem Netz."""
    n = len(at)
    if not n: return
    o = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) / 3**0.5
    q = at[:, None] + o[None] * np.broadcast_to(size, (n,))[:, None, None] * rng.uniform(0.8, 1.2, (n, 8, 1))
    f = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
    put(name, q.reshape(-1, 3), mat, faces=(f[None] + np.arange(n)[:, None, None] * 8).reshape(-1, 4), col=np.repeat(np.broadcast_to(col, (n, 3)), 8, 0))


# ------------------------------------------------------------------ Stoffe
def nodes(name):
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree
    return m, nt.nodes, nt.links, nt.nodes["Principled BSDF"], nt.nodes["Material Output"]


def picture(name, a):
    """numpy (h, w) oder (h, w, 3), schon linear, Zeile 0 unten."""
    h, w = a.shape[:2]
    im = bpy.data.images.new(name, w, h, float_buffer=True)
    im.colorspace_settings.name = "Non-Color"
    q = np.ones((h, w, 4), np.float32)
    q[..., :3] = a if a.ndim == 3 else a[..., None]
    im.pixels.foreach_set(q.ravel()); im.update(); im.pack()
    return im


def petal_mat(name, tex, through=0.56, rough=0.5, sheen=0.25, bump=1.0, spec=0.25, warm=0.8, clay=0):
    """Dünnes Blatt: Farbe und Adern aus dem Bild, ein Teil des Lichts geht durch."""
    m, N, L, p, out = nodes(name)
    if clay:
        p.inputs["Base Color"].default_value = (0.5, 0.5, 0.5, 1); p.inputs["Roughness"].default_value = 0.8
        return m
    c = N.new("ShaderNodeTexImage"); c.image = picture(name + ".c", tex["c"]); c.interpolation = "Cubic"
    h = N.new("ShaderNodeTexImage"); h.image = picture(name + ".h", tex["h"]); h.interpolation = "Cubic"
    for t in (c, h): t.extension = "EXTEND"
    b = N.new("ShaderNodeBump"); b.inputs["Strength"].default_value, b.inputs["Distance"].default_value = 1.0, 0.02 * bump
    L.new(h.outputs["Color"], b.inputs["Height"])
    col = c.outputs["Color"]
    if "back" in tex:
        k = N.new("ShaderNodeTexImage"); k.image = picture(name + ".b", tex["back"]); k.extension = "EXTEND"
        geo, mx = N.new("ShaderNodeNewGeometry"), N.new("ShaderNodeMix"); mx.data_type = "RGBA"
        L.new(geo.outputs["Backfacing"], mx.inputs[0]); L.new(k.outputs["Color"], mx.inputs[7]); L.new(c.outputs["Color"], mx.inputs[6]); col = mx.outputs[2]
    L.new(col, p.inputs["Base Color"]); L.new(b.outputs["Normal"], p.inputs["Normal"])
    p.inputs["Roughness"].default_value, p.inputs["Specular IOR Level"].default_value = rough, spec
    p.inputs["Sheen Weight"].default_value, p.inputs["Sheen Roughness"].default_value = sheen, 0.4
    p.inputs["Sheen Tint"].default_value = (0.75, 0.7, 1, 1)
    g = N.new("ShaderNodeGamma"); g.inputs[1].default_value = warm; L.new(col, g.inputs[0])
    tr, ms = N.new("ShaderNodeBsdfTranslucent"), N.new("ShaderNodeMixShader")
    L.new(g.outputs[0], tr.inputs["Color"]); L.new(b.outputs["Normal"], tr.inputs["Normal"])
    ms.inputs[0].default_value = through
    L.new(p.outputs[0], ms.inputs[1]); L.new(tr.outputs[0], ms.inputs[2]); L.new(ms.outputs[0], out.inputs["Surface"])
    return m


def plain(name, rough=0.6, through=0.0, spec=0.3, sheen=0.0, bump=0.0, grain=12.0, coat=0.0, glow=0.0, clay=0, streak=0.0):
    """Farbe aus dem Punktattribut Col."""
    m, N, L, p, out = nodes(name)
    if clay:
        p.inputs["Base Color"].default_value = (0.5, 0.5, 0.5, 1); return m
    a = N.new("ShaderNodeAttribute"); a.attribute_name = "Col"
    L.new(a.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value, p.inputs["Specular IOR Level"].default_value = rough, spec
    p.inputs["Sheen Weight"].default_value, p.inputs["Coat Weight"].default_value = sheen, coat
    if glow: L.new(a.outputs["Color"], p.inputs["Emission Color"]); p.inputs["Emission Strength"].default_value = glow
    if bump:
        g, t, b = N.new("ShaderNodeNewGeometry"), N.new("ShaderNodeTexNoise"), N.new("ShaderNodeBump")
        t.inputs["Scale"].default_value, t.inputs["Detail"].default_value = grain, 5
        if streak:  # Fasern längs des Stiels: Rauschen in z gestreckt, färbt auch die Oberfläche
            mp, cr, mu = N.new("ShaderNodeMapping"), N.new("ShaderNodeMapRange"), N.new("ShaderNodeMix")
            mp.inputs["Scale"].default_value = (1, 1, streak); L.new(g.outputs["Position"], mp.inputs["Vector"]); L.new(mp.outputs["Vector"], t.inputs["Vector"])
            cr.inputs["From Min"].default_value, cr.inputs["From Max"].default_value, cr.inputs["To Min"].default_value, cr.inputs["To Max"].default_value = 0.3, 0.7, 0.72, 1.22
            mu.data_type, mu.blend_type = "RGBA", "MULTIPLY"; mu.inputs[0].default_value = 1
            L.new(t.outputs["Fac"], cr.inputs["Value"]); L.new(a.outputs["Color"], mu.inputs[6]); L.new(cr.outputs[0], mu.inputs[7]); L.new(mu.outputs[2], p.inputs["Base Color"])
        else: L.new(g.outputs["Position"], t.inputs["Vector"])
        L.new(t.outputs["Fac"], b.inputs["Height"])
        b.inputs["Strength"].default_value, b.inputs["Distance"].default_value = 0.7, bump
        L.new(b.outputs["Normal"], p.inputs["Normal"])
    if through:
        tr, ms = N.new("ShaderNodeBsdfTranslucent"), N.new("ShaderNodeMixShader")
        L.new(a.outputs["Color"], tr.inputs["Color"]); ms.inputs[0].default_value = through
        L.new(p.outputs[0], ms.inputs[1]); L.new(tr.outputs[0], ms.inputs[2]); L.new(ms.outputs[0], out.inputs["Surface"])
    return m


# ------------------------------------------------------------------ Adern
def veins(H, V, S, X, W, seed, claw, fan, step, s_fork, wide=0.013):
    """Fächer aus Adern, die sich zum Rand hin gabeln. S, X in cm; Ergebnis 0..1 je Bildpunkt und Koordinate quer zum Fächer."""
    rng = np.random.default_rng(seed)
    s = S[:, 0]
    F = claw + fan * np.maximum(s - 1.6, 0) ** 1.08 / (1 + 0.035 * np.maximum(s - 1.6, 0) ** 1.5)
    out = np.zeros((H, V))
    q0 = np.arange(-1.6, 1.6 + 1e-6, step)
    cols = np.linspace(-1, 1, V)[None]
    level = [(q, q, -1.0, 1.0) for q in q0]
    todo = list(level)
    gap = step
    for l, ss in enumerate(s_fork):
        kids = []
        for q, *_ in level:
            for sign in (-1, 1):
                if rng.random() < 0.93:
                    kids.append((q + sign * gap * rng.uniform(0.22, 0.3), q, ss + rng.uniform(-0.6, 0.6) + 0.25 * abs(q), 0.80 ** (l + 1)))
        level = kids; todo += kids; gap /= 2
    for q, par, ss, w in todo:
        k = ramp(s, ss, ss + 1.3)
        path = (par + (q - par) * k) * F + 0.022 * noise(rows(s * 1.7, 0 * s + q * 37), seed) * (0.4 + F)
        v = path / np.maximum(W, 1e-3)
        on = ramp(s, ss, ss + 0.25)
        d = (cols - v[:, None]) * W[:, None]
        ok = np.abs(v) < 1.1
        r = wide * w * (1 + 0.5 * np.exp(-s))[:, None] * 1.0
        out[ok] = np.maximum(out[ok], (on[:, None] * (0.45 + 0.55 * w) * np.exp(-(d / r) ** 2))[ok])
    return out, X / np.maximum(F[:, None], 1e-3)


def tex_grid(L, W, H=2048, V=1536):
    u = (np.arange(H) + 0.5) / H
    w = W(u)
    S = np.repeat(u[:, None] * L, V, 1)
    v = np.linspace(-1, 1, V)[None]
    return u, w, S - NECK, v * w[:, None], v


NECK = 0.5   # so weit laufen die Blätter unten bündig an der Röhre hoch, bevor sie sich lösen
FALL_L, STD_L, ARM_L = 8.6 + NECK, 8.2 + NECK, 4.9 + NECK
TUBE = "#a99cc9"


def free(u, L):
    """Anteil auf dem freien Blatt (0 am Schlund, 1 an der Spitze)."""
    return np.clip((np.asarray(u) * L - NECK) / (L - NECK), 0, 1)


def neck(u, L):
    return ramp(np.asarray(u) * L, NECK, 0)


def rounded(u, uc, wmax, p, *pts):
    """Breitenverlauf: Stützpunkte bis zur breitesten Stelle uc, danach ein rundes Ende."""
    e = np.clip((u - uc) / (1 - uc), 0, 1)
    return np.where(u < uc, spline(u, *pts, (uc, wmax), (1.2, wmax)), wmax * np.maximum(1 - e**p, 0) ** (1 / p))


def fall_w(u):
    u, k = free(u, FALL_L), neck(u, FALL_L)
    return (1 - 0.93 * k) * rounded(u, 0.66, 2.95, 2.15, (0, 0.22), (0.06, 0.36), (0.14, 0.60), (0.25, 0.80), (0.35, 1.45), (0.48, 2.35), (0.58, 2.82))


def std_w(u):
    u, k = free(u, STD_L), neck(u, STD_L)
    return (1 - 0.93 * k) * rounded(u, 0.64, 3.15, 2.1, (0, 0.20), (0.06, 0.32), (0.12, 0.42), (0.2, 0.62), (0.33, 1.7), (0.47, 2.7), (0.56, 3.02))


def arm_w(u):
    u, k = free(u, ARM_L), neck(u, ARM_L)
    return (1 - 0.4 * k) * spline(u, (0, 0.24), (0.06, 0.36), (0.25, 0.62), (0.6, 0.95), (0.76, 1.08), (0.86, 1.08), (0.94, 0.78), (1, 0.14))


def fall_tex(seed):
    u, w, S, X, v = tex_grid(FALL_L, fall_w)
    a, q = veins(*S.shape, S, X, w, seed, 0.62, 0.72, 0.21, (3.0, 4.2, 5.4), 0.016)
    fib = fbm(rows(q * 42, S * 0.8), 4, seed + 3)
    blot = fbm(rows(X * 0.7, S * 0.6), 3, seed + 9)
    edge = np.abs(v)
    grain = fbm(rows(X * 45, S * 45), 2, seed + 20)
    deep, mid, pale = lin("#432b9a"), lin("#5b46bb"), lin("#9a8add")
    c = mix(mid, deep, np.clip(0.55 + 0.16 * fib + 0.40 * blot, 0, 1))
    c = mix(c, pale, 0.45 * ramp(edge, 0.84, 1.0) + 0.18 * ramp(edge, 0.45, 1))
    c = mix(c, lin("#2f1a78"), 0.30 * a)
    # Nagel: weiß mit braunvioletten Adern, die in das Violett hinauslaufen
    haft = ramp(S + 0.25 * fib + 0.45 * np.abs(q) ** 2, 4.7, 3.0)
    white = mix(lin("#f7f3ea"), lin("#f1e4ac"), ramp(S, 2.4, 0.8) * 0.7)
    h = mix(white, lin("#5a2f4a"), np.clip(a * 1.6, 0, 1) * 0.92)
    c = mix(c, h, haft)
    c = mix(c, lin("#f3ecd0"), 0.85 * np.exp(-(X / 0.2) ** 2) * ramp(S, 5.0, 4.0))
    # Rückseite: heller, stumpfer, am Grund grünlich, Mittelrippe
    b = mix(lin("#7265c8"), lin("#5341a8"), np.clip(0.5 + 0.2 * fib + 0.4 * blot, 0, 1))
    b = mix(b, lin("#46298a"), 0.28 * a)
    rib = np.exp(-(X / 0.16) ** 2) * ramp(S, 7.5, 2)
    b = mix(b, lin("#8f9a86"), 0.55 * rib)
    b = mix(b, mix(lin("#9aa583"), lin("#6d5a86"), 0.7 * a), ramp(S + 0.4 * fib, 3.0, 0.6))
    root = ramp(S, 0.45, -0.15)
    c, b = mix(c, lin(TUBE), root), mix(b, lin(TUBE), root)
    f = (1 + 0.06 * grain[..., None])
    return dict(c=np.clip(c * f, 0, 1), back=np.clip(b * f, 0, 1), h=0.5 + 0.10 * a + 0.05 * fib + 0.05 * grain)


def std_tex(seed):
    u, w, S, X, v = tex_grid(STD_L, std_w)
    a, q = veins(*S.shape, S, X, w, seed, 0.42, 0.62, 0.16, (2.0, 3.4, 4.8))
    fib = fbm(rows(q * 40, S * 0.8), 4, seed + 3)
    blot = fbm(rows(X * 0.6, S * 0.5), 3, seed + 9)
    edge = np.abs(v)
    c = mix(lin("#9890e2"), lin("#786bcf"), np.clip(0.5 + 0.18 * fib + 0.4 * blot, 0, 1))
    c = mix(c, lin("#b3a9ea"), 0.6 * ramp(edge, 0.8, 1) + 0.25 * ramp(S, 5, 7.6))
    c = mix(c, lin("#5c49b4"), 0.34 * a)
    rib = np.exp(-(X / (0.03 + 0.09 * ramp(S, 5.5, 0))) ** 2) * ramp(S, 7, 2)
    c = mix(c, lin("#a9a2cf"), 0.5 * rib)
    base = ramp(S + 0.3 * fib, 2.0, 0.7)
    c = mix(c, mix(lin("#e9e4c9"), lin("#6b3f4a"), np.clip(1.5 * a + 0.4 * np.clip(fib, 0, 1), 0, 1) * 0.7), base)
    grain = fbm(rows(X * 45, S * 45), 2, seed + 20)
    c = mix(c, lin(TUBE), ramp(S, 0.45, -0.15))
    c = np.clip(c * (1 + 0.05 * grain[..., None]), 0, 1)
    return dict(c=c, h=0.5 + 0.10 * a + 0.05 * fib + 0.5 * rib + 0.04 * grain)


def arm_tex(seed):
    u, w, S, X, v = tex_grid(ARM_L, arm_w, 1024, 768)
    a, q = veins(*S.shape, S, X, w, seed, 0.5, 0.16, 0.22, (1.5, 3.0), 0.011)
    fib = fbm(rows(q * 20, S * 1.1), 4, seed + 3)
    c = mix(lin("#c3b8ea"), lin("#a596de"), np.clip(0.5 + 0.5 * fib, 0, 1))
    c = mix(c, lin("#8a74d0"), 0.55 * ramp(S, 3.5, 4.6))
    c = mix(c, lin("#7a62c0"), 0.28 * a)
    c = mix(c, lin("#7f69cc"), 0.6 * np.exp(-(X / 0.13) ** 2) * ramp(S, 0.2, 1.5))
    c = mix(c, lin("#efe9d6"), 0.8 * ramp(S, 1.4, 0.2))
    return dict(c=c, h=0.5 + 0.09 * a + 0.05 * fib + 0.8 * np.exp(-(X / 0.12) ** 2))


def spathe_tex(seed):
    H, V = 1024, 512
    s, v = np.meshgrid(np.linspace(0, 1, H), np.linspace(-1, 1, V), indexing="ij")
    line = 0.5 + 0.5 * np.cos(v * 46 + 1.2 * noise(rows(s * 3, v * 5), seed))
    fib = fbm(rows(v * 40, s * 3), 4, seed)
    blot = fbm(rows(v * 2, s * 3.5), 4, seed + 5)
    dry = ramp(s + 0.22 * blot + 0.16 * np.abs(v), 0.22, 0.62)
    c = mix(mix(lin("#8aa372"), lin("#6f8d62"), np.clip(0.5 + fib, 0, 1)), mix(lin("#d9cba6"), lin("#b89f73"), np.clip(0.45 + 0.7 * fib, 0, 1)), dry)
    c = mix(c, lin("#7a4f5e"), 0.35 * np.clip(blot, 0, 1) * (1 - dry))
    c = mix(c, lin("#8d6f49"), 0.35 * line**6 * dry)
    return dict(c=np.clip(c, 0, 1), h=0.5 + 0.5 * line**3 + 0.35 * fib + 0.5 * blot * dry)


def leaf_tex(seed):
    """Schwertblatt: mattes Graugrün, viele feine Längsadern, dünner Reif."""
    H, V = 3072, 640
    s, v = np.meshgrid(np.linspace(0, 1, H), np.linspace(-1, 1, V), indexing="ij")
    w = v + 0.006 * noise(rows(s * 9, v * 3), seed + 2)
    fine = 0.5 + 0.5 * np.cos(w * TAU * 21 + 1.6 * noise(rows(0 * s, v * 9), seed))
    main = 0.5 + 0.5 * np.cos(w * TAU * 5.25 + 1.6 * noise(rows(0 * s, v * 9), seed) / 4)
    fib = fbm(rows(v * 60, s * 5), 4, seed)
    blot = fbm(rows(v * 1.2, s * 7), 4, seed + 5)
    grain = fbm(rows(v * 40, s * 420), 2, seed + 8)
    c = mix(lin("#7d9a80"), lin("#66866c"), np.clip(0.5 + 0.35 * fib + 0.45 * blot, 0, 1))
    c = mix(c, lin("#4f6f58"), 0.30 * fine**3 + 0.22 * main**8)
    c = mix(c, lin("#a7b8a9"), np.clip(0.22 + 0.25 * blot + 0.10 * grain, 0, 0.5))
    c = mix(c, lin("#8fa07a"), 0.5 * ramp(np.abs(v), 0.93, 1.0))
    c = mix(c, lin("#b59f6f"), ramp(s + 0.015 * fib + 0.01 * np.abs(v), 0.955, 0.985))
    return dict(c=np.clip(c * (1 + 0.05 * grain[..., None]), 0, 1), h=0.5 - 0.30 * fine**2 - 0.25 * main**6 + 0.10 * fib + 0.06 * grain)


# ------------------------------------------------------------------ Blattfläche
UP = 1  # Vorzeichen, mit dem die Flächennormale nach oben (innen) zeigt; fest, damit in der Bewegung nichts umspringt


class Sheet:
    """Mittellinie aus einem Winkelverlauf, Querschnitt aus einem Krümmungsverlauf: so bleibt jede Zwischenform ein Blatt."""

    def __init__(self, L, theta, width, kappa, start, az, roll=0.0, ruffle=0.0, wavelength=2.0, seed=0, twist=0.0, nu=280, nv=181, waves=0.1, half=False, sag=0.0):
        s = np.linspace(0, 1, nu)
        u = 1 - (1 - s) ** 1.6
        v = np.linspace(-1, 1, nv)
        th, W = theta(u), width(u)
        l = u * L
        r, z = start[0] + cum(np.cos(th), l), start[1] + cum(np.sin(th), l)
        x = v[None] * W[:, None]
        k = np.broadcast_to(kappa(u[:, None], v[None], x), x.shape)
        phi = cum(k, x); m = nv // 2
        phi = phi - phi[:, m:m + 1] + (roll(u)[:, None] if callable(roll) else roll)
        b, n = cum(np.cos(phi), x), cum(np.sin(phi), x)
        b, n = b - b[:, m:m + 1], n - n[:, m:m + 1]
        e = np.abs(v)[None]
        side = np.where(v < 0, 0.0, 50.0)[None]
        lu = l[:, None]
        # Randwellen: links und rechts verschieden, zum Rand hin wachsend, dazu eine weiche Verformung der ganzen Fläche
        wave = (fbm(rows(lu / wavelength + side + 0 * e, 0 * lu + seed * 7.3 + 0.5 * v[None]), 2, seed)) * e**2.6
        wave = wave + 0.32 * fbm(rows(lu / wavelength * 2.9 + side + 9, 0 * lu + seed * 3.1 + 0 * e), 2, seed + 4) * e**7
        # an der Spitze laufen linker und rechter Rand zusammen: dort eine gemeinsame Welle quer übers Blatt, sonst entsteht eine Ecke
        amp = ruffle * (ramp(u, 0.25, 0.55) * ramp(u, 1.0, 0.76))[:, None]
        end = 0.55 * ruffle * fbm(rows(x / wavelength * 1.5 + seed * 1.7, 0 * x + seed * 2.3), 2, seed + 12) * ramp(u, 0.72, 1.0)[:, None] ** 1.5
        soft = waves * fbm(rows(lu * 0.5, x * 0.55 + seed * 5.7), 2, seed + 8) * ramp(u, 0.15, 0.5)[:, None]
        d = amp * wave + end + soft
        b, n = b - np.sin(phi) * d, n + np.cos(phi) * d
        n = n - sag * e**2 * ramp(u, 0.3, 0.6)[:, None]
        Tr, Tz = np.cos(th)[:, None], np.sin(th)[:, None]
        p = rows(r[:, None] - Tz * n, b, z[:, None] + Tr * n)
        a = twist * (p[..., 2] - start[1]) / L
        c, sn = np.cos(a), np.sin(a)
        p = rows(p[..., 0] * c - p[..., 1] * sn, p[..., 0] * sn + p[..., 1] * c, p[..., 2])
        self.p = p @ rot("z", az).T
        self.u, self.v, self.l, self.L, self.W = u, v, l, L, W
        self.uv = rows(0.5 + 0.5 * v[None] + 0 * u[:, None], u[:, None])
        self.half = half

    def normals(self):
        return unit(np.cross(np.gradient(self.p, axis=0), np.gradient(self.p, axis=1)))

    def at(self, s, v, field=None):
        f = self.p if field is None else field
        i = np.interp(s, self.l, np.arange(len(self.l))); j = (np.asarray(v) + 1) / 2 * (len(self.v) - 1)
        i0, j0 = np.clip(i.astype(int), 0, len(self.l) - 2), np.clip(j.astype(int), 0, len(self.v) - 2)
        fi, fj = (i - i0)[..., None], (j - j0)[..., None]
        return (f[i0, j0] * (1 - fi) + f[i0 + 1, j0] * fi) * (1 - fj) + (f[i0, j0 + 1] * (1 - fi) + f[i0 + 1, j0 + 1] * fi) * fj

    def grid(self):
        m = len(self.v) // 2
        return (self.p[:, m:], self.uv[:, m:]) if self.half else (self.p, self.uv)


# ------------------------------------------------------------------ die Blüte
def bud_r(u, k=1.0):
    return k * spline(u, (0, 0.24), (0.15, 0.46), (0.38, 0.80), (0.6, 0.70), (0.8, 0.40), (0.94, 0.14), (1, 0.03))


def closed(L, k):
    """Zustand in der Knospe: um die Achse gewickelt."""
    def theta(u):
        d = (bud_r(u + 1e-3, k) - bud_r(u - 1e-3, k)) / 2e-3 / L
        return np.pi / 2 - np.arcsin(np.clip(d, -0.6, 0.6))
    def kap(u, v, x):
        R = bud_r(u, k)
        return (1 - 0.075 * np.clip(x / R, -3, 3)) / R
    return theta, kap, lambda u, w: np.minimum(w * 0.95, bud_r(u, k) * 2.5)


def petal(kind, i, P, rng):
    o = float(P["open"])
    g = lambda s: 1 + rng.normal(0, s)
    j = rng.normal(0, 1, 12)
    if kind == "fall":
        L = FALL_L * g(0.02)
        op = float(ramp(o, 0.12 + 0.10 * i, 0.72 + 0.10 * i))
        fold = math.radians(P["fold_fall"]) if i == 0 else 0
        bend = math.radians(5) * j[0]
        def th(u):
            k, u = neck(u, L), free(u, L)
            t = math.radians(11) * k + np.radians(spline(u, (0, 78), (0.05, 52), (0.16, 29), (0.3, 12), (0.42, -16), (0.55, -48), (0.7, -72), (0.85, -84), (1, -88)))
            return t + bend * ramp(u, 0.2, 0.6) - fold * ramp(u, 0.0, 0.16)
        def kap(u, v, x):
            u = free(u, L)
            k = 1.15 * ramp(u, 0.40, 0.18) + 2.6 * ramp(u, 0.12, 0) - 0.17 * ramp(u, 0.32, 0.55) + 0.12 * ramp(u, 0.72, 0.95)
            crease = 0.9 * np.exp(-(x / 0.35) ** 2) - 0.32 * np.exp(-((np.abs(x) - 1.0) / 0.5) ** 2)
            return k + 0.02 * j[1] + 0.55 * crease * ramp(u, 0.4, 0.55) * ramp(u, 1.0, 0.75) - 0.10 * ramp(np.abs(v), 0.7, 1.0) * ramp(u, 0.35, 0.55)
        cth, ck, cw = closed(L, 1.0)
        start, width, az = (0.236, -0.16 - NECK), fall_w, 120 * i + 2.0 * j[2]
        roll, ruf, wl, tw = math.radians(3) * j[3], 0.78 * g(0.1), 2.5, math.radians(150)
        cs = (0.262, -0.16 - NECK)
    elif kind == "standard":
        L = STD_L * g(0.02)
        op = float(ramp(o, 0.38 + 0.05 * i, 0.94 + 0.03 * i))
        lean = math.radians(3.5) * j[0]
        def th(u):
            k, u = neck(u, L), free(u, L)
            return math.radians(9) * k + np.radians(spline(u, (0, 80), (0.06, 63), (0.14, 50), (0.24, 53), (0.38, 73), (0.52, 93), (0.66, 111), (0.8, 136), (0.92, 162), (1, 180))) + lean * ramp(u, 0.1, 0.4)
        def kap(u, v, x):
            u = free(u, L)
            k = 0.9 * ramp(u, 0.3, 0.12) + 2.8 * ramp(u, 0.10, 0) + 0.36 * ramp(u, 0.2, 0.45)
            return k * (1 + 0.05 * j[1]) - 0.42 * ramp(np.abs(v), 0.80, 1.0) * ramp(u, 0.3, 0.5)
        cth, ck, cw = closed(L, 0.74)
        start, width, az = (0.234, -0.14 - NECK), std_w, 120 * i + 60 + 3 * j[2]
        roll, ruf, wl, tw = math.radians(11 + 1.5 * j[3]), 0.30 * g(0.1), 1.8, math.radians(150)
        cs = (0.20, -0.14 - NECK)
    t0, t1 = cth, th
    return Sheet(L, lambda u: t0(u) * (1 - op) + t1(u) * op, lambda u: cw(u, width(u)) * (1 - op) + width(u) * op,
                 lambda u, v, x: ck(u, v, x) * (1 - op) + kap(u, v, x) * op, tuple(np.array(cs) * (1 - op) + np.array(start) * op), az,
                 roll=roll * op, ruffle=ruf * op, wavelength=wl, seed=int(rng.integers(1000)), twist=tw * (1 - op), waves=(0.24 if kind == "fall" else 0.15) * op, half=bool(P["cut"]) and kind == "fall" and i == 0), op


def arm(i, P, rng):
    """Griffelast: ein Dach über dem Nagel, vorn in zwei gefranste Zipfel gespalten."""
    j = rng.normal(0, 1, 6)
    op = float(ramp(P["open"], 0.35, 0.85))
    up = math.radians(P["fold_arm"]) if i == 0 else 0
    lift = math.radians(max(P["lift_arm"], float(spline(P["bee"], (0.45, 0), (0.7, 5), (1, 12.5))))) if i == 0 else 0
    def th(u):
        k, u = neck(u, ARM_L), free(u, ARM_L)
        t = math.radians(22) * k + np.radians(spline(u, (0, 66), (0.2, 50), (0.4, 32), (0.6, 16), (0.74, 8), (0.82, 22), (0.92, 60), (1, 95)) + 2 * j[0])
        return t * op + math.radians(88) * (1 - op) + (up + lift) * ramp(u, 0.02, 0.3)
    def kap(u, v, x):
        u = free(u, ARM_L)
        return -(0.72 * ramp(u, 0.05, 0.3) * ramp(u, 0.95, 0.74) + 0.10) - 0.5 * (1 - op)
    sh = Sheet(ARM_L, th, lambda u: arm_w(u) * (0.6 + 0.4 * op), kap, (0.12, 0.30 - NECK), 120 * i + 1.5 * j[1], ruffle=0.0, seed=int(rng.integers(1000)), nu=200, nv=121, waves=0.03)
    u, v, m = free(sh.u, ARM_L)[:, None], sh.v[None], 60
    # Zipfel: die Mitte weicht auseinander, der Außenrand ist fein gezähnt
    c = np.clip((u - 0.80) / 0.20, 0, 1)
    T, B = unit(np.gradient(sh.p, axis=0)), unit(np.gradient(sh.p, axis=1))
    n = sh.normals()
    e = np.abs(v)
    teeth = 0.10 * noise(rows(u * 34 + 0 * v, 0 * u + np.sign(v) * 3 + i * 7), 5) * c**0.6 * e**3
    spread = 0.20 * ramp(c, 0.2, 1.0) ** 1.2 * np.sign(v) * (1 - e) ** 1.0 + (0.26 * c**1.4 + teeth) * np.sign(v) * 1.0
    tip = 0.22 * c**2 * (1 - (2 * e - 1) ** 2) - 0.10 * c**2
    curl = -0.16 * c**2 * (2 * e - 1) + 0.05 * fbm(rows(u * 16, 0 * u + v * 3 + 5), 2, 40 + i) * c
    q = sh.p + B * spread[..., None] + T * tip[..., None] + n * (curl * np.where(n[..., 2:3] < 0, 1, 1)[..., 0])[..., None]
    a, b = q.shape[:2]
    cut = int(np.argmax(u[:, 0] > 0.80))
    # Naht: linke und rechte Hälfte teilen die Mittelrippe bis zum Spalt
    idx = np.arange(a * b).reshape(a, b)
    extra = a * b + np.arange(a - cut - 1)
    right = idx[:, m:].copy(); right[cut + 1:, 0] = extra
    q2 = np.concatenate([q.reshape(-1, 3), q[cut + 1:, m] ])
    gapv = B[cut + 1:, m] * (0.004 + 0.22 * ramp(c[cut + 1:], 0.25, 1.0) ** 1.2)
    q2 = q2.reshape(-1, 3).copy()
    q2[idx[cut + 1:, m]] = q[cut + 1:, m] - gapv
    q2[extra] = q[cut + 1:, m] + gapv
    uv = np.concatenate([sh.uv.reshape(-1, 2), sh.uv[cut + 1:, m]])
    quad = lambda t: np.stack([t[:-1, :-1], t[1:, :-1], t[1:, 1:], t[:-1, 1:]], -1).reshape(-1, 4)
    halves = [quad(right)] if P["cut"] and i == 0 else [quad(idx[:, :m + 1]), quad(right)]
    sh.mesh = (q2, np.concatenate(halves), uv)
    sh.up = UP * n
    sh.op = op
    return sh


def materials(P):
    clay = P["clay"]
    M = {}
    q = dict(P, open=1.0, fold_fall=0.0, fold_arm=0.0, bee=-1.0, lift_arm=0.0)
    w = petal("fall", 0, q, np.random.default_rng(1))[0].normals()[60, 90, 2], Sheet.normals(arm(0, q, np.random.default_rng(1)))[60, 60, 2]
    assert w[0] * UP > 0 and w[1] * UP > 0, w
    for i in range(3):
        M[f"fall{i}"] = petal_mat(f"fall{i}", None if clay else fall_tex(100 + 7 * i), 0.50, 0.62, 0.40, 1.0, 0.15, 0.68, clay)
        M[f"standard{i}"] = petal_mat(f"standard{i}", None if clay else std_tex(200 + 7 * i), 0.58, 0.60, 0.20, 1.0, 0.16, 0.75, clay)
    M["arm"] = petal_mat("arm", None if clay else arm_tex(300), 0.45, 0.55, 0.15, 0.8, 0.22, 0.8, clay)
    M["spathe"] = petal_mat("spathe", None if clay else spathe_tex(400), 0.45, 0.6, 0.1, 1.2, 0.25, 0.9, clay)
    M["leaf"] = petal_mat("leaf", None if clay else leaf_tex(500), 0.20, 0.62, 0.15, 0.9, 0.22, 0.8, clay)
    M["green"] = plain("green", 0.58, 0.0, 0.28, 0.15, 0.022, 9, streak=0.05, clay=clay)
    M["soft"] = plain("soft", 0.55, 0.3, 0.3, 0.1, clay=clay)
    M["lip"] = plain("lip", 0.85, 0.35, 0.05, 0.25, 0.012, 16, glow=0.06, clay=clay)
    M["hair"] = plain("hair", 0.55, 0.5, 0.3, clay=clay)
    M["fur"] = plain("fur", 0.6, 0.0, 0.25, clay=clay)
    M["grain"] = plain("grain", 0.8, 0.5, 0.1, glow=0.10, clay=clay)
    M["shell"] = plain("shell", 0.28, 0.0, 0.5, 0, 0.004, 40, clay=clay)
    return M


def flower(P, M, tag="", R=np.eye(3), at=(0, 0, 0), size=1.0, bee=None):
    """Baut eine Blüte samt Röhre, Fruchtknoten und Hochblättern. Gibt Hängeblatt 0 und Griffelast 0 zurück (für die Hummel)."""
    rng = np.random.default_rng(P["seed"])
    top = R @ np.array([0, 0, -3.85])
    at, size = np.asarray(at) + top * size * (1 - P["grow"]), size * P["grow"]
    R = R @ rot("z", P["spin"])
    go = lambda p: (np.asarray(p) * size) @ R.T + np.asarray(at)
    skip = P["without"]
    keep = {}
    for kind in ("fall", "standard"):
        for i in range(3):
            sh, op = petal(kind, i, P, rng)
            if kind == "fall": keep[i] = (sh, op)
            if f"{kind}{i}" in skip: continue
            p, uv = sh.grid()
            put(f"{tag}{kind}{i}", go(p), M[f"{kind}{i}"], uv=uv)
    for i, (sh, op) in keep.items():
        if f"fall{i}" in skip or op < 0.01: continue
        beard(sh, op, P, M, f"{tag}beard{i}", go, R, size, np.random.default_rng(P["seed"] + 60 + i))
    arms = {}
    for i in range(3):
        sh = arms[i] = arm(i, P, np.random.default_rng(P["seed"] + 30 + i))
        if f"arm{i}" in skip or sh.op <= 0: continue
        v, f, uv = sh.mesh
        put(f"{tag}arm{i}", go(v), M["arm"], faces=f, uv=uv)
    way = bee_way(P, keep, arms)
    for i, sh in arms.items():
        if f"arm{i}" in skip or sh.op <= 0: continue
        stamen(sh, i, P, M, tag, go, way if i == 0 and not tag else None)
    if P["cut"]:  # helle Schnittkante
        for sh, nm in ((keep[0][0], "fall"), (arms[0], "arm")):
            k = sh.l < (sh.L * 0.985 if nm == "fall" else NECK + 0.80 * (ARM_L - NECK))
            line = sh.p[k, len(sh.v) // 2]
            tube(f"{tag}edge.{nm}", go(line), 0.020, M["soft"], mix(lin("#eef0dc"), lin("#cfc3ea"), ramp(sh.l[k], 2, 4)), 10)
    # Röhre, Fruchtknoten
    z = np.linspace(-3.9, -0.02 if P["cut"] else -0.35, 60)
    r = spline(z, (-3.9, 0.20), (-3.6, 0.30), (-3.0, 0.36), (-2.4, 0.30), (-1.9, 0.19), (-1.0, 0.215), (-0.66, 0.256), (-0.35, 0.25), (-0.15, 0.235), (0, 0.10))
    c = mix(mix(lin("#7e9c70"), lin("#9db083"), ramp(z, -2.4, -1.4)), lin(TUBE) * 0.72, ramp(z, -1.35, -0.7))
    tube(f"{tag}ovary", go(rows(0 * z, 0 * z, z)), r * size, M["green"], c, 36, lobes=0.08)
    # unsichtbarer Kern: hält Sonne ab, die sonst zwischen den Blattgründen in die Röhre fällt und als heller Fleck durchscheint
    z = np.linspace(-0.5, 0.42, 12)
    core = tube(f"{tag}core", go(rows(0 * z, 0 * z, z)), np.linspace(0.245, 0.17, 12) * size, M["green"], lin(TUBE), 20)
    core.visible_camera = core.visible_diffuse = core.visible_glossy = core.visible_transmission = False
    if P["bee"] >= 0:
        q, B = bee_path(P, keep, way)
        bumblebee(M, R @ B, go(q), P["fly"], way["rub"], P["fresh"], float(ramp(P["bee"], 0.80, 1.0)), step=way["s"] / 0.55, legs=float(ramp(P["air"], 0.0, 0.06)), narrow=float(ramp(P["bee"], 0.68, 0.92)))
    return keep, arms, go


def beard(sh, op, P, M, name, go, R, size, rng):
    n, grow = 26000, float(ramp(op, 0.01, 0.75))
    s = 1.0 + 3.7 * rng.random(n) ** 0.85
    half = 0.24 * ramp(s, 0.7, 1.4) * ramp(s, 4.9, 3.6) ** 0.7 + 0.03
    x = np.clip(rng.normal(0, 0.42, n), -0.9, 0.9) * half
    s = s + NECK
    v = x / np.interp(s, sh.l, sh.W)
    if sh.half:
        ok = v > 0.0; s, v, x, half = s[ok], v[ok], x[ok], half[ok]; n = len(s)
    nn, T, B = sh.normals(), unit(np.gradient(sh.p, axis=0)), unit(np.gradient(sh.p, axis=1))
    nn = UP * nn
    a, N, t, b = sh.at(s, v), unit(sh.at(s, v, nn)), unit(sh.at(s, v, T)), unit(sh.at(s, v, B))
    s = s - NECK  # innen im Tunnel kurz, davor lang
    ln = (0.16 + 0.20 * ramp(s, 1.8, 3.2)) * (0.55 + 0.45 * ramp(s, 4.7, 3.9)) * rng.uniform(0.7, 1.15, n) * grow
    lean = unit(N + t * (0.45 + rng.normal(0, 0.22, n))[:, None] + b * (x / np.maximum(half, 0.05) * 0.55 + rng.normal(0, 0.2, n))[:, None])
    k = np.linspace(0, 1, 5)[None, :, None]
    way = lean[:, None] * k * ln[:, None, None] + (t * rng.uniform(0.0, 0.35, n)[:, None] + b * rng.normal(0, 0.12, n)[:, None])[:, None] * k**2 * ln[:, None, None]
    q = ramp(s, 1.4, 4.4)
    c0 = mix(lin("#f6eecb"), lin("#f4efe6"), q)
    mid = mix(lin("#f4c62c"), lin("#f7da66"), q) * rng.uniform(0.85, 1.1, (n, 1))
    c1 = mix(lin("#ee9a1c"), lin("#f9e69a"), np.clip(q + rng.normal(0, 0.15, n), 0, 1)) * rng.uniform(0.85, 1.1, (n, 1))
    a = a + N * 0.012
    hair(name, go(a), (way * size) @ R.T, 0.0038 * size * (0.3 + 0.7 * grow), c0, np.clip(c1, 0, 1), M["hair"], 0.55, np.clip(mid, 0, 1), 0.7)


def stamen(sh, i, P, M, tag, go, way=None):
    """Narbenlippe vorn unter dem Griffelast, Staubfaden und Staubbeutel dahinter, an der Unterseite angelegt."""
    rng = np.random.default_rng(900 + i)
    m0 = 0.02 if P["cut"] and i == 0 else -1.0
    # Lippe
    v = np.linspace(max(m0, -0.52), 0.52, 31)
    d = np.linspace(0, 1, 9)
    s0 = NECK + 0.755 * (ARM_L - NECK)
    root, up, T = sh.at(np.full(31, s0), v), unit(sh.at(np.full(31, s0), v, sh.up)), unit(sh.at(np.full(31, s0), v, unit(np.gradient(sh.p, axis=0))))
    ln = (0.62 if P["cut"] and i == 0 else 0.46) * (1 - np.abs(v / 0.56) ** 3) * (1 + 0.09 * noise(rows(v * 7, 0 * v + i), 31) + 0.05 * noise(rows(v * 22, 0 * v + i), 32))
    down, fwd = d[:, None] * ln[None] * 0.8, np.sin(d * 1.9)[:, None] * ln[None] * 0.6
    if way:  # die Hummel drückt die Lippe in ihre Laufrichtung
        g = math.radians(way["flex"]) * ramp(d, 0, 0.6)[:, None]
        down, fwd = down * np.cos(g) - fwd * np.sin(g), down * np.sin(g) + fwd * np.cos(g)
    lip = root[None] - up[None] * (down[..., None] + 0.01) + T[None] * fwd[..., None]
    lip2 = lip[::-1] + T[None] * 0.035
    if way and way["rub"] > 0:
        rr = np.random.default_rng(77); n = 260
        order = rr.random(n) * 0.9; dd, vv = 8 * rr.uniform(0.25, 0.98, n) ** 0.8, 15 + 15 * np.clip(rr.normal(0, 0.42, n), -0.93, 0.93)
        a0, b0 = np.minimum(dd.astype(int), 7), np.minimum(vv.astype(int), 29); fa, fb = (dd - a0)[:, None], (vv - b0)[:, None]
        q = (lip[a0, b0] * (1 - fa) + lip[a0 + 1, b0] * fa) * (1 - fb) + (lip[a0, b0 + 1] * (1 - fa) + lip[a0 + 1, b0 + 1] * fa) * fb
        big = ramp(way["rub"], 0, 1) * 0 + ramp(way["rub"] - order, 0.0, 0.08)
        q = np.repeat(q + T[b0] * 0.042, 3, 0) + rr.normal(0, 0.011, (n * 3, 3))
        specks(f"{tag}lip.pollen", go(q), np.repeat(big, 3) * rr.uniform(0.007, 0.015, n * 3), mix(OLD0, OLD1, rr.random(n * 3)), M["grain"], rr)
    put(f"{tag}lip{i}", go(np.concatenate([lip, lip2])), M["lip"], col=mix(lin("#dcd0ee"), lin("#fbf7f4"), np.concatenate([d, d[::-1]])[:, None] * np.ones((1, 31))))
    # Staubblatt
    s = np.linspace(-0.25, 3.0, 66)
    line = sh.at(s + NECK, np.zeros(66)); U = unit(sh.at(s + NECK, np.zeros(66), sh.up))
    gap = spline(s, (-0.25, 0.03), (0.15, 0.08), (1.0, 0.16), (1.7, 0.20), (3.0, 0.21))
    if way: gap = gap * (1 - 0.55 * way["press"] * ramp(s, 1.6, 1.15)) + 0.16 * way["press"] * ramp(s, 1.35, 1.8)   # die Hummel drückt den Staubfaden ans Dach, der Beutel federt auf ihren Rücken
    line = line - U * gap[:, None]
    reach = 0
    op = sh.op
    k = (s < 1.6) & (s > (-1 if i == 0 else 0.45))  # hinten beginnt er erst unter dem Dach, sonst sticht er am Grund durch
    tube(f"{tag}filament{i}", go(line[k]), 0.055, M["soft"], lin("#e4def0"), 12)
    k = (s > 1.45)
    side = unit(np.cross(U[k], np.gradient(line[k], axis=0)))
    t = np.linspace(0, 1, k.sum())
    r = 0.075 * np.sin(np.pi * np.clip(t * 0.94 + 0.03, 0, 1)) ** 0.35
    for sg in (-1, 1):
        tube(f"{tag}anther{i}{sg}", go(line[k] + side * 0.062 * sg), r, M["grain"], lin("#f8efc8"), 16)
    n = 5000
    a = rng.integers(0, k.sum() - 1, n); along = np.diff(line[k], axis=0)[a] * rng.random(n)[:, None]
    ang = rng.uniform(0, TAU, n)
    q = line[k][a] + along + side[a] * (rng.choice([-1, 1], n) * 0.062)[:, None] + (side[a] * np.cos(ang)[:, None] - U[k][a] * np.sin(ang)[:, None]) * (r[a] * rng.uniform(0.95, 1.12, n))[:, None]
    specks(f"{tag}pollen{i}", go(q), rng.uniform(0.006, 0.011, n), mix(lin("#fdf6d8"), lin("#f8e6a2"), rng.random(n)), M["grain"], rng)


def spathes(M, tag, at, R, size=1.0, seed=0, tight=1.0, up=0.0):
    rng = np.random.default_rng(seed)
    for i, (L, az, wd, z) in enumerate(((5.4, 215, 1.35, -6.6 + up), (4.7, 20, 1.25, -6.2 + up))):
        W = lambda u: wd * spline(u, (0, 1.05), (0.25, 1.0), (0.5, 1), (0.75, 0.72), (0.92, 0.3), (1, 0.03))
        R0 = lambda u: spline(u, (0, 0.40), (0.12, 0.47), (0.35, 0.55 * tight), (0.6, 0.62 * tight), (1, 0.85 * tight))
        th = lambda u: np.radians(spline(u, (0, 72), (0.12, 84), (0.4, 88), (0.7, 84), (1, 66)))
        sh = Sheet(L, th, W, lambda u, v, x: 1 / R0(u) * (1 - 0.5 * ramp(u, 0.55, 1)), (0.36 + 0.03 * i, z), az, ruffle=0.22, wavelength=1.1, seed=seed + 5 * i, nu=140, nv=81, waves=0.10)
        put(f"{tag}spathe{i}", (sh.p * size) @ R.T + at, M["spathe"], uv=sh.uv)


def leaf(M, name, foot, L, lean, bend, width, seed, face=90):
    """Schwertblatt in der Fächerebene (x, z). lean = Neigung nach rechts (+) oder links (-) in Grad, Rücken fast gerade, die innere Schneide läuft zur Spitze."""
    side = 1 if lean >= 0 else -1
    W = lambda u: width / 2 * spline(u, (0, 0.92), (0.3, 1), (0.62, 0.96), (0.8, 0.74), (0.92, 0.36), (1, 0.01))
    th = lambda u: math.radians(90 - abs(lean)) - math.radians(bend) * u**2.2 + 0.010 * noise(rows(u * 3, 0 * u + seed), 6)
    sh = Sheet(L, th, W, lambda u, v, x: 0.09 + 0 * x, (0, 0), 0 if side > 0 else 180, roll=lambda u: math.radians(face) + 0.10 * noise(rows(u * 1.6, 0 * u + seed), 3), ruffle=0.03, wavelength=9, seed=seed, nu=260, nv=41, waves=0.04)
    B = sh.p[:, -1] - sh.p[:, 0]; B = unit(B * np.sign(B[:, :1]) * side)
    put(name, sh.p + (B * (width / 2 - W(sh.u))[:, None] * 0.75)[:, None] + foot, M["leaf"], uv=sh.uv)


def fan(M, name, foot, seed, *blades):
    """Fächer: alle Blätter in einer Ebene, am Grund ineinandergesteckt; das innere steckt jeweils hinter dem äußeren."""
    rng = np.random.default_rng(seed)
    mid = (len(blades) - 1) / 2
    for k, (lean, L, w, bend) in enumerate(blades):
        off = k - mid
        leaf(M, f"{name}{k}", np.asarray(foot) + [0.34 * off, 0.11 * (mid - abs(off)) + 0.05 * (off > 0), 0], L, lean, bend, w, seed + k, 90 + rng.uniform(-7, 7))


def plant(P, M):
    """Blüte, Stiel, Knospe, Blätter."""
    tilt = rot("x", 3) @ rot("y", 4)
    out = flower(P, M, "", tilt)
    foot = tilt @ np.array([0, 0, -3.85])
    z = np.linspace(-46, 0, 120)
    t = (z / 46)
    path = rows(foot[0] + 1.6 * t**2 * np.sign(1) - 0.25 * np.sin(t * 5), foot[1] + 0.9 * t**2, foot[2] + z)
    ribs = 1 + 0.03 * noise(rows(z * 0.8, 0 * z), 3)
    c = mix(lin("#7f9d78"), lin("#91ab8a"), 0.5 + 0.5 * noise(rows(z * 0.5, 0 * z + 4), 8))
    ring = 0.07 * np.exp(-((z + 2.75) / 0.22) ** 2) + 0.05 * np.exp(-((z + 2.35) / 0.18) ** 2)
    tube("stem", path, 0.34 * ribs * (1 - 0.18 * ramp(z, -3, 0)) + ring, M["green"], c, 40)
    spathes(M, "", np.zeros(3), tilt, 1.0, 11)
    if P["bud"]:
        q = dict(P, open=0.0, bee=-1, spin=70, fold_fall=0, fold_arm=0, lift_arm=0, cut=0, without=(), grow=1.0, rub=-1.0, seed=P["seed"] + 1)
        R = rot("y", 17) @ rot("x", 4)
        base = np.array([path[60][0] + 4.7, path[60][1] - 1.0, -12.2])
        flower(q, M, "bud.", R, base, 0.80)
        spathes(M, "bud.", base, R, 1.0, 23, 1.22, 2.35)
        a, b = path[52], base + R @ np.array([0, 0, -3.5])
        u = np.linspace(0, 1, 40)[:, None]
        d1, d2 = np.array([1.6, -0.4, 4.0]), R @ np.array([0, 0, 5.0])
        tube("branch", (2 * u**3 - 3 * u**2 + 1) * a + (u**3 - 2 * u**2 + u) * d1 + (-2 * u**3 + 3 * u**2) * b + (u**3 - u**2) * d2, 0.25, M["green"], lin("#86a37e"), 28)
    # kleines Hochblatt, das den Stiel umfasst
    R0 = lambda u: spline(u, (0, 0.37), (0.5, 0.40), (1, 0.60))
    sh = Sheet(4.6, lambda u: np.radians(spline(u, (0, 88), (0.6, 87), (1, 72))), lambda u: 0.95 * spline(u, (0, 1), (0.4, 0.9), (0.75, 0.55), (1, 0.03)), lambda u, v, x: 1 / R0(u), (0.375, -13.6), 200, ruffle=0.05, wavelength=1.5, seed=31, nu=120, nv=61, waves=0.05)
    put("bract", sh.p + [np.interp(-9.7, z, path[:, 0]), np.interp(-9.7, z, path[:, 1]), 0], M["leaf"], uv=sh.uv * [1, 0.45] + [0, 0.55])
    if P["leaves"]:
        fan(M, "leafA", (0.2, 0.85, -22.0), 70, (-31, 21.5, 2.3, 9), (-21, 20.5, 2.45, 4), (-11, 16.5, 2.3, 3), (-3, 14.4, 2.0, 2), (7, 15.8, 2.1, 3), (17, 19.8, 2.45, 5), (27, 21.8, 2.4, 9))
        fan(M, "leafB", (12.5, 6.5, -25.8), 90, (-14, 18.5, 2.1, 3), (-4, 22, 2.3, 4), (6, 19.5, 2.1, 4), (17, 23, 2.3, 8))
        fan(M, "leafC", (-13.0, 5.0, -25.0), 110, (-17, 21, 2.2, 7), (-6, 23, 2.3, 3), (5, 19, 2.0, 4))
    return out


# ------------------------------------------------------------------ die Hummel
WINGS = 7


def wing_mat():
    H, V = 512, 256
    u, v = np.meshgrid(np.linspace(0, 1, H), np.linspace(-1, 1, V), indexing="ij")
    a = np.zeros((H, V))
    def line(*pts, w=0.028):
        nonlocal a
        for (u0, v0), (u1, v1) in zip(pts[:-1], pts[1:]):
            dx, dy = (u1 - u0) * 3.2, v1 - v0
            t = np.clip((((u - u0) * 3.2) * dx + (v - v0) * dy) / (dx * dx + dy * dy), 0, 1)
            a = np.maximum(a, np.exp(-((((u - u0) * 3.2 - t * dx) ** 2 + (v - v0 - t * dy) ** 2) ** 0.5 / w) ** 2))
    line((0, 0.9), (0.45, 0.93), (0.70, 0.95), (0.9, 0.75), w=0.07)
    line((0, 0.5), (0.3, 0.55), (0.5, 0.62), (0.62, 0.92)); line((0.5, 0.62), (0.72, 0.60), (0.80, 0.86))
    line((0, 0.0), (0.25, 0.08), (0.45, 0.10), (0.66, 0.16), (0.78, 0.22)); line((0.30, 0.55), (0.33, 0.09)); line((0.52, 0.62), (0.50, 0.11))
    line((0.62, 0.61), (0.63, 0.15)); line((0.72, 0.60), (0.75, 0.20)); line((0, -0.35), (0.3, -0.42), (0.52, -0.55)); line((0.33, 0.09), (0.36, -0.44)); line((0.50, 0.11), (0.54, -0.35), (0.52, -0.55))
    m, N, L, p, out = nodes("wing")
    t = N.new("ShaderNodeTexImage"); t.image = picture("wing", 1 - (1 - np.clip(0.07 + 0.80 * a + 0.08 * ramp(u, 0.75, 1), 0, 0.97)) ** (1 / WINGS))
    L.new(t.outputs["Color"], p.inputs["Alpha"])
    p.inputs["Base Color"].default_value = (*lin("#6b5a48"), 1); p.inputs["Roughness"].default_value = 0.38
    p.inputs["Specular IOR Level"].default_value = 0.22
    return m


NEAR = -33.0  # Blickrichtung der Nahaufnahmen, Grad ab Hängeblatt 0
OLD0, OLD1, NEW0, NEW1 = lin("#ffd84a"), lin("#f6b62e"), lin("#fdf6d8"), lin("#f6e7ae")  # fremder Pollen goldgelb, eigener cremeweiß
BLACK, YELLOW, WHITE = lin("#15110e"), lin("#f3b62a"), lin("#efe9dc")


def bumblebee(M, B, at, fly=0.0, rub=0.0, fresh=0.0, tongue=0.0, seed=5, step=0.0, legs=0.0, narrow=0.0):
    """Dunkle Erdhummel, 1,5 cm lang. Eigene Achsen: x nach vorn, z nach oben, Nullpunkt = Brustmitte. B = Drehmatrix (Spalten = Achsen)."""
    rng = np.random.default_rng(seed)
    at = np.asarray(at, float)
    if "wing" not in M: M["wing"] = wing_mat()
    tail = rot("y", -14)
    parts = (("thorax", (0, 0, 0), (0.27, 0.285, 0.25), np.eye(3), 15000, 0.135), ("belly", (-0.60, 0, -0.07), (0.47, 0.345, 0.30), tail, 17000, 0.105), ("head", (0.35, 0, -0.09), (0.115, 0.165, 0.17), rot("y", 20), 3800, 0.085))
    top = None
    # Reihenfolge des Abstreifens: die Lippe läuft von vorn nach hinten über die Brust
    left = lambda x: 1 - ramp(rub - 0.9 * np.clip((0.26 - x) / 0.50, 0, 1), 0.0, 0.12)
    for part, (name, c, size, Q, n, ln) in enumerate(parts):
        rng = np.random.default_rng(seed * 10 + part)
        c, size = np.array(c), np.array(size)
        blob("bee." + name, at + B @ c, size, M["shell"], BLACK, B @ Q)
        d = unit(rng.normal(0, 1, (n, 3)))
        if name == "head": d = d[(d[:, 0] < 0.75)]
        n = len(d)
        root, nn = d * size, unit(d / size)
        back = np.array([-1.0, 0, 0])
        l = ln * rng.uniform(0.65, 1.2, n) * (1 - 0.35 * (d[:, 2] < -0.3))
        way = unit(nn + back * 0.42 + rng.normal(0, 0.20, (n, 3)))
        k = np.linspace(0, 1, 5)[None, :, None]
        way = way[:, None] * k * l[:, None, None] + (back + rng.normal(0, 0.35, (n, 3)))[:, None] * k**2 * 0.35 * l[:, None, None]
        x = d[:, 0] + rng.normal(0, 0.07, n)
        col = np.tile(BLACK, (n, 1))
        if name == "thorax": col[x > 0.36] = YELLOW
        if name == "belly": col[(x < 0.46) & (x > 0.06)] = YELLOW; col[x < -0.48] = WHITE
        col = col * rng.uniform(0.7, 1.25, (n, 1))
        wr = root @ Q.T + c
        ww = way @ Q.T
        if name == "thorax":
            spot = np.exp(-(wr[:, 1] / 0.15) ** 2) * ramp(wr[:, 2], 0.08, 0.2) * ramp(wr[:, 0], 0.27, 0.12)
            soft = rng.uniform(0.1, 0.9, n)
            col = mix(col, OLD0, np.clip(spot * soft * (0.12 + 0.88 * left(wr[:, 0])), 0, 1))
            col = mix(col, NEW0, np.clip(spot * soft * ramp(fresh, 0, 1), 0, 1))
            pick = np.flatnonzero(rng.random(n) < spot * 0.62)
            pick = pick[rng.permutation(len(pick))]
            top = (wr[pick, None] + ww[pick])[np.arange(len(pick)), rng.integers(3, 5, len(pick))]
        hair("bee.fur." + name, at + wr @ B.T, ww @ B.T, 0.0042, col * 0.6, np.clip(col, 0, 1), M["fur"], 0.25)
    rng = np.random.default_rng(seed * 10 + 7)
    for k, (tag, c0, c1) in enumerate((("old", OLD0, OLD1), ("new", NEW0, NEW1))):
        t = top[k::2][:800]; n = len(t)
        order, stay = rng.random(n), rng.random(n) < 0.10
        big = np.maximum(left(t[:, 0] + 0.05 * (order - 0.5)), stay * 1.0) if k == 0 else ramp(fresh * 1.1 - order, 0, 0.1)
        q = np.repeat(t, 4, 0) + rng.normal(0, 0.016, (n * 4, 3)) + [0, 0, 0.01]
        size = (0.005 + 0.010 * rng.random(n * 4) ** 1.6) * np.repeat(big, 4)
        specks(f"bee.pollen.{tag}", at + q @ B.T, size, mix(c0, c1, rng.random(n * 4)), M["grain"], np.random.default_rng(seed + k))
    for sg in (-1, 1):
        blob(f"bee.eye{sg}", at + B @ np.array([0.375, 0.135 * sg, -0.07]), (0.075, 0.04, 0.115), M["shell"], lin("#0b0908"), B @ rot("y", 20) @ rot("z", 18 * sg))
        a = np.array([[0.44, 0.05 * sg, -0.02], [0.50, 0.09 * sg, 0.01], [0.55, 0.13 * sg, 0.01], [0.65, 0.17 * sg, -0.06], [0.72, 0.19 * sg, -0.16]])
        u = np.linspace(0, 1, 26); a = np.stack([spline(u, *zip(np.linspace(0, 1, 5), a[:, i])) for i in range(3)], -1)
        a = (a - a[0]) @ rot("y", 38 * narrow).T * [1, 1 - 0.4 * narrow, 1] + a[0]
        tube(f"bee.feeler{sg}", at + a @ B.T, 0.016 + 0.004 * np.sin(u * 60), M["shell"], lin("#1a1410"), 10)
        for j, (x, reach, dx) in enumerate(((0.16, 0.36, 0.26), (0.0, 0.46, 0.02), (-0.15, 0.44, -0.34))):
            sw = 0.09 * math.sin(step * TAU + j * 2.1 + (0 if sg > 0 else math.pi)) * (1 - legs)
            reach, low = reach * (1 - (0.42 if j == 1 else 0.26) * narrow), -0.42 + 0.12 * legs + (0.13 if j == 1 else 0.10) * narrow
            q = np.array([[x, 0.12 * sg, -0.16], [x + dx * 0.45 + sw * 0.5, (reach - 0.02) * sg, -0.06 - 0.10 * legs], [x + dx * 0.95 + sw, (reach + 0.07) * sg, low + 0.12], [x + dx * 1.35 + sw, (reach + 0.11) * sg, low]])
            u = np.linspace(0, 1, 40)
            path = np.stack([np.interp(u, (0, 0.36, 0.74, 1), q[:, i]) for i in range(3)], -1)
            for _ in range(2): path[1:-1] = (path[:-2] + 2 * path[1:-1] + path[2:]) / 4
            rad = spline(u, (0, 0.035), (0.2, 0.045), (0.36, 0.030), (0.55, 0.042 + 0.018 * (j == 2)), (0.74, 0.026), (1, 0.012))
            tube(f"bee.leg{j}{sg}", at + path @ B.T, rad, M["shell"], lin("#1a1511"), 12)
            rng = np.random.default_rng(seed * 100 + 10 * j + sg)
            n = 900
            i = rng.integers(3, 34, n)
            d = unit(rng.normal(0, 1, (n, 3)))
            hair(f"bee.leghair{j}{sg}", at + (path[i] + d * rad[i][:, None] * 0.8) @ B.T, ((d + [0, 0, -0.3])[:, None] * np.linspace(0, 1, 4)[None, :, None] * rng.uniform(0.03, 0.075, n)[:, None, None]) @ B.T, 0.0034, BLACK, BLACK * 2.0, M["fur"], 0.25)
        for j, (L, w, x, out_) in enumerate(((1.30, 0.235, 0.03, 13), (0.92, 0.19, -0.09, 20))):
            open_ = 78 - 25 * j
            yaw = (out_ + 2 * j) * (1 - fly) + open_ * fly
            sh = Sheet(L, lambda u: np.radians(5 - 10 * u), lambda u: w * spline(u, (0, 0.16), (0.2, 0.55), (0.6, 1.0), (0.85, 0.86), (0.96, 0.5), (1, 0.05)), lambda u, v, x: 0.5 + 0 * x, (0, 0), 0, seed=j, nu=70, nv=31, waves=0.02)
            q = sh.p * [1, 1, 1]
            uv = sh.uv.copy()
            if sg > 0: uv[..., 0] = 1 - uv[..., 0]
            q = q @ rot("x", (24 if sg > 0 else -24) * (1 - fly) + 0) .T
            q = q @ rot("y", -7 - 22 * fly).T @ rot("z", 180 - yaw * sg).T
            for c in range(WINGS):  # Schlagunschärfe: fächert sich mit fly auf, angelegt liegen alle Kopien übereinander
                w_ = rot("x", sg * fly * (12 + 46 * math.cos(math.pi * (c + 0.5) / WINGS)))
                put(f"bee.wing{j}{sg}{c}", at + (q @ w_.T + [x, 0.19 * sg, 0.17 + 0.012 * j + 0.0006 * c]) @ B.T, M["wing"], uv=uv)
    if tongue > 0:
        u = np.linspace(0, 1, 20)
        tube("bee.tongue", at + rows(0.40 + 0.55 * u * tongue, 0 * u, -0.22 - 0.18 * u * tongue) @ B.T, 0.014 * (1 - 0.6 * u), M["shell"], lin("#5a3018"), 8)


def bee_way(P, keep, arms):
    """Lage der Brust auf dem Hängeblatt, abgestreifter Pollen, Biegung der Lippe."""
    sh, t = keep[0][0], float(P["bee"])
    if t < 0: return dict(rub=max(P["rub"], 0.0), flex=0.0, s=0.0, lip=0.0, press=0.0)
    lip = arms[0].at(np.array([NECK + 0.755 * (ARM_L - NECK)]), np.array([0.0]))[0]
    mid = sh.p[:, len(sh.v) // 2]
    s_lip = float(np.interp(np.hypot(lip[0], lip[1]), np.hypot(mid[:130, 0], mid[:130, 1]), sh.l[:130]))
    s = float(spline(t, (0.35, s_lip + 0.88), (0.7, s_lip + 0.05), (1, s_lip - 0.74)))
    x = s - s_lip                       # wo die Lippe über der Hummel steht, + = Kopf
    rub = P["rub"] if P["rub"] >= 0 else float(np.clip((0.34 - x) / 0.58, 0, 1))
    under = float(ramp(x, 0.62, 0.30) * ramp(x, -1.25, -0.95))
    turn = 1 - 2 * float(ramp(t, 1.0, 0.86)) if P["out"] else 1.0
    return dict(rub=rub, s=s, lip=s_lip, press=float(ramp(t, 0.72, 0.9)), flex=under * (-62 if turn > 0 else -30) * turn)


def bee_path(P, keep, way):
    """Ort und Haltung. bee: 0.35 gelandet, 0.7 Lippe am Rücken, 1 am Nektar; air > 0 = im Flug."""
    sh, t, s = keep[0][0], float(P["bee"]), way["s"]
    n = UP * sh.normals()
    pt = lambda x, field=None: sh.at(np.array([x]), np.array([0.0]), field)[0]
    N, X = unit(pt(s, n)), unit(pt(s - 0.35) - pt(s + 0.35))
    Y = unit(np.cross(N, X)); B = np.stack([X, Y, np.cross(X, Y)], -1)
    p = pt(s) + B[:, 2] * (0.50 - 0.07 * float(ramp(t, 0.70, 0.95)))
    a = float(P["air"])
    if a > 0:
        # Bildrichtungen der Nahaufnahme, in der die Hummel zu sehen ist
        z = math.radians(NEAR); far, near = np.array([-math.sin(z), math.cos(z), 0]), np.array([math.cos(z), math.sin(z), 0])
        up = np.array([0, 0, 1.0])
        if P["out"]: off = far * 30 * a**1.5 + up * (3.0 * a**0.6 * (1 - a) - 1.5 * a - 1.6 * float(ramp(a, 0.07, 0.2))) + near * (2 * a**0.8 - 5 * a**2)
        else: off = far * 30 * a**1.25 + up * (2.4 * a**0.55 * (1 - a) ** 2 - 3.5 * a) + near * 4.0 * a**0.9
        b = P["beat"]
        off = off + ramp(a, 0, 0.12) * (up * 0.16 * math.sin(b * 0.55) + near * 0.13 * math.sin(b * 0.37 + 1) + far * 0.10 * math.sin(b * 0.43 + 2))
        p = p + off
        go_ = unit(far * 0.95 + near * 0.25 + up * 0.10) if P["out"] else unit(-far * 0.95 - near * 0.18 - up * 0.05)
        Y = unit(np.cross(up, go_)); F = np.stack([go_, Y, np.cross(go_, Y)], -1) @ rot("y", -10)
        k = float(ramp(a, 0.0, 0.16 if P["out"] else 0.10))
        q = Matrix(B.tolist()).to_quaternion().slerp(Matrix(F.tolist()).to_quaternion(), k)
        B = np.array(q.to_matrix())
    return p, B


# ------------------------------------------------------------------ Bühne
def setup(size, samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    pr = bpy.context.preferences.addons["cycles"].preferences
    pr.compute_device_type = "METAL"; pr.get_devices()
    for d in pr.devices: d.use = d.type == "METAL"
    y = sc.cycles
    y.device = "GPU"
    y.samples, y.use_adaptive_sampling, y.adaptive_threshold = samples, True, 0.01
    y.use_denoising, y.denoiser = True, "OPENIMAGEDENOISE"
    y.denoising_input_passes, y.denoising_prefilter = "RGB_ALBEDO_NORMAL", "ACCURATE"
    y.seed = 7
    y.max_bounces, y.diffuse_bounces, y.glossy_bounces, y.transmission_bounces, y.transparent_max_bounces = 12, 6, 3, 8, 64
    y.caustics_reflective = y.caustics_refractive = False
    sc.cycles_curves.shape = "THICK"
    sc.render.resolution_x, sc.render.resolution_y = size
    sc.render.image_settings.file_format, sc.render.image_settings.quality = "JPEG", 95
    sc.view_settings.view_transform, sc.view_settings.look = VIEW
    w = bpy.data.worlds.new("sky"); sc.world = w; w.use_nodes = True
    cam = bpy.data.cameras.new("cam"); co = bpy.data.objects.new("cam", cam); sc.collection.objects.link(co); sc.camera = co
    cam.clip_start, cam.clip_end = 0.5, 2000
    return sc


def look(ob, eye, target):
    ob.location = eye
    ob.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()


def lamp(name, at, to, size, power, colour):
    l = bpy.data.lights.new(name, "AREA"); l.shape, l.size, l.energy, l.color = "DISK", size, power, tuple(lin(colour))
    o = bpy.data.objects.new(name, l); bpy.context.scene.collection.objects.link(o); look(o, at, to)
    o.visible_camera = False
    return o


def sun(sc, toward, power, colour, angle):
    """Sonne aus der Richtung `toward` (vom Ziel zur Sonne)."""
    l = bpy.data.lights.new("sun", "SUN"); l.energy, l.color, l.angle = power, tuple(lin(colour)), math.radians(angle)
    o = bpy.data.objects.new("sun", l); sc.collection.objects.link(o); look(o, unit(np.asarray(toward, float)) * 100, (0, 0, 0))


def paper(sc, target, dist, gain=1.0):
    """Heller Papierhintergrund mit weichem Streiflicht. Leuchtet selbst, damit das Gegenlicht ihn nicht dunkel macht."""
    if "paper" not in bpy.data.materials:
        H, V = 720, 1280
        y, x = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 16 / 9, V), indexing="ij")
        c = mix(lin("#e0cfb8"), lin("#d8c3a4"), ramp(x + 0.35 * y, 0.2, 2.0))
        band = lambda pos, w, tilt: np.exp(-(((x + tilt * y) - pos) / w) ** 2)
        soft = 0.20 * band(0.22, 0.13, 0.5) + 0.10 * band(0.62, 0.10, 0.55) + 0.13 * band(2.0, 0.16, 0.5)
        crease = fbm(rows(x * 1.3 + 0.8 * y, y * 1.1), 4, 77)
        c = c * (1 - soft - 0.10 * ramp(y, 0.35, 0.0) + 0.035 * crease)[..., None] * (1 + 0.012 * noise(rows(x * 400, y * 400), 3))[..., None]
        m, N, L, p, out = nodes("paper")
        t, e = N.new("ShaderNodeTexImage"), N.new("ShaderNodeEmission")
        t.image = picture("paper", c); L.new(t.outputs["Color"], e.inputs["Color"]); L.new(e.outputs[0], out.inputs["Surface"])
    e = bpy.data.materials["paper"].node_tree.nodes["Emission"]; e.inputs["Strength"].default_value = gain
    cam = sc.camera
    d = unit(np.array(target, float) - np.array(cam.location)); reach = np.linalg.norm(np.array(target, float) - np.array(cam.location)) + dist
    side = unit(np.cross(d, [0, 0, 1.0])); up = np.cross(side, d)
    w = reach * 36 / cam.data.lens / 2 * 1.12; h = w * 9 / 16
    o = np.array(cam.location) + d * reach + (side * cam.data.shift_x + up * cam.data.shift_y) * reach * 36 / cam.data.lens
    q = np.array([[o - side * w - up * h, o - side * w + up * h], [o + side * w - up * h, o + side * w + up * h]])
    ob = put("paper", q, bpy.data.materials["paper"], uv=[[[0, 0], [0, 1]], [[1, 0], [1, 1]]])
    ob.visible_shadow = False
    return ob


def world(sc, colour, strength):
    b = sc.world.node_tree.nodes["Background"]
    b.inputs[0].default_value, b.inputs[1].default_value = (*lin(colour), 1), strength


# ------------------------------------------------------------------ die drei Bilder
def shot_blute(P, sc, M, view=0):
    plant(P, M)
    a = math.radians(-90 + view)
    target = np.array([2.6, 0, -2.0])
    eye = target + 80 * np.array([math.cos(a), math.sin(a), 0.16])
    look(sc.camera, eye, target)
    sc.camera.data.lens = 85
    sc.camera.data.dof.use_dof = not P["clay"]; sc.camera.data.dof.focus_distance, sc.camera.data.dof.aperture_fstop = 79, 0.42
    world(sc, "#e9e4dc", 0.45)
    paper(sc, target, 70, 1.0)
    back = np.array([math.cos(a), math.sin(a), 0]); side = np.array([-math.sin(a), math.cos(a), 0])
    sun(sc, back * -0.72 + side * -0.55 + np.array([0, 0, 0.62]), 14.0, "#fff0d6", 3.0)
    lamp("vorn", target + back * 60 - side * 40 + [0, 0, 35], target, 45, 13000, "#fff4e6")
    lamp("kante", target - back * 25 + side * 40 + [0, 0, 10], target, 14, 5000, "#eef0ff")


def close(P, sc, M, az, lift, dist, target, lens, fstop, sun_from, power, fill):
    """Nahaufnahme: Hängeblatt 0 zeigt nach +x, az = Blickrichtung um den Stiel in Grad."""
    a, e = math.radians(az), math.radians(lift)
    target = np.array(target, float)
    eye = target + dist * np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
    look(sc.camera, eye, target)
    d = sc.camera.data; d.lens = lens
    d.dof.use_dof, d.dof.focus_distance, d.dof.aperture_fstop = not P["clay"], dist, fstop
    world(sc, "#efe9e0", 0.55)
    paper(sc, target, 45, 1.0)
    back = np.array([math.cos(a), math.sin(a), 0]); side = np.array([-math.sin(a), math.cos(a), 0])
    sun(sc, back * sun_from[0] + side * sun_from[1] + np.array([0, 0, sun_from[2]]), power, "#fff0d6", 3.5)
    lamp("vorn", target + back * 30 - side * 16 + [0, 0, 14], target, 18, fill, "#fff4e6")


def shot_schnitt(P, sc, M, view=0):
    plant(dict(P, bud=0, leaves=0), M)
    close(P, sc, M, -42 + view, 3, 44, (3.0, 0, 2.05), 200, 1.4, (-0.55, 0.55, 0.75), 6.0, 4200)


def shot_hummel(P, sc, M, view=0):
    plant(dict(P, bud=0, leaves=0), M)
    close(P, sc, M, -46 + view, 15, 34, (4.32, 0.31, 2.05), 215, 1.0, (-0.25, 0.85, 0.60), 7.0, 4500)


# ------------------------------------------------------------------ die zwei Bildfolgen
SPIN = -62.0   # Ruhelage: Hängeblatt 0 zeigt nach vorn rechts
FPS = 24
# az = Kamera um den Stiel (Grad, Welt), width = Bildbreite in cm an der Schärfeebene, blur = Öffnung in mm
# px, py = wo das Ziel im 1920x1080-Bild liegt. iris: Worte rechts oben, Knöpfe unten, also Blüte links der Mitte. bloom: Worte links oben, also rechts.
REST = dict(az=-90.0, lift=8.0, width=35.5, lens=85.0, target=(0.0, 0.0, 0.8), blur=190.0, px=690, py=400)
TUNNEL = dict(az=SPIN - 22, lift=3.0, width=11.0, lens=190.0, target=(0.0, 0.0, 1.6), blur=150.0, local=1, px=560, py=400)
BEE = dict(az=SPIN + NEAR, lift=7.0, width=9.2, lens=200.0, target=(3.0, 0.0, 1.9), blur=170.0, local=1, px=665, py=285)
BUD = dict(REST, width=41.0, target=(0.0, 0.0, 2.1), px=1230, py=405)
OPEN = dict(REST, px=1230)
TILT = rot("x", 3) @ rot("y", 4)


def ease(f, a, b):
    """0 vor a, 1 ab b, ruckfrei (Geschwindigkeit und Beschleunigung null an den Enden)."""
    k = min(max((f - a) / (b - a), 0.0), 1.0)
    return k**3 * (k * (6 * k - 15) + 10)


def world_target(c):
    t = np.array(c["target"], float)
    return TILT @ rot("z", SPIN) @ t if c.get("local") else t


def between(a, b, k):
    """Kamera zwischen zwei Lagen: Breite und Brennweite logarithmisch, das Ziel wandert mit dem Bildausschnitt."""
    ta, tb = world_target(a), world_target(b)
    if k <= 0: return dict(a, target=tuple(ta), local=0)
    if k >= 1: return dict(b, target=tuple(tb), local=0)
    g = lambda n: math.exp(math.log(a[n]) * (1 - k) + math.log(b[n]) * k)
    w = g("width")
    q = (w - a["width"]) / (b["width"] - a["width"]) if a["width"] != b["width"] else k
    l = lambda n: a[n] * (1 - k) + b[n] * k
    return dict(az=l("az"), lift=l("lift"), width=w, lens=g("lens"), blur=l("blur"), target=tuple(ta * (1 - q) + tb * q), px=a["px"] * (1 - q) + b["px"] * q, py=a["py"] * (1 - q) + b["py"] * q, local=0)


def seq_iris(f):
    """0-119 Drehung, 120-167 aufklappen, 168-191 zu, 192-407 Hummel."""
    p, cam = dict(spin=SPIN), between(REST, REST, 0)
    if f < 120: cam["az"] = REST["az"] + 3.0 * f
    elif f < 192:
        k = ease(f, 120, 160) * (1 - ease(f, 168, 192))
        cam = between(REST, TUNNEL, k)
        p.update(fold_fall=62 * k, fold_arm=30 * k)
    else:
        k = ease(f, 200, 238) * (1 - ease(f, 368, 406))
        cam = between(REST, BEE, k)
        if f >= 196 and f < 386:
            out = f >= 304
            t = 0.35 + 0.35 * ease(f, 240, 262) + 0.30 * ease(f, 260, 286) if not out else 1 - 0.65 * ease(f, 304, 342)
            air = (1 - (f - 196) / 40) if f < 236 else 0.0          # Anflug, bremst zum Blatt hin
            air = max(air, 0) ** 1.4 if not out else max((f - 348) / 38, 0) ** 1.7
            fly = 1 - ease(f, 236, 245) if not out else ease(f, 341, 349)
            p.update(bee=t, air=air, out=int(out), fly=fly, beat=float(f) if air > 0 else 0.0, fresh=ease(f, 280, 300))
            on = ease(f, 233, 243) * (1 - ease(f, 344, 354))         # ihr Gewicht drückt das Hängeblatt etwas hinunter
            p["fold_fall"] = 3 * on + 5 * float(ramp(t, 0.6, 1.0))
            if out: p["rub"] = 1.0
        elif f >= 386: p["rub"] = 1.0
    return p, cam


def seq_bloom(f):
    """0 = Knospe, 143 = offen, letzte Lage = Ruhelage der Folge iris, nur im Bild weiter rechts."""
    k = f / 143
    o = 1.0 if f >= 143 else k + 0.10 * math.sin(math.pi * k) * (0.5 - k)
    return dict(spin=SPIN, open=o, grow=0.86 + 0.14 * ease(f, 0, 70)), between(BUD, OPEN, ease(f, 20, 143))


SEQ = dict(iris=(seq_iris, 408), bloom=(seq_bloom, 144))


def stage(sc, cam):
    """Ein Licht für beide Folgen, mit der Kamera um den Stiel gedreht: es sieht aus, als drehe sich die Pflanze."""
    a, e = math.radians(cam["az"]), math.radians(cam["lift"])
    t = np.array(cam["target"], float)
    dist = cam["width"] * cam["lens"] / 36
    look(sc.camera, t + dist * np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)]), t)
    d = sc.camera.data; d.lens = cam["lens"]
    d.shift_x, d.shift_y = (960 - cam["px"]) / 1920, (cam["py"] - 540) / 1920
    d.dof.use_dof, d.dof.focus_distance, d.dof.aperture_fstop = True, dist, cam["lens"] / cam["blur"]
    back, side, up = np.array([math.cos(a), math.sin(a), 0]), np.array([-math.sin(a), math.cos(a), 0]), np.array([0, 0, 1.0])
    world(sc, "#eee2d0", 0.62)
    ob = paper(sc, t, 60, 1.0)
    ob.visible_diffuse = ob.visible_glossy = ob.visible_transmission = False   # sonst ändert sich das Licht mit dem Bildausschnitt
    sun(sc, back * -0.50 + side * 0.62 + up * 0.66, 10.5, "#fff0d6", 3.0)
    lamp("vorn", back * 60 - side * 25 + up * 32, (0, 0, 0), 45, 17000, "#fff4e6")
    lamp("kante", back * -25 - side * 40 + up * 10, (0, 0, 0), 14, 5000, "#eef0ff")


def check(tag):
    """Durchstechen messen: welche Teile der Hummel schneiden Blütenteile? Gibt Paare und die Zahl der Flächen aus."""
    from mathutils.bvhtree import BVHTree
    tree = {}
    for o in bpy.data.objects:
        if o.type == "MESH" and (o.name.startswith("bee.") and "pollen" not in o.name and "wing" not in o.name or o.name in ("fall0", "fall1", "fall2", "arm0", "arm1", "arm2", "lip0", "filament0", "anther0-1", "anther01", "standard0", "standard1", "standard2")):
            me = o.data; v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", v)
            tree[o.name] = BVHTree.FromPolygons(v.reshape(-1, 3).tolist(), [tuple(q.vertices) for q in me.polygons])
    hit = [f"{a[4:]}x{b}:{len(tree[a].overlap(tree[b]))}" for a in tree if a.startswith("bee.") for b in tree if not b.startswith("bee.") and tree[a].overlap(tree[b])]
    if "bee.thorax" in bpy.data.objects:
        w = lambda n: np.array([v.co[:] for v in bpy.data.objects[n].data.vertices])
        th, an, lp = w("bee.thorax"), w("anther01"), w("lip0"); d = lambda a, b: np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)).min()
        hit.insert(0, f"[Brust-Beutel {d(th, an):.2f} Brust-Lippe {d(th, lp):.2f} Bauch-Lippe {d(w('bee.belly'), lp):.2f}]")
    print("PRUEF", tag, " ".join(hit) or "frei", flush=True)


def film(sc, a, over):
    """Bildfolge rechnen. Vorhandene Bilder bleiben, gleiche Lagen werden kopiert statt neu gerechnet."""
    import json, shutil
    fn, total = SEQ[a.seq]
    M = None
    key = lambda f: json.dumps(fn(f), sort_keys=True, default=float)
    todo = []
    for part in a.frames.split(","):
        x = [int(q) for q in part.split(":")]
        todo += range(x[0], min(x[1] if len(x) > 1 else x[0] + 1, total), x[2] if len(x) > 2 else 1)
    first = {}
    for f in range(total): first.setdefault(key(f), f)
    name = lambda f: os.path.join(a.out, f"{f:04d}.png")
    for f in todo:
        if os.path.exists(name(f)) and not a.check: continue
        g = first[key(f)]
        if g != f and os.path.exists(name(g)) and not a.check:
            shutil.copyfile(name(g), name(f)); print(f"BILD {name(f)} = {g}", flush=True); continue
        t = time.time()
        q, cam = fn(f)
        if a.cam:  # nur zum Ausprobieren: az (ab Hängeblatt 0), lift, width, Ziel x, z in Blütenachsen
            az, lift, width, tx, tz, px, py = map(float, a.cam.split(","))
            c = dict(az=SPIN + az, lift=lift, width=width, target=(tx, 0.0, tz), local=1, px=px, py=py); cam = dict(cam, **c); cam["target"] = tuple(world_target(cam))
        p = {**P, **q, **over}; p["seed"] = int(p["seed"])
        clear()
        M = M or materials(p)
        plant(p, M)
        if a.check: check(f); continue
        stage(sc, cam)
        built = time.time() - t
        sc.render.filepath = name(f)[:-4] + ".tmp.png"
        bpy.ops.render.render(write_still=True)
        os.replace(sc.render.filepath, name(f))
        print(f"BILD {name(f)} gebaut {built:.1f}s gesamt {time.time() - t:.1f}s", flush=True)


SHOTS = dict(blute=(shot_blute, dict(spin=26)), schnitt=(shot_schnitt, dict(cut=1, lift_arm=5, without=("standard2", "fall2", "arm2"))), hummel=(shot_hummel, dict(bee=0.67)))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--shot", default="blute"); a.add_argument("--out", required=True)
    a.add_argument("--size", default="640x360"); a.add_argument("--samples", type=int, default=48)
    a.add_argument("--set", action="append", default=[]); a.add_argument("--views", default="0"); a.add_argument("--spins"); a.add_argument("--name", default="")
    a.add_argument("--view"); a.add_argument("--region")  # x0,y0,x1,y1 in 0..1: nur dieser Ausschnitt
    a.add_argument("--seq"); a.add_argument("--frames", default="0:9999"); a.add_argument("--check", action="store_true"); a.add_argument("--cam")  # Folge iris|bloom, Bilder a:b oder a:b:schritt, mit Komma getrennt
    a = a.parse_args(sys.argv[sys.argv.index("--") + 1:])
    os.makedirs(a.out, exist_ok=True)
    sc = setup([int(x) for x in a.size.split("x")], a.samples)
    if a.region:
        r = sc.render; r.use_border = r.use_crop_to_border = True
        r.border_min_x, r.border_min_y, r.border_max_x, r.border_max_y = map(float, a.region.split(","))
    over = {}
    for s in a.set:
        k, v = s.split("="); over[k] = tuple(v.split(",")) if k == "without" else float(v)
    if a.view: VIEW[:] = a.view.split(",")
    sc.view_settings.view_transform = VIEW[0]; sc.view_settings.look = VIEW[1]
    if a.seq:
        sc.render.image_settings.file_format, sc.render.image_settings.color_mode, sc.render.image_settings.compression = "PNG", "RGB", 30
        return film(sc, a, over)
    M = None
    for name in a.shot.split(","):
        fn, own = SHOTS[name]
        p = {**P, **own, **over}; p["seed"] = int(p["seed"])
        for view in (a.spins or a.views).split(","):
            t = time.time()
            if a.spins: p["spin"], turn = float(view), 0.0
            else: turn = float(view)
            clear()
            M = M or materials(p)
            fn(p, sc, M, turn)
            built = time.time() - t
            sc.render.filepath = os.path.join(a.out, name + a.name + ("" if view == "0" else "_v" + view) + ".jpg")
            bpy.ops.render.render(write_still=True)
            print(f"BILD {sc.render.filepath} gebaut {built:.1f}s gesamt {time.time() - t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
