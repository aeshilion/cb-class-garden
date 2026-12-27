"""The border as a cut-out block of garden, one picture per moment of the year.
blender -b --python-exit-code 1 --python scene.py -- --out DIR --months 0.5,3.9 [--size 1920x1080] [--samples 128]
blender ... -- --out DIR --frames 0:576 --per-month 48        (existing pictures are skipped)
blender ... -- --shot planting --out DIR --frames 0:400       (a scene of films.py)"""
import argparse, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
import numpy as np
from mathutils import Vector
from mesh import *
import plants
from plants import FRONT, BACK, HALF, ground, at, curve

DEEP = -0.56


def put(name, bag, material, smooth=True):
    v, f, c = bag.arrays()
    ob = bpy.data.objects.get(name)
    old = ob.data if ob else None
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", v.ravel())
    me.loops.add(len(f) * 4)
    me.loops.foreach_set("vertex_index", f.ravel().astype(np.int32))
    me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(0, len(f) * 4, 4, dtype=np.int32))
    me.attributes.new("Col", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.concatenate([c, np.ones((len(c), 1), np.float32)], 1).ravel())
    me.polygons.foreach_set("use_smooth", np.full(len(f), smooth))
    me.update(calc_edges=True)
    me.materials.append(material)
    if ob:
        ob.data = me
        bpy.data.meshes.remove(old)
    else:
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
    return ob


SNOW = []  # the snow sliders of all materials


def material(name, rough=0.6, through=0.0, bump=0.0, grain=60.0, snow=1.0, sheen=0.0, spec=0.35):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    p, out = N["Principled BSDF"], N["Material Output"]
    col = N.new("ShaderNodeAttribute"); col.attribute_name = "Col"
    geo, tex = N.new("ShaderNodeNewGeometry"), N.new("ShaderNodeTexNoise")
    tex.inputs["Scale"].default_value, tex.inputs["Detail"].default_value = 22, 4
    L.new(geo.outputs["Position"], tex.inputs["Vector"])
    sep = N.new("ShaderNodeSeparateXYZ"); L.new(geo.outputs["Normal"], sep.inputs[0])
    # Snow lies where a face looks up; the slider decides how steep it may be.
    amount = N.new("ShaderNodeValue"); SNOW.append((amount, snow)); amount.outputs[0].default_value = 0
    a = N.new("ShaderNodeMath"); a.operation = "MULTIPLY_ADD"; L.new(tex.outputs["Fac"], a.inputs[0]); a.inputs[1].default_value = 0.7; L.new(sep.outputs["Z"], a.inputs[2])
    b = N.new("ShaderNodeMath"); b.operation = "MULTIPLY_ADD"; L.new(amount.outputs[0], b.inputs[0]); b.inputs[1].default_value = 1.25; L.new(a.outputs[0], b.inputs[2])
    r = N.new("ShaderNodeMapRange"); r.interpolation_type = "SMOOTHSTEP"; L.new(b.outputs[0], r.inputs["Value"])
    r.inputs["From Min"].default_value, r.inputs["From Max"].default_value = 1.72, 2.0
    # None on the cut faces: that is the inside of the ground.
    where = N.new("ShaderNodeSeparateXYZ"); L.new(geo.outputs["Position"], where.inputs[0])
    inside = N.new("ShaderNodeMath"); inside.operation = "GREATER_THAN"; L.new(where.outputs["Y"], inside.inputs[0]); inside.inputs[1].default_value = FRONT + 0.034
    side = N.new("ShaderNodeMath"); side.operation = "LESS_THAN"; L.new(where.outputs["X"], side.inputs[0]); side.inputs[1].default_value = HALF - 0.034
    m1 = N.new("ShaderNodeMath"); m1.operation = "MULTIPLY"; L.new(inside.outputs[0], m1.inputs[0]); L.new(side.outputs[0], m1.inputs[1])
    m2 = N.new("ShaderNodeMath"); m2.operation = "MULTIPLY"; L.new(m1.outputs[0], m2.inputs[0]); L.new(r.outputs["Result"], m2.inputs[1])
    mix_ = N.new("ShaderNodeMix"); mix_.data_type = "RGBA"
    L.new(m2.outputs[0], mix_.inputs[0]); L.new(col.outputs["Color"], mix_.inputs[6]); mix_.inputs[7].default_value = (0.86, 0.90, 0.95, 1)
    L.new(mix_.outputs[2], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value, p.inputs["Specular IOR Level"].default_value = rough, spec
    p.inputs["Sheen Weight"].default_value = sheen
    if bump:
        fine = N.new("ShaderNodeTexNoise"); fine.inputs["Scale"].default_value, fine.inputs["Detail"].default_value = grain, 8
        L.new(geo.outputs["Position"], fine.inputs["Vector"])
        bn = N.new("ShaderNodeBump"); bn.inputs["Strength"].default_value, bn.inputs["Distance"].default_value = bump, 0.01
        L.new(fine.outputs["Fac"], bn.inputs["Height"]); L.new(bn.outputs["Normal"], p.inputs["Normal"])
    if through:
        tr, ms = N.new("ShaderNodeBsdfTranslucent"), N.new("ShaderNodeMixShader")
        L.new(mix_.outputs[2], tr.inputs["Color"]); ms.inputs[0].default_value = through
        L.new(p.outputs[0], ms.inputs[1]); L.new(tr.outputs[0], ms.inputs[2]); L.new(ms.outputs[0], out.inputs["Surface"])
    return m


def setup(size, samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"; prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "METAL"
    sc.cycles.device = "GPU"
    sc.cycles.samples, sc.cycles.use_adaptive_sampling, sc.cycles.adaptive_threshold = samples, True, 0.02
    sc.cycles.use_denoising, sc.cycles.denoiser = True, "OPENIMAGEDENOISE"
    try:
        sc.cycles.denoising_use_gpu = True
    except AttributeError:
        pass
    sc.cycles.seed, sc.cycles.use_animated_seed = 7, False
    sc.cycles.max_bounces, sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces, sc.cycles.transmission_bounces = 6, 3, 2, 4
    sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = False
    sc.render.resolution_x, sc.render.resolution_y = size
    sc.render.use_persistent_data = False
    sc.render.image_settings.file_format, sc.render.image_settings.color_mode = "PNG", "RGB"
    sc.render.image_settings.compression = 30
    sc.view_settings.view_transform, sc.view_settings.look = "AgX", "AgX - Medium High Contrast"
    w = bpy.data.worlds.new("sky"); sc.world = w; w.use_nodes = True
    sun = bpy.data.lights.new("sun", "SUN"); so = bpy.data.objects.new("sun", sun); sc.collection.objects.link(so)
    cam = bpy.data.cameras.new("cam"); co = bpy.data.objects.new("cam", cam); sc.collection.objects.link(co); sc.camera = co
    return sc


def look(ob, eye, target, lens=62):
    ob.location = eye
    ob.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
    ob.data.lens = lens


CAMERA = dict(eye=(1.75, -8.6, 2.55), target=(0.03, 0.05, 0.385), lens=56)


def block(M):
    """Soil with its cut faces, stones, crumbs and the wall behind."""
    rng = np.random.default_rng(5)
    top = Bag()
    x, y = np.meshgrid(np.linspace(-HALF, HALF, 420), np.linspace(FRONT, 0.96, 150), indexing="ij")
    p = np.stack([x, y, ground(x, y) + 0.012 * fbm(np.stack([x * 19, y * 19, 0 * x], -1), 3, 3)], -1)
    dark = lin("#4a3526") * (1 + 0.28 * fbm(np.stack([x * 11, y * 11, 0 * x], -1), 4, 8)[..., None])
    top.grid(p[None], np.clip(dark, 0, 1)[None])
    face = Bag()

    def side(ax, ay, inward, n):
        h = np.linspace(0, 1, 80)[None]
        z = (ground(ax, ay) + 0.012 * fbm(np.stack([ax * 19, ay * 19, 0 * ax], -1), 3, 3))[:, None] * (1 - h) + DEEP * h
        q = np.stack([ax[:, None] + 0 * h, ay[:, None] + 0 * h, z], -1)
        push = 0.014 * fbm(q * 9, 4, 2) + 0.006 * fbm(q * 40, 2, 6)
        q = q + inward * (np.abs(push) * np.minimum(1, h * 30))[..., None]
        d = (ground(ax, ay)[:, None] - z) + 0.05 * fbm(q * 4, 3, 12)
        c = mix(lin("#3a281b"), lin("#6b4a30"), ramp(d, 0.10, 0.27))
        c = mix(c, lin("#a57c4e"), ramp(d, 0.27, 0.44))
        c = mix(c, lin("#b99463"), ramp(d, 0.44, 0.58))
        face.grid(q[None], np.clip(c * (1 + 0.2 * fbm(q * 23, 3, 20)[..., None]), 0, 1)[None])
    xs, ys = np.linspace(-HALF, HALF, 460), np.linspace(FRONT, 0.96, 160)
    side(xs, np.full(460, FRONT), np.array([0, 1.0, 0]), 0)
    side(np.full(160, HALF), ys, np.array([-1.0, 0, 0]), 1)
    side(np.full(160, -HALF), ys, np.array([1.0, 0, 0]), 2)
    crumbs = Bag()
    n = 5200
    cx, cy = rng.uniform(-HALF + 0.015, HALF - 0.015, n), rng.uniform(FRONT + 0.012, 0.7, n)
    s = 0.004 + 0.013 * rng.random(n) ** 3
    balls(crumbs, at(cx, cy, 0.004), np.stack([s, s * rng.uniform(0.7, 1.2, n), s * 0.8], -1), vary(rng, lin("#4d3828"), n, 0.04, 0.22), a=4, b=6, rough=0.45)
    n = 330
    d = rng.uniform(0.06, 0.56, n) ** 0.8
    sx, sz = rng.uniform(-HALF, HALF, n), -d
    s = (0.006 + 0.034 * rng.random(n) ** 3) * (0.5 + d)
    busy = np.min(np.abs(sx[:, None] - np.concatenate([plants.SNOWBULBS, plants.TULIPBULBS])[None]), 1) < 0.075
    s = np.where(busy & (d < 0.32), 0.004, s)
    stones = vary(rng, lin("#b39a78"), n, 0.05, 0.2)
    pos = np.stack([sx, np.full(n, FRONT + 0.004), sz], -1)
    side_ = rng.random(n) < 0.25
    pos[side_] = np.stack([np.full(side_.sum(), HALF - 0.004), rng.uniform(FRONT, 0.9, side_.sum()), sz[side_]], -1)
    balls(crumbs, pos, np.stack([s * 1.25, s, s * 0.8], -1), stones, a=6, b=10, rough=0.3)
    put("top", top, M["soil"]); put("face", face, M["soil"]); put("crumbs", crumbs, M["soil"])
    wall = Bag()
    P, S, C = [], [], []
    tones = [lin(c) for c in ("#c9a877", "#b8925f", "#d2b68a", "#a98a66", "#bfa381", "#9c8468")]
    z, row = ground(0, 0.84) - 0.05, 0
    while z < 0.98:
        h, x = rng.uniform(0.095, 0.155), -HALF
        while x < HALF - 0.02:
            w = min(rng.uniform(0.17, 0.46), HALF - x)
            if HALF - x - w < 0.12:
                w = HALF - x
            P.append([x + w / 2, 0.84 + rng.normal(0, 0.006), z + h / 2]); S.append([w - 0.008, 0.23, h - 0.007]); C.append(tones[rng.integers(6)] * rng.uniform(0.82, 1.1))
            x += w
        z += h
    x = -HALF - 0.02
    caps = []
    while x < HALF:
        w = min(rng.uniform(0.38, 0.6), HALF + 0.02 - x)
        if HALF + 0.02 - x - w < 0.2:
            w = HALF + 0.02 - x
        caps.append((x + w / 2, w)); P.append([x + w / 2, 0.835, z + 0.03]); S.append([w - 0.008, 0.31, 0.062]); C.append(tones[rng.integers(6)] * rng.uniform(0.9, 1.1))
        x += w
    # Age: darker near the ground, a breath of moss here and there.
    P, C = np.array(P), np.array(C)
    C *= (0.72 + 0.28 * ramp(P[:, 2], 0.02, 0.45))[:, None]
    moss = rng.random(len(P)) < 0.16
    C[moss] = mix(C[moss], lin("#7d8a55"), 0.45)
    blocks(wall, P, np.array(S), C, 0.11, 11)
    blocks(wall, np.array([[0, 0.86, z / 2 + 0.01]]), np.array([[2 * HALF - 0.05, 0.15, z]]), lin("#5b4a38")[None], 0.0, 3)
    put("wall", wall, M["stone"])
    return caps, z + 0.06


def snowcap(b, x, y, z):
    """The blanket and its cut edge, a little bulged."""
    b.grid(np.stack([x, y, z], -1)[None], lin("#eef3f9"))
    down = np.linspace(0, 1, 7)
    for ax, ay, az, nx, ny in ((x[:, 0], y[:, 0], z[:, 0], 0, -1), (x[-1], y[-1], z[-1], 1, 0)):
        low = np.minimum(az, ground(ax, ay) - 0.004)
        bulge = np.sin(np.pi * down)[None] * 0.016 * np.clip((az - low) / 0.06, 0, 1)[:, None]
        b.grid(np.stack([ax[:, None] + nx * bulge, ay[:, None] + ny * bulge, az[:, None] * (1 - down) + low[:, None] * down], -1)[None], lin("#e6edf5"))


def thin(amount):
    """Sinks the first and the last snow into the soil, so that its patches grow and shrink instead of popping up."""
    return 0.06 * (1 - float(np.clip(amount / 0.25, 0, 1))) ** 1.5


def snowfall(M, amount, caps, height):
    b = Bag()
    if amount > 0.01:
        x, y = np.meshgrid(np.linspace(-HALF + 0.004, HALF - 0.004, 420), np.linspace(FRONT + 0.004, 0.73, 150), indexing="ij")
        q = np.stack([x * 6, y * 6, 0 * x], -1)
        edge = np.minimum(1, np.minimum(np.minimum(x + HALF, HALF - x), y - FRONT) / 0.05 + 0.35)
        lift = (0.085 * amount * (0.75 + 0.35 * fbm(q, 3, 40)) - 0.045 * (1 - amount) * (0.6 + 0.9 * fbm(q * 0.7, 3, 44)) - thin(amount)) * edge
        snowcap(b, x, y, ground(x, y) + 0.006 + lift)
        P = np.array([[c, 0.835, height + 0.012 * amount - 0.02 * (1 - amount)] for c, _ in caps])
        S = np.array([[w * 1.0, 0.30, 0.075 * amount + 0.002] for _, w in caps])
        blocks(b, P, S, np.tile(lin("#eef3f9"), (len(P), 1)), 0.25, 13, 3)
    put("snow", b, M["snow"])


def backdrop(M):
    a = np.concatenate([np.linspace(-9, 3.2, 10), 3.2 + 3 * np.sin(np.linspace(0.1, np.pi / 2, 12)), [6.2, 6.2]])
    z = np.concatenate([np.zeros(10), 3 - 3 * np.cos(np.linspace(0.1, np.pi / 2, 12)), [6, 12]]) + DEEP - 0.002
    x = np.linspace(-16, 16, 5)
    b = Bag()
    b.grid(np.stack([np.stack([np.full(len(a), q), a, z], -1) for q in x])[None], np.ones(3))
    ob = put("backdrop", b, M["backdrop"])
    return ob


def colours(M, t):
    """Light and air of the month, about 48 degrees north: a low, pale sun in winter, a high, warm one in June."""
    h = float(curve(t, (-0.35, 20), (2.6, 41), (5.65, 63), (8.6, 41), (11.65, 20)))
    def tone(*pts):
        ks = [float(curve(t, *[(m, lin(c)[i]) for m, c in pts])) for i in range(3)]
        return ks
    back = tone((0.5, "#b9c9d6"), (2.2, "#d3dbd0"), (3.8, "#cfe0c4"), (5.6, "#c4dcd6"), (7.2, "#d9dfc0"), (8.6, "#e4dcc0"), (9.8, "#d9cdb6"), (10.9, "#b9b5b2"))
    sun = tone((0.5, "#ffe9d0"), (3.5, "#fff1dd"), (6, "#fff4e2"), (8.8, "#ffe8c6"), (9.8, "#ffdfb8"), (11, "#f3e4d6"))
    sky = tone((0.5, "#cfdcec"), (3.5, "#dfeaf2"), (6, "#e2eef5"), (9.2, "#ece8e0"), (11, "#cdd3da"))
    sc = bpy.context.scene
    bg = sc.world.node_tree.nodes["Background"]
    bg.inputs[0].default_value, bg.inputs[1].default_value = (*sky, 1), float(curve(t, (0.5, 0.85), (5.6, 0.8), (10.9, 0.85)))
    M["backdrop"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*back, 1)
    so = bpy.data.objects["sun"]
    e, a = math.radians(h), math.radians(-128)
    d = Vector((-math.cos(a) * math.cos(e), -math.sin(a) * math.cos(e), -math.sin(e)))
    so.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    so.data.color, so.data.angle = sun, math.radians(2.2)
    so.data.energy = float(curve(t, (0.5, 3.4), (3.5, 4.2), (5.6, 4.3), (8.8, 4.3), (10.9, 2.6)))


def snow_at(t):
    return float(curve(t, (11.25, 0), (11.75, 0.75), (12.3, 1), (12.75, 1), (13.35, 0)))


def materials():
    M = dict(
        leaf=material("leaf", 0.55, 0.32, snow=1.0), bloom=material("bloom", 0.6, 0.38, snow=0.95, sheen=0.15, spec=0.2),
        wood=material("wood", 0.8, 0.0, snow=1.0), soil=material("soil", 0.95, 0, 0.9, 90, snow=1.0, spec=0.15),
        stone=material("stone", 0.9, 0, 0.75, 55, snow=0.8, spec=0.2), snow=material("snow", 0.55, 0, 0.35, 140, snow=0, spec=0.4))
    b = bpy.data.materials.new("backdrop"); b.use_nodes = True
    p = b.node_tree.nodes["Principled BSDF"]; p.inputs["Roughness"].default_value = 1; p.inputs["Specular IOR Level"].default_value = 0
    M["backdrop"] = b
    return M


def draw(M, t, caps, height):
    leaf, bloom, wood = plants.everything(t)
    put("leaf", leaf, M["leaf"]); put("bloom", bloom, M["bloom"]); put("wood", wood, M["wood"])
    s = snow_at(t)
    for node, share in SNOW:
        node.outputs[0].default_value = s * share
    snowfall(M, s, caps, height)
    colours(M, t)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True); a.add_argument("--months"); a.add_argument("--frames"); a.add_argument("--per-month", type=int, default=48)
    a.add_argument("--size", default="1920x1080"); a.add_argument("--samples", type=int, default=128); a.add_argument("--shot"); a.add_argument("--every", type=int, default=1); a.add_argument("--walk")
    a.add_argument("--eye"); a.add_argument("--target"); a.add_argument("--lens", type=float)
    a = a.parse_args(sys.argv[sys.argv.index("--") + 1:])
    os.makedirs(a.out, exist_ok=True)
    sc = setup([int(x) for x in a.size.split("x")], a.samples)
    M = materials()
    cam = dict(CAMERA)
    if a.eye: cam["eye"] = tuple(map(float, a.eye.split(",")))
    if a.target: cam["target"] = tuple(map(float, a.target.split(",")))
    if a.lens: cam["lens"] = a.lens
    if a.shot:
        import films
        prepare, step = films.SHOTS[a.shot]
        ctx = prepare(M, sys.modules[__name__])
        lo, hi = map(int, a.frames.split(":"))
        jobs = [(f"{i:04d}", i) for i in range(lo, hi, a.every)]
        run = lambda i: step(M, ctx, i)
    else:
        caps, height = block(M)
        backdrop(M)
        look(sc.camera, **cam)
        if a.months:
            jobs = [(f"m{float(m):05.2f}", float(m)) for m in a.months.split(",")]
        else:
            lo, hi = map(int, a.frames.split(":"))
            jobs = [(f"{i:04d}", i / a.per_month) for i in range(lo, hi, a.every)]
        run = lambda t: draw(M, t, caps, height)
        if a.walk:  # "from,to": the camera walks along the border while the months pass; --per-month is the length
            m0, m1 = map(float, a.walk.split(","))
            def run(k):
                draw(M, m0 + (m1 - m0) * k, caps, height)
                x, q = -1.75 + 3.5 * k, min(k / 0.38, 1.0)
                tall = 1 - q * q * (3 - 2 * q)  # the blue towers need more room above
                look(sc.camera, (x + 0.22, -2.75 - 0.75 * tall, 0.86 + 0.1 * tall), (x + 0.12 * tall, 0.1, 0.40 + 0.2 * tall), 34)
                sc.camera.data.dof.use_dof = True
                sc.camera.data.dof.focus_distance, sc.camera.data.dof.aperture_fstop = 2.75, 0.9
    for name, x in jobs:
        path = os.path.join(a.out, name + ".png")
        if os.path.exists(path):
            continue
        s = time.time()
        run(x)
        built = time.time() - s
        sc.render.filepath = path + ".part.png"
        bpy.ops.render.render(write_still=True)
        os.replace(path + ".part.png", path)
        print(f"PICTURE {name} built {built:.1f}s total {time.time() - s:.1f}s", flush=True)


main()
