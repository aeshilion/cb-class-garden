"""An invented man: skin, eyes and hair for the head from tools/human/head.py. Place him with MAN.matrix_world."""
import os
import bpy
import numpy as np
from mathutils import Matrix
from mesh import *
from plants import lin

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "human")


def skin_material():
    m = bpy.data.materials.new("man-skin"); m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    p = N["Principled BSDF"]
    t = N.new("ShaderNodeTexImage"); t.image = bpy.data.images.load(os.path.join(HERE, "head.jpg")); t.interpolation = "Cubic"
    warm = N.new("ShaderNodeMix"); warm.data_type, warm.blend_type = "RGBA", "MULTIPLY"
    warm.inputs[0].default_value = 1; warm.inputs[7].default_value = (1.0, 0.83, 0.74, 1)
    # Sun and weather: redder nose, cheeks and ears.
    red = N.new("ShaderNodeAttribute"); red.attribute_name = "Red"
    flush = N.new("ShaderNodeMix"); flush.data_type, flush.blend_type = "RGBA", "MULTIPLY"
    flush.inputs[7].default_value = (1.0, 0.66, 0.60, 1)
    L.new(t.outputs["Color"], warm.inputs[6]); L.new(warm.outputs[2], flush.inputs[6]); L.new(red.outputs["Fac"], flush.inputs[0])
    L.new(flush.outputs[2], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value, p.inputs["Specular IOR Level"].default_value = 0.46, 0.42
    p.inputs["Subsurface Weight"].default_value, p.inputs["Subsurface Scale"].default_value = 0.35, 0.006
    p.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.2)
    co = N.new("ShaderNodeTexCoord")
    pores, folds, add, bn = N.new("ShaderNodeTexVoronoi"), N.new("ShaderNodeTexNoise"), N.new("ShaderNodeMath"), N.new("ShaderNodeBump")
    pores.inputs["Scale"].default_value = 900; folds.inputs["Scale"].default_value, folds.inputs["Detail"].default_value = 260, 5
    add.operation = "MULTIPLY_ADD"; add.inputs[1].default_value = 0.7
    for n in (pores, folds): L.new(co.outputs["Object"], n.inputs["Vector"])
    L.new(pores.outputs["Distance"], add.inputs[0]); L.new(folds.outputs["Fac"], add.inputs[2])
    bn.inputs["Strength"].default_value, bn.inputs["Distance"].default_value = 0.22, 0.0006
    L.new(add.outputs[0], bn.inputs["Height"]); L.new(bn.outputs["Normal"], p.inputs["Normal"])
    return m


def hair_material(name, colour, grey):
    m = bpy.data.materials.new(name); m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    p = N["Principled BSDF"]
    info, ramp_ = N.new("ShaderNodeHairInfo"), N.new("ShaderNodeValToRGB")
    ramp_.color_ramp.elements[0].color, ramp_.color_ramp.elements[1].color = (*lin(colour), 1), (*lin(grey), 1)
    L.new(info.outputs["Random"], ramp_.inputs[0]); L.new(ramp_.outputs[0], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value, p.inputs["Specular IOR Level"].default_value = 0.5, 0.35
    return m


def curves(name, paths, radius, mat, parent):
    """paths: n x k x 3; radius thins out to the tip."""
    n, k = paths.shape[:2]
    c = bpy.data.hair_curves.new(name)
    c.add_curves([k] * n)
    c.attributes["position"].data.foreach_set("vector", paths.astype("f4").ravel())
    r = c.attributes.get("radius") or c.attributes.new("radius", "FLOAT", "POINT")
    r.data.foreach_set("value", (np.broadcast_to(radius, (n,))[:, None] * np.linspace(1, 0.25, k)[None]).astype("f4").ravel())
    c.materials.append(mat)
    ob = bpy.data.objects.new(name, c); bpy.context.scene.collection.objects.link(ob); ob.parent = parent
    return ob


def head(bare=False):
    d = np.load(os.path.join(HERE, "head.npz"))
    me = bpy.data.meshes.new("man")
    me.from_pydata(d["v"].tolist(), [], d["f"].tolist())
    me.uv_layers.new(name="uv").data.foreach_set("uv", d["uv"].ravel())
    me.polygons.foreach_set("use_smooth", np.ones(len(d["f"]), bool))
    v = d["v"]
    blob = lambda c, r: np.exp(-((np.abs(v[:, 0]) - c[0]) ** 2 + (v[:, 1] - c[1]) ** 2 + (v[:, 2] - c[2]) ** 2) / r ** 2)
    tip = v[np.argmin(v[:, 1])]
    red = np.clip(0.75 * blob((0, tip[1], tip[2]), 0.014) + 0.5 * blob((0.043, -0.085, 0.0), 0.022) + 0.6 * blob((0.082, 0.005, 0.02), 0.022), 0, 1)
    me.attributes.new("Red", "FLOAT", "POINT").data.foreach_set("value", red.astype("f4"))
    me.materials.append(skin_material())
    ob = bpy.data.objects.new("man", me); bpy.context.scene.collection.objects.link(ob)
    s = ob.modifiers.new("fine", "SUBSURF"); s.levels = s.render_levels = 2
    # Eyes: white ball, blue-grey iris, wet surface.
    a, b = np.meshgrid(np.linspace(0, np.pi, 90), np.arange(64) / 64 * TAU, indexing="ij")
    ball = np.stack([np.sin(a) * np.cos(b), -np.cos(a), np.sin(a) * np.sin(b)], -1)
    r = np.sin(a)
    front = a < np.pi / 2
    iris, pupil, rim = 0.40, 0.155, 0.385
    streak = 0.75 + 0.25 * np.sin(b * 31) * np.sin(b * 13 + 1) + 0.2 * np.sin(b * 47)
    col = np.ones(a.shape + (3,)) * lin("#e9e2da")
    col = np.where((front & (r < iris))[..., None], lin("#486a80") * streak[..., None] * (1 - 0.45 * ramp(r, 0.30, iris))[..., None], col)
    col = np.where((front & (r < pupil))[..., None], 0.004, col)
    bulge = 1 + 0.035 * np.clip(1 - (r / iris) ** 2, 0, 1) * front
    me = bpy.data.materials.new("man-eye"); me.use_nodes = True
    p = me.node_tree.nodes["Principled BSDF"]; at = me.node_tree.nodes.new("ShaderNodeAttribute"); at.attribute_name = "Col"
    me.node_tree.links.new(at.outputs["Color"], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value, p.inputs["Coat Weight"].default_value, p.inputs["Coat Roughness"].default_value = 0.35, 1.0, 0.02
    for i, (x, y, z, rad) in enumerate(d["eyes"]):
        bag = Bag()
        bag.grid((ball * bulge[..., None] * rad)[None], np.clip(col, 0, 1)[None], close=True)
        e = PUT(f"man-eye-{i}", bag, me); e.parent = ob; e.location = (x, y, z)
    return ob, d


PUT, MAN, REST = None, None, None


def stand(put, R, O, B, base):
    """Head at O with axes R; the neck twists from there down into the body (axes B, joint at base). Builds him the first time."""
    global PUT, MAN, REST
    if MAN is None or MAN.name not in bpy.data.objects:
        PUT = put
        MAN, d = head(); hair(MAN, d)
        REST = d["v"].astype(float), d["neck"].astype(float)
    v, joint = REST
    w = np.clip((-0.050 - v[:, 2]) / 0.065, 0, 1)[:, None]; w = w * w * (3 - 2 * w)
    world = (v @ R.T + O) * (1 - w) + ((v - joint) @ B.T + base) * w
    MAN.data.vertices.foreach_set("co", ((world - O) @ R).astype("f4").ravel()); MAN.data.update()
    m = Matrix(np.asarray(R).tolist()).to_4x4(); m.translation = np.asarray(O).tolist()
    MAN.matrix_world = m


def surface(ob):
    """Triangles of the finished skin: corners, normals, areas."""
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    me = ob.evaluated_get(dg).to_mesh(); me.calc_loop_triangles()
    v = np.empty(len(me.vertices) * 3, "f4"); me.vertices.foreach_get("co", v); v = v.reshape(-1, 3)
    n = np.empty(len(me.vertices) * 3, "f4"); me.vertices.foreach_get("normal", n); n = n.reshape(-1, 3)
    t = np.empty(len(me.loop_triangles) * 3, "i4"); me.loop_triangles.foreach_get("vertices", t); t = t.reshape(-1, 3)
    a = np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)
    return v, n, t, a


def grow(rng, sf, weight, count, length, way, stand, curl=0.25, k=5, wild=0.25):
    """Hairs on the skin: weight(p) 0..1 says where, way the direction they lie in, stand how far they lift off."""
    v, n, t, a = sf
    w = a * weight(v[t].mean(1), n[t].mean(1))
    i = rng.choice(len(t), count, p=w / w.sum())
    b = rng.dirichlet((1, 1, 1), count)
    p, q = (v[t[i]] * b[..., None]).sum(1), unit((n[t[i]] * b[..., None]).sum(1))
    d = way(p) + rng.normal(0, wild, (count, 3))
    d = unit(d - (d * q).sum(-1, keepdims=True) * q)
    ln = (length(p) if callable(length) else np.full(count, length)) * rng.uniform(0.65, 1.15, count)
    s = np.linspace(0, 1, k)[None, :, None]
    side = np.cross(q, d) * rng.normal(0, curl, (count, 1))
    return p[:, None] - q[:, None] * 0.0004 + ln[:, None, None] * (d[:, None] * s + q[:, None] * stand * s * (1.3 - s) + side[:, None] * s ** 2)


def hair(ob, d):
    rng = np.random.default_rng(12)
    sf = surface(ob)
    soft = lambda x, w: np.clip(x / w + 0.5, 0, 1)
    wool = lambda p: 0.004 * fbm(p * 60, 2, 5)

    def beard(p, n):
        x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2] + wool(p)
        top = np.where(y > -0.034, 0.05, -0.022 + (y + 0.092) * 0.55)
        cheek = soft(top - z, 0.010) * soft(-0.008 - y, 0.006)
        tash = (x < 0.034) & (y < -0.078) & (z < -0.0125)
        line = -0.034 + 0.008 * (x / 0.029) ** 2
        lips = (x < 0.0315) & (np.abs(z - line + 0.0005) < 0.0066 * np.sqrt(np.clip(1 - (x / 0.0325) ** 2, 0, 1)) + 0.001)
        low = soft(-0.004 + (z + 0.01) * 0.52 - y, 0.012)
        return np.maximum(cheek, tash) * low * ~lips

    def scalp(p, n):
        x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2] + wool(p)
        ear = (x > 0.073) & (y > -0.024) & (y < 0.026) & (z > -0.03) & (z < 0.05)
        return np.maximum(soft(z - 0.026, 0.01) * soft(y + 0.040, 0.012), soft(y - 0.022, 0.012) * soft(z + 0.050, 0.014)) * (z < 0.105) * ~ear

    def brow(p, n):
        x, z = np.abs(p[:, 0]), p[:, 2]
        mid = 0.0545 + 0.006 * np.sin(np.clip((x - 0.010) / 0.040, 0, 1) * np.pi * 0.72)
        half = 0.0048 * np.clip((0.054 - x) / 0.030, 0, 1) ** 0.6
        return (np.abs(z - mid) < half) * (x > 0.009) * (p[:, 1] < -0.03)

    sg = lambda p: np.sign(p[:, :1])
    one = lambda x, y, z: np.array([x, y, z], float)
    dark = hair_material("man-hair", "#6b5444", "#cfc6bd")
    light = hair_material("man-beard", "#8a6a50", "#e6ddd4")
    chin = lambda p: 0.0080 + 0.010 * np.exp(-((p[:, 1] + 0.10) ** 2 + (p[:, 2] + 0.075) ** 2) / 0.030 ** 2)
    curves("man-beard", grow(rng, sf, beard, 26000, chin, lambda p: one(0, -0.15, -1) + sg(p) * one(0.25, 0, 0) * (p[:, 2:] > -0.03) * (np.abs(p[:, :1]) < 0.04), 0.55, 0.35), 0.000045, light, ob)
    curves("man-scalp", grow(rng, sf, scalp, 24000, 0.017, lambda p: one(0, 0.75, -0.75), 0.42, 0.2), 0.00004, dark, ob)
    curves("man-brow", grow(rng, sf, brow, 1100, 0.0085, lambda p: sg(p) * one(1, 0, 0) + one(0, 0, 0.25) * (0.032 - np.abs(p[:, :1])) / 0.02, 0.35, 0.15, wild=0.16), 0.00005, dark, ob)
    strand = []
    for q in d["lash"]:
        eye = d["eyes"][0 if q[:, 0].mean() > 0 else 1][:3]
        away = np.linalg.norm(q - eye, axis=1)
        a, b, c, g = max([(0, 1, 3, 2), (1, 2, 0, 3)], key=lambda e: abs(away[e[0]] + away[e[1]] - away[e[2]] - away[e[3]]))
        if away[a] + away[b] > away[c] + away[g]: a, b, c, g = c, g, a, b
        u = rng.random((7, 1)); r, t = q[a] * (1 - u) + q[b] * u, q[c] * (1 - u) + q[g] * u
        s = np.linspace(0, 1, 5)[None, :, None] * rng.uniform(0.5, 0.95, (7, 1, 1))
        up = np.sign(q[:, 2].mean() - eye[2]) * 0.0016
        strand.append(r[:, None] + (t - r)[:, None] * s + np.array([0, 0, up]) * s ** 2)
    curves("man-lash", np.concatenate(strand), 0.00005, hair_material("man-lash", "#2c221b", "#3a2f27"), ob)
