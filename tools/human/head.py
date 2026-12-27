"""Head of an invented man from the MakeHuman base mesh and its shape files (both CC0): writes head.npz and head.jpg.
python3 head.py DATA SKIN.png OUT"""
import gzip, os, sys
import numpy as np
from PIL import Image
D, SKIN, OUT = sys.argv[1:4]
V, T, faces, group = [], [], {}, None
for l in open(D + "/3dobjs/base.obj"):
    p = l.split()
    if not p: continue
    if p[0] == "v": V.append([float(x) for x in p[1:4]])
    elif p[0] == "vt": T.append([float(x) for x in p[1:3]])
    elif p[0] == "g": group = p[1]
    elif p[0] == "f": faces.setdefault(group, []).append([[int(i) - 1 for i in q.split("/")[:2]] for q in p[1:]])
V, T = np.array(V), np.array(T)
def target(path, w):
    f = f"{D}/targets/{path}.target.gz"
    if not os.path.exists(f): sys.exit("no " + f)
    for l in gzip.open(f, "rt"):
        p = l.split()
        if len(p) == 4 and p[0].isdigit(): V[int(p[0])] += w * np.array([float(x) for x in p[1:]])
AGE = 0.62  # 0 is 25 years, 1 is 90
for age, w in (("young", 1 - AGE), ("old", AGE)):
    target(f"macrodetails/caucasian-male-{age}", w)
    target(f"macrodetails/universal-male-{age}-averagemuscle-averageweight", w)
FACE = {"head/head-oval": 0.3, "head/head-fat-incr": 0.18, "nose/nose-scale-vert-incr": 0.15, "nose/nose-hump-incr": 0.35, "nose/nose-width3-decr": 0.2, "chin/chin-width-incr": 0.3, "chin/chin-prominent-incr": 0.2, "chin/chin-jaw-drop-decr": 0.2,
        "mouth/mouth-angles-up": 0.25, "mouth/mouth-scale-horiz-incr": 0.2, "mouth/mouth-upperlip-volume-decr": 0.3}
U = "expression/units/caucasian/"
SMILE = eval(os.environ.get("SMILE", "{}"))
for k, w in FACE.items(): target(k, w)
for k, w in SMILE.items(): target(U + k, w)
centre = lambda g: V[sorted({i for f in faces[g] for i, _ in f})].mean(0)
to = lambda p: np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1) * 0.1  # metres, face towards -y
neck, head = centre("joint-neck"), centre("joint-head")
low = neck[1] - 0.55
keep = [f for f in faces["body"] if np.mean([V[i][1] for i, _ in f]) > low and (np.mean([V[i][1] for i, _ in f]) > neck[1] + 0.05 or np.mean([abs(V[i][0]) for i, _ in f]) < 0.66 and np.mean([V[i][2] for i, _ in f]) > neck[2] - 0.75) and len(f) == 4]
used = sorted({i for f in keep for i, _ in f}); new = {o: n for n, o in enumerate(used)}
F = np.array([[new[i] for i, _ in f] for f in keep]); UV = np.array([[T[t] for _, t in f] for f in keep])
eyes = []
for s in "lr":
    e = to(V[sorted({i for f in faces[f"helper-{s}-eye"] for i, _ in f})])
    eyes.append([*((e.max(0) + e.min(0)) / 2), (e.max(0) - e.min(0)).max() / 2])
lashes = [to(V[[i for i, _ in f]]) for s in "lr" for k in (1, 2) for f in faces[f"helper-{s}-eyelashes-{k}"]]
o = to(head)
u0, v0 = np.floor(UV.reshape(-1, 2).min(0) * 64) / 64; u1, v1 = np.ceil(UV.reshape(-1, 2).max(0) * 64) / 64
im = Image.open(SKIN).convert("RGB"); W, H = im.size
crop = im.crop((round(u0 * W), round((1 - v1) * H), round(u1 * W), round((1 - v0) * H))); crop.save(OUT + "/head.jpg", quality=93)
UV = (UV - [u0, v0]) / [u1 - u0, v1 - v0]
P = to(V[used]) - o
E = np.array(eyes); E[:, :3] -= o
np.savez_compressed(OUT + "/head.npz", v=P.astype("f4"), f=F, uv=UV.astype("f4"), eyes=E, neck=to(neck) - o, lash=np.array([l - o for l in lashes if len(l) == 4], "f4"))
print("points", len(P), "faces", len(F), "box", P.min(0).round(3), P.max(0).round(3), "eyes", E.round(4).tolist(), "neck", (to(neck) - o).round(3), "skin", crop.size, W, H, os.path.getsize(OUT + "/head.jpg"))
