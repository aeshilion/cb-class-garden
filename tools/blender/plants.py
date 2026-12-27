"""The plants of the border as functions of the month: 0 is the first of January, 6.5 the middle of July.
Months follow data/plants.json (sources there). x runs from west (left) to east, y from the front edge to the wall."""
import numpy as np
from mesh import *

FRONT, BACK, HALF = -0.75, 0.72, 2.4
STRAW, BROWN, YELLOW, BLACK = lin("#b79b62"), lin("#6f5436"), lin("#c9b04a"), lin("#2b241c")


def ground(x, y):
    p = np.stack([np.asarray(x, float) * 3.1, np.asarray(y, float) * 3.1, np.zeros_like(np.asarray(x, float) + np.asarray(y, float))], -1)
    return 0.022 * fbm(p, 3, 5) + 0.05 * (np.asarray(y) - FRONT) / 1.5


def at(x, y, dz=-0.01):
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    return np.stack([x, y, ground(x, y) + dz], -1)


def spread(rng, n, x0, x1, y0, y1, gap):
    """Scattered places that keep their distance."""
    out = []
    for _ in range(n * 60):
        q = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
        if all(np.hypot(*(q - o)) > gap for o in out):
            out.append(q)
            if len(out) == n:
                break
    return np.array(out)


def sph(az, el):
    return np.stack([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)], -1)


# ---------------------------------------------------------------- bulbs, seen in the cut
SNOWBULBS = np.array([-2.08, -1.62, -0.98, -0.2, 0.42, 1.12, 1.86])
TULIPBULBS = np.array([-1.35, -0.72, -0.46, 0.12, 0.66, 0.9, 1.42, 1.62, 2.14])


def bulbs(leaf, wood, t):
    """Bulbs behind the cut face. The shoot climbs through the soil while the bed looks empty."""
    rng = np.random.default_rng(3)
    for xs, size, depth, first, up, tall in ((SNOWBULBS, 0.026, 0.10, 0.0, 1.0, 0.0), (TULIPBULBS, 0.043, 0.21, 0.0, 2.1, 0.0)):
        n = len(xs)
        g = ground(xs, np.full(n, FRONT))
        p = np.stack([xs, np.full(n, FRONT - 0.004), g - depth], -1)
        balls(wood, p, np.stack([np.full(n, size), np.full(n, size * 0.8), np.full(n, size * 1.25)], -1), lin("#8a4f27"), lin("#d39a5c"), a=9, b=14,
              shape=lambda h: np.where(h > 0.55, 1 - 0.86 * (np.clip(h - 0.55, 0, 1) / 0.45) ** 1.2, 1.0) * (0.86 + 0.14 * np.clip(h * 4, 0, 1)))
        r = float(curve(t, (0, 1), (4.5, 1), (6.2, 0.12), (8.3, 0.12), (9.6, 0.7), (11, 1)))
        k = 11
        q = np.repeat(p, k, 0) - [0, 0, size * 1.05]
        az = rng.uniform(0, TAU, n * k)
        path = stalk(q, np.where(np.sin(az) > 0, -az, az), -1.1 + rng.normal(0, 0.25, n * k), r * rng.uniform(0.6, 1.2, n * k) * size * 3.0, rng.normal(0, 0.8, n * k), 7, 0.012)
        path[..., 1] = np.minimum(path[..., 1], FRONT - 0.006)
        tubes(wood, path, 0.0021, 0.0008, lin("#e9dcc0"), lin("#cdb893"), 4)
        s = float(curve(t, (0, 0.35 if up < 1.5 else 0.12), (up, 1), (5.0, 1), (5.7, 0), (10.2, 0), (11.99, 0.33 if up < 1.5 else 0.11)))
        if s > 0.01:
            path = stalk(p + [0, 0, size * 1.1], 0, np.pi / 2, s * (depth - size * 0.9), 0, 4)
            tubes(leaf, path, size * 0.22, size * 0.13, lin("#f2eed2"), lin("#a9c46a"), 8)


# ---------------------------------------------------------------- spring
def snowdrop(leaf, bloom, t):
    rng = np.random.default_rng(11)
    c = np.concatenate([spread(rng, 11, -1.05, 1.55, -0.70, -0.42, 0.2), np.stack([SNOWBULBS, np.full(7, FRONT + 0.03)], -1)])
    k = 13
    n = len(c) * k
    p = np.repeat(c, k, 0) + rng.normal(0, 0.034, (n, 2))
    p[:, 1] = np.maximum(p[:, 1], FRONT + 0.012)
    late = rng.uniform(-0.18, 0.25, n)
    up = curve(t - late, (0.35, 0), (1.5, 1), (3.8, 1), (4.8, 0.8), (5.3, 0), (12.3, 0))
    fade = ramp(t, 3.9, 5.0) if t < 6 else 0
    on = up > 0.02
    az, ln, wd, be = rng.uniform(0, TAU, (n, 2)), rng.uniform(0.07, 0.12, (n, 2)), rng.uniform(0.007, 0.010, (n, 2)), rng.uniform(0.3, 1.1, (n, 2))
    for j in range(2):
        blades(leaf, at(*p[on].T), az[on, j], 1.42, ln[on, j] * up[on], wd[on, j], be[on, j] + 1.2 * fade, prof=strap, c0=mix(lin("#7f9a5b"), YELLOW, fade), c1=mix(lin("#5d8465"), STRAW, fade), nu=5, fold=0.3)
    h = curve(t - late, (0.55, 0), (1.6, 1), (2.7, 1), (3.3, 0.0), (12.5, 0))
    on = h > 0.05
    if on.any():
        a0, tall = rng.uniform(0, TAU, n), rng.uniform(0.14, 0.19, n)
        a0, tall = a0[on], tall[on] * h[on]
        path = stalk(at(*p[on].T), a0, 1.5, tall, 0.25, 6)
        neck = stalk(path[:, -1], a0, 1.1, 0.026, 2.5, 5)
        tubes(leaf, path, 0.0022, 0.0018, lin("#7da05a"), m=5)
        tubes(leaf, neck, 0.0012, 0.0010, lin("#7da05a"), m=4)
        end = neck[:, -1]
        d = unit(np.array([0, 0, -1.0]) + 0.22 * sph(a0, 0 * a0))
        balls(leaf, end + d * 0.003, np.full(len(end), 0.0052), lin("#6f9a45"), a=5, b=8)
        op = curve(t - late[on], (0.9, 0.0), (1.7, 1), (2.8, 1), (3.3, 0.6), (12.5, 0))
        flower(bloom, end + d * 0.006, d, 0.035, 3, 1.42 - 0.62 * op, lin("#fbfbf6"), width=0.52, bend=-0.25, cup=0.5, prof=spoon, nu=5)
        flower(bloom, end + d * 0.006, d, 0.015, 3, 1.45, lin("#f4f8ea"), lin("#8fbf5a"), width=0.6, bend=0, cup=0.5, turn=1.0, nu=3)


def tulip(leaf, bloom, t, only=None):
    rng = np.random.default_rng(23)
    drift = []
    for x0, x1, y0, y1, n in ((-1.75, -0.45, -0.62, -0.3, 20), (-0.75, 0.75, -0.66, -0.3, 32), (0.4, 1.95, -0.62, -0.22, 28), (-0.35, 0.45, -0.15, 0.32, 14), (1.2, 1.6, 0.0, 0.4, 8), (-1.0, -0.72, 0.0, 0.4, 5)):
        drift.append(spread(rng, n, x0, x1, y0, y1, 0.115))
    p = np.concatenate(drift + [np.stack([TULIPBULBS, np.full(len(TULIPBULBS), FRONT + 0.035)], -1)]) if only is None else np.stack([only, np.full(len(only), FRONT + 0.035)], -1)
    n = len(p)
    late = rng.uniform(-0.16, 0.2, n) + 0.05 * p[:, 0]
    # The same walk as in summer: pale in the west, hot in the middle, mauve in the east.
    x = p[:, 0] + rng.normal(0, 0.22, n)
    pale, hot, mauve = vary(rng, lin("#f6ecc0"), n, 0.03, 0.05), vary(rng, lin("#e2491f"), n, 0.05, 0.08), vary(rng, lin("#8d4f93"), n, 0.04, 0.08)
    mid = vary(rng, lin("#f2b53a"), n, 0.04, 0.06)
    col = np.where((x < -0.72)[:, None], pale, np.where((x < -0.2)[:, None], mid, np.where((x < 0.75)[:, None], hot, np.where((x < 1.12)[:, None], mid, mauve))))
    up = curve(t - late, (1.95, 0), (3.6, 1), (4.8, 1), (5.3, 0.62), (5.75, 0), (13.9, 0))
    fade = ramp(t - late, 4.75, 5.4) * (t < 7)
    on = up > 0.02
    base = at(*p[on].T)
    az, ln, wd, be = rng.uniform(0, TAU, n), rng.uniform(0.2, 0.28, (n, 3)), rng.uniform(0.045, 0.065, (n, 3)), rng.uniform(0.35, 1.0, (n, 3))
    for j in range(3):
        blades(leaf, base, az[on] + j * 2.2, 1.45 - 0.12 * j, ln[on, j] * up[on] * (1 - 0.16 * j), wd[on, j] * (0.4 + 0.6 * up[on]) * (1 - 0.45 * fade[on]), be[on, j] + 1.6 * fade[on],
               prof=lance, fold=0.42, wave=0.1, c0=mix(lin("#6f8f5c"), YELLOW, fade[on]), c1=mix(lin("#5f8a6a"), STRAW, fade[on]), nu=8, rib=1.12)
    tall = rng.uniform(0.36, 0.46, n) * curve(t - late, (2.7, 0), (3.95, 1), (4.9, 1), (5.5, 0), (14.7, 0))
    on = tall > 0.02
    if not on.any():
        return
    lean, tilt = rng.uniform(0, TAU, n), rng.uniform(0.02, 0.22, n)
    path = stalk(at(*p[on].T), lean[on], 1.5, tall[on], tilt[on] + 0.7 * fade[on], 8)
    tubes(leaf, path, 0.0052, 0.0044, mix(lin("#7d9c55"), STRAW, fade[on]), mix(lin("#8fae63"), STRAW, fade[on]), 7)
    end, d = path[:, -1], unit(path[:, -1] - path[:, -2])
    s = curve(t - late[on], (2.9, 0.25), (3.6, 1), (4.75, 1), (5.0, 1), (14.9, 0.25))
    op = curve(t - late[on], (3.35, 0), (3.9, 0.55), (4.6, 1), (5, 1.3), (15.3, 0))
    drop = ramp(t - late[on], 4.68, 4.95)
    green = 1 - ramp(t - late[on], 3.2, 3.6)
    keep = drop < 0.98
    c = mix(col[on], lin("#8aa85a"), green)
    if keep.any():
        size = 0.094 * s[keep] * (1 - 0.8 * drop[keep])
        for w, turn in ((0.80, 0.0), (0.74, np.pi / 3)):
            flower(bloom, end[keep], d[keep], size, 3, 1.02 - 0.18 * op[keep] - (0.05 if turn else 0), c[keep] * 0.72, np.clip(c[keep] * 1.08, 0, 1), width=w, bend=-1.05 + 0.75 * op[keep], cup=0.62, turn=turn, rng=rng, jitter=0.05, nu=7, nv=4)
    bare = ~keep
    if bare.any():  # the seed pod
        balls(leaf, end[bare] + d[bare] * 0.012, np.tile([0.006, 0.006, 0.016], (bare.sum(), 1)), mix(lin("#8aa85a"), STRAW, fade[on][bare]), a=5, b=6)


# ---------------------------------------------------------------- relay one: poppy, gypsophila, nasturtium
DOME = np.array([0.05, 0.16])
DOME_R, DOME_H = 0.74, 0.78


def poppy(leaf, bloom, t):
    rng = np.random.default_rng(31)
    c = np.array([[-0.66, 0.0], [-0.5, 0.36], [0.72, 0.0], [0.62, 0.4], [-0.84, -0.26], [0.92, -0.26], [-0.42, -0.28], [0.5, -0.3]])
    size = curve(t, (0, 0.33), (2.2, 0.38), (4.4, 1), (5.7, 1), (6.5, 0.7), (6.9, 0), (8.6, 0), (10, 0.33))
    fade = ramp(t, 5.7, 6.5) * (t < 7.5)
    k = 26
    if size > 0.02:
        n = len(c) * k
        p = np.repeat(c, k, 0) + rng.normal(0, 0.025, (n, 2))
        az = np.tile(np.arange(k) * 2.4, len(c)) + rng.normal(0, 0.2, n)
        el = np.tile(np.linspace(1.35, 0.45, k), len(c)) + rng.normal(0, 0.08, n)
        el = el * (0.55 + 0.45 * min(1, size * 1.2))
        ln = rng.uniform(0.26, 0.36, n) * size
        col = vary(rng, lin("#58773f"), n, 0.04, 0.1)
        f = np.clip(fade * 1.4 - rng.uniform(0, 0.4, n), 0, 1)
        blades(leaf, at(*p.T), az, el, ln, ln * 0.34, 0.9 + 1.0 * f, fold=0.25, prof=lobed(7), nu=28, wave=0.25, c0=mix(col, YELLOW, f), c1=mix(col * 1.15, BROWN, f), rib=1.35)
    m = 9
    n = len(c) * m
    p = np.repeat(c, m, 0) + rng.normal(0, 0.05, (n, 2))
    late = rng.uniform(-0.25, 0.3, n)
    tall = rng.uniform(0.56, 0.74, n) * curve(t - 0.3 * late, (3.7, 0), (4.8, 1), (6.3, 1), (6.8, 0), (15.6, 0))
    on = tall > 0.03
    az, el, bend = rng.uniform(0, TAU, n), rng.uniform(1.2, 1.5, n), rng.uniform(-0.15, 0.2, n)
    red = vary(rng, lin("#e8380f"), n, 0.05, 0.06)
    if not on.any():
        return
    nod = curve(t - late, (4.5, 1), (4.95, 0), (6, 0), (16.4, 1))[on]
    path = stalk(at(*p[on].T), az[on], el[on], tall[on], bend[on] + 1.3 * fade, 9)
    tubes(leaf, path, 0.0052, 0.0036, mix(lin("#6f8a4c"), STRAW, fade), m=6)
    neck = stalk(path[:, -1], az[on], 1.2, 0.05, 2.9 * nod, 5)
    tubes(leaf, neck, 0.0036, 0.0034, mix(lin("#6f8a4c"), STRAW, fade), m=6)
    end, d = neck[:, -1], unit(neck[:, -1] - neck[:, -2] + [0, -0.35, 0] * (1 - nod)[:, None])
    op = curve(t - late[on], (4.72, 0), (5.02, 0.8), (5.5, 1), (5.75, 1.25), (16.5, 0))
    drop = ramp(t - late[on], 5.62, 5.85)
    bud = op < 0.03
    if bud.any():
        balls(leaf, end[bud] + d[bud] * 0.018, np.tile([0.016, 0.016, 0.025], (bud.sum(), 1)), lin("#71883f"), lin("#8da058"), rot=frame(d[bud]), a=7, b=9, rough=0.12)
    show = (~bud) & (drop < 0.97)
    if show.any():
        s = 0.088 * (0.55 + 0.45 * np.minimum(1, op[show])) * (1 - 0.7 * drop[show])
        c = red[on][show]
        for turn, w, e in ((0, 1.15, 0.72), (0.8, 1.1, 0.98)):
            flower(bloom, end[show], d[show], s, 4, e - 0.42 * op[show] + 0.35, c * 0.55, c, width=w, bend=-0.35 + 0.35 * op[show], cup=0.35, prof=fan, turn=turn, rng=rng, nu=7, nv=6, wave=0.09, jitter=0.08, tip=0.4)
        flower(bloom, end[show] + d[show] * 0.002, d[show], s * 0.30, 6, 0.9 - 0.3 * op[show], lin("#150a10"), lin("#22101a"), width=0.7, bend=0, turn=0.4, nu=3)
        flower(bloom, end[show] + d[show] * 0.003, d[show], s * 0.25, 40, 0.95, lin("#1b1020"), lin("#2d1c38"), width=0.08, bend=0.4, rng=rng, jitter=0.25, nu=2, nv=1)
    pod = op > 0.3
    if pod.any():
        dry = mix(lin("#8fa06a"), STRAW, fade)
        balls(leaf, end[pod] + d[pod] * 0.012, np.tile([0.0125, 0.0125, 0.014], (pod.sum(), 1)), dry, lin("#4a3340"), rot=frame(d[pod]), a=6, b=10)


def _dome(rng, n, r0=0.62, r1=1.0):
    az, el = rng.uniform(0, TAU, n), np.arcsin(rng.uniform(0.02, 1.0, n))
    r = rng.uniform(r0 ** 3, r1 ** 3, n) ** (1 / 3)
    lump = 1 + 0.13 * noise(np.stack([np.cos(az) * 2.3, np.sin(az) * 2.3, el * 2.2], -1), 4)
    return sph(az, el) * (r * lump)[:, None] * [DOME_R, DOME_R * 0.82, DOME_H]


def gypsophila(leaf, bloom, t):
    rng = np.random.default_rng(41)
    g = float(curve(t, (3.1, 0), (4.6, 0.34), (5.6, 0.62), (6.5, 1), (10.2, 1), (10.45, 0.0), (14.9, 0)))
    if g < 0.02:
        return
    brown = float(curve(t, (7.6, 0), (8.7, 1), (11, 1), (15, 0)))
    base = at(*DOME)
    green = mix(lin("#6d8f6a"), lin("#a58a5c"), brown)
    n = 1900
    tips = _dome(rng, n, 0.45, 0.95) * g
    j = rng.uniform(0.35, 0.6, n)[:, None]
    knots = tips * j * [0.75, 0.75, 1.1]
    main = 60
    path = np.stack([np.zeros((main, 3)), knots[:main] * 0.55, knots[:main]], 1) + base
    tubes(leaf, path, 0.0045 * g, 0.0022, green * 0.9, green, 5)
    own = np.arange(n) % main
    u = np.linspace(0, 1, 5)[None, :, None]
    a, b = knots[own][:, None], tips[:, None]
    path = a * (1 - u) + b * u + np.array([0, 0, 0.05 * g]) * np.sin(np.pi * u)
    tubes(leaf, path + base, 0.0016, 0.0007, green, green * 1.15, 3)
    m = 620
    lp = _dome(rng, m, 0.2, 0.75) * g
    la, ll, lc = rng.uniform(0, TAU, m), rng.uniform(0.04, 0.075, m), vary(rng, lin("#7fa07c"), m, 0.04, 0.1)
    blades(leaf, lp + base, la, 0.7, ll, 0.007, 0.8, c0=mix(lc, STRAW * 0.8, brown), nu=3, nv=1)
    q = 11500
    fp = _dome(rng, q, 0.66, 1.03) * g
    when = rng.uniform(-0.35, 0.35, q)
    s = curve(t - when, (5.9, 0), (6.7, 1), (7.7, 1), (8.3, 0.62), (11, 0.62), (17, 0))
    fd = unit(unit(fp) + rng.normal(0, 0.45, (q, 3)))
    size = rng.uniform(0.0062, 0.0096, q)
    ok = s > 0.05
    white = mix(vary(rng, lin("#fbf9f4"), q, 0.015, 0.03), vary(rng, lin("#a88a60"), q, 0.05, 0.12), np.clip(brown * 1.25 - rng.uniform(0, 0.25, q), 0, 1))
    if ok.any():
        flower(bloom, fp[ok] + base, fd[ok], size[ok] * s[ok], 5, 0.5, white[ok] * 0.93, white[ok], width=0.8, bend=0.1, nu=2, nv=1)


def _over(x, y, share):
    """Height of what the nasturtium climbs over: the ground, then the tired gypsophila."""
    k = 1 - ((x - DOME[0]) / (DOME_R * 0.95)) ** 2 - ((y - DOME[1]) / (DOME_R * 0.78)) ** 2
    return ground(x, y) + DOME_H * 0.97 * np.sqrt(np.clip(k, 0, 1)) * share


def nasturtium(leaf, bloom, t):
    rng = np.random.default_rng(53)
    g = float(curve(t, (4.7, 0), (5.6, 0.12), (6.6, 0.42), (7.6, 0.72), (8.8, 1), (10.3, 1), (10.5, 0), (16.6, 0)))
    if g < 0.01:
        return
    frost = float(ramp(t, 9.95, 10.12) * (t < 10.6))
    n = 36
    root = np.stack([rng.uniform(-0.55, 0.95, n), rng.uniform(-0.55, -0.4, n)], -1)
    climb = np.arange(n) % 9 < 5
    goal = np.where(climb[:, None], np.stack([DOME[0] + rng.uniform(-0.56, 0.56, n), rng.uniform(-0.05, 0.36, n)], -1), np.stack([root[:, 0] * 1.25 + rng.uniform(-0.45, 0.5, n), rng.uniform(-1.18, -0.78, n)], -1))
    k = 40
    s = np.linspace(0, 1, k)[None]
    reach = s * g
    row = np.arange(n)[:, None] + 0 * s
    wig = noise(np.stack([row * 3.1, reach * 5 + 0 * row, 0 * row], -1), 7) * 0.10 * np.minimum(1, reach * 4)
    x = root[:, :1] + (goal[:, :1] - root[:, :1]) * reach + wig
    y = root[:, 1:] + (goal[:, 1:] - root[:, 1:]) * reach
    share = float(curve(t, (3, 0), (5.6, 0.62), (6.5, 1), (10.2, 1), (10.45, 0)))  # it comes down with the gypsophila
    z = _over(x, np.maximum(y, FRONT), share) + 0.018
    past = np.clip(FRONT + 0.02 - y, 0, None)  # over the front edge it hangs down
    z = z - past * 1.0
    y = np.where(past > 0, FRONT - 0.022 - 0.03 * np.sin(np.minimum(past * 6, np.pi)), y)
    path = np.stack([x, y, z], -1)
    dead = lin("#4b4a2c")
    tubes(leaf, path, 0.0036, 0.0018, mix(lin("#8fa653"), dead, frost), m=5)
    m = 30
    where = (np.arange(m) + 0.5)[None] / m + rng.uniform(-0.012, 0.012, (n, m))
    young = np.clip((g - where * 1.0) * 5 + 0.35, 0, 1) * (where < g)
    q, d = along(path, np.clip(where / max(g, 1e-3), 0, 1))
    q, young = q.reshape(-1, 3), young.reshape(-1)
    size = rng.uniform(0.026, 0.045, n * m) * young
    az, pl = rng.uniform(0, TAU, n * m), rng.uniform(0.03, 0.10, n * m) * young
    face = unit(sph(az, np.full(n * m, 0.9)) * [0.6, 0.6, 1] + np.array([0, -0.75, 0.3]))
    top = q + unit(face + [0, -0.2, 0.25]) * pl[:, None]
    lc = vary(rng, lin("#62903a"), n * m, 0.05, 0.12)
    gone = np.clip(frost * 1.3 - rng.uniform(0, 0.3, n * m), 0, 1)
    ok = size > 0.004
    u = np.linspace(0, 1, 4)[None, :, None]
    tubes(leaf, q[ok][:, None] * (1 - u) + top[ok][:, None] * u, 0.0015, 0.0012, mix(lin("#a5b866"), dead, frost), m=4)
    face = unit(face * (1 - gone[:, None]) + gone[:, None] * [0, -0.6, -0.5])
    discs(leaf, top[ok] - [0, 0, 0.03] * gone[ok][:, None], face[ok], size[ok] * (1 - 0.4 * gone[ok]), mix(lc[ok] * 1.45, dead, gone[ok]), mix(lc[ok], dead * 0.8, gone[ok]), cup=0.1 - 0.9 * frost)
    f = 9
    where = rng.uniform(0.05, 0.97, (n, f))
    q, d = along(path, np.clip(where / max(g, 1e-3), 0, 1))
    q, where = q.reshape(-1, 3), where.reshape(-1)
    first = rng.uniform(6.3, 8.7, n * f)
    s = np.where(where < g - 0.03, ramp(t, first, first + 0.3), 0) * (1 - frost)
    az = rng.uniform(0, TAU, n * f)
    face = unit(sph(az, np.full(n * f, 0.4)) * 0.45 + np.array([0, -0.9, 0.45]))
    top = q + unit(face + [0, 0, 0.3]) * rng.uniform(0.07, 0.13, n * f)[:, None]
    pick = rng.integers(0, 4, n * f)
    col = np.array([lin("#f07b12"), lin("#f6a51c"), lin("#d93a14"), lin("#f3c334")])[pick] * (1 + rng.normal(0, 0.05, (n * f, 1)))
    ok = s > 0.05
    if ok.any():
        flower(bloom, top[ok], face[ok], 0.040 * s[ok], 5, 0.62, np.clip(col[ok] * 0.8, 0, 1), np.clip(col[ok], 0, 1), width=0.95, bend=0.45, cup=0.22, prof=fan, rng=rng, nu=5, nv=4, wave=0.05)
        flower(bloom, top[ok] + face[ok] * 0.002, face[ok], 0.017 * s[ok], 5, 0.75, lin("#7c1a0c"), width=0.4, bend=0.2, nu=2, nv=1)


# ---------------------------------------------------------------- relay two: delphinium, white pea, clematis
DELPH = np.array([[-1.74, 0.16], [-1.44, 0.34], [-1.12, 0.16], [-1.94, 0.44], [-0.96, 0.44], [-1.42, 0.02], [-2.06, 0.12]])


def delphinium(leaf, bloom, t):
    rng = np.random.default_rng(61)
    up = float(curve(t, (2.4, 0), (3.6, 0.22), (5.2, 0.92), (6.0, 1), (10.3, 1), (10.5, 0), (14.3, 0)))
    if up < 0.01:
        return
    fade = float(curve(t, (6.55, 0), (7.5, 1), (11, 1), (14.4, 0)))
    c = DELPH
    k = 24
    n = len(c) * k
    p = np.repeat(c, k, 0) + rng.normal(0, 0.05, (n, 2))
    az, h = rng.uniform(0, TAU, n), np.tile(np.linspace(0.05, 0.62, k), len(c)) * min(1, up * 1.15)
    ln = rng.uniform(0.12, 0.2, n) * min(1, 0.25 + up)
    stem = stalk(at(*p.T) + np.stack([0 * h, 0 * h, h], -1), az, 0.75, ln, 0.5, 4)
    col = vary(rng, lin("#55803f"), n, 0.05, 0.1)
    f = np.clip(fade * 1.7 - 0.5 * np.tile(np.linspace(0, 1, k), len(c)) - rng.uniform(0, 0.15, n), 0, 1)
    keep = f < 0.97
    tubes(leaf, stem[keep], 0.003, 0.002, mix(col, YELLOW, f)[keep], m=4)
    end = stem[:, -1]
    for j in range(7):
        a = (j - 3) * 0.55
        blades(leaf, end[keep], (az + a)[keep], 0.25 - 0.1 * abs(j - 3), (ln * (0.85 - 0.09 * abs(j - 3)))[keep], (ln * 0.27)[keep], 0.6 + 1.2 * f[keep], prof=lobed(2.5), c0=mix(col, YELLOW, f)[keep], c1=mix(col * 1.1, STRAW, f)[keep], nu=9, fold=0.15)
    s = 4
    n = len(c) * s
    p = np.repeat(c, s, 0) + rng.normal(0, 0.06, (n, 2))
    full = rng.uniform(1.3, 1.68, n) + 0.1 * (p[:, 1] - 0.3)
    cut = float(ramp(t, 6.95, 7.05)) if t > 5 else 0.0
    tall = full * up * (1 - cut) + np.minimum(full * up, 0.85) * cut
    path = stalk(at(*p.T), rng.uniform(0, TAU, n), 1.52, tall, rng.normal(0, 0.06, n), 14, 0.02)
    tubes(leaf, path, 0.0085, 0.0035 + 0.003 * cut, mix(lin("#6b9150"), STRAW, fade), m=7)
    if cut > 0.5 or up < 0.5:
        return
    m = 74
    row = np.linspace(0, 1, m)[None] * np.ones((n, 1))
    share = 0.50 + 0.49 * row
    q, d = along(path, share)
    late = rng.uniform(-0.14, 0.14, n)[:, None]
    when = 5.25 + 0.85 * row + late
    op = ramp(t, when, when + 0.35)
    gone = ramp(t, when + 0.95, when + 1.15)
    a = np.arange(m)[None] * 2.4 + np.arange(n)[:, None]
    taper = np.clip(1.12 - 0.75 * row ** 2.2, 0, 1)
    size = (0.0265 * taper * (0.32 + 0.68 * op) * (1 - gone)) * min(1, (up - 0.5) * 2.2)
    out = sph(a, np.full_like(a, 0.12))
    pos = q + out * (0.026 * taper)[..., None] * min(1, up)
    blue = np.array([lin("#2f4fc4"), lin("#5a83dc"), lin("#3a3fae"), lin("#7fa6e8")])[np.arange(n) % 4]
    col = np.repeat(blue, m, 0) * (1 + rng.normal(0, 0.07, (n * m, 1)))
    col = mix(lin("#7f9f78"), np.clip(col, 0, 1), np.clip(op.reshape(-1) * 1.4, 0, 1))
    pos, out, size, op = pos.reshape(-1, 3), out.reshape(-1, 3), size.reshape(-1), op.reshape(-1)
    ok = size > 0.003
    face = unit(out + [0, -0.1, 0.05])
    flower(bloom, pos[ok], face[ok], size[ok], 5, 1.3 - 1.0 * op[ok], col[ok] * 0.85, col[ok], width=0.86, bend=0.1, cup=0.4, nu=3, nv=2, rng=rng)
    eye = ok & (op > 0.6)
    flower(bloom, pos[eye] + face[eye] * 0.002, face[eye], size[eye] * 0.36, 4, 0.9, lin("#ffffff"), width=0.6, bend=0, nu=2, nv=1)


def _vines(rng, n, start, goals, wob, k=44):
    s = np.linspace(0, 1, k)[None, :, None]
    a, c = start[:, None], goals[:, None]
    b = (a + c) / 2 + np.array([0, 0, 0.35]) + rng.normal(0, 0.08, (n, 1, 3))
    path = a * (1 - s) ** 2 + 2 * b * s * (1 - s) + c * s ** 2
    row = np.arange(n)[:, None] + 0 * s[..., 0]
    q = np.stack([row * 5.7, s[..., 0] * 6 + 0 * row, 0 * row], -1)
    w = np.minimum(1, s * 4) * wob
    return path + np.stack([noise(q, 1), noise(q, 2) * 0.6, noise(q, 3) * 0.5], -1) * w


def _cut_path(path, share):
    k = path.shape[1]
    q, _ = along(path, np.linspace(0, share, k)[None] * np.ones((len(path), 1)))
    return q


def pea(leaf, bloom, t):
    rng = np.random.default_rng(71)
    g = float(curve(t, (3.2, 0), (4.6, 0.3), (6.3, 0.95), (7.0, 1), (10.2, 1), (10.45, 0), (15.1, 0)))
    if g < 0.02:
        return
    fade = float(curve(t, (8.4, 0), (9.9, 1), (11, 1), (15.1, 0)))
    n = 34
    start = np.stack([rng.uniform(-2.1, -0.9, n), rng.uniform(0.5, 0.6, n)], -1)
    # First straight up behind the delphinium, then led over its cut stems.
    led = float(ramp(t, 6.85, 7.15)) if t > 5 else 0.0
    gx, up_z, over_z, over_y = rng.uniform(-2.12, -0.8, n), rng.uniform(0.7, 1.25, n), rng.uniform(0.34, 1.04, n), rng.uniform(-0.08, 0.3, n)
    goal = np.stack([gx, 0.5 * (1 - led) + over_y * led, up_z * (1 - led) + over_z * led], -1)
    path = _cut_path(_vines(rng, n, at(*start.T), goal, 0.16), g)
    col = mix(lin("#7ba15f"), STRAW, fade)
    tubes(leaf, path, 0.0034, 0.0016, col, m=5)
    m = 24
    where = np.linspace(0.06, 0.98, m)[None] + rng.uniform(-0.015, 0.015, (n, m))
    q, d = along(path, where)
    q = q.reshape(-1, 3)
    nn = n * m
    az = rng.uniform(0, TAU, nn)
    lc, f = vary(rng, lin("#74a060"), nn, 0.04, 0.1), np.clip(fade * 1.4 - rng.uniform(0, 0.4, nn), 0, 1)
    sz = rng.uniform(0.07, 0.105, nn) * min(1, g * 1.4)
    for j in (-0.55, 0.55):
        blades(leaf, q, az + j, 0.55, sz, sz * 0.36, 0.6 + f, c0=mix(lc, YELLOW, f), c1=mix(lc * 1.1, STRAW, f), nu=5, fold=0.12)
    m = 8
    where = rng.uniform(0.42, 0.99, (n, m))
    q, d = along(path, where)
    q = q.reshape(-1, 3)
    nn = n * m
    first = rng.uniform(6.05, 6.75, nn)
    s = ramp(t, first, first + 0.3) * (1 - ramp(t, first + 1.0, first + 1.4)) if t > 5 else np.zeros(nn)
    az = -np.pi / 2 + rng.normal(0, 0.9, nn)
    ok = s > 0.05
    if not ok.any():
        return
    ray = stalk(q[ok], az[ok], 0.85, 0.11 * s[ok], 0.35, 5)
    tubes(leaf, ray, 0.0018, 0.0012, lin("#8fb070"), m=4)
    r = 7
    fq, fd = along(ray, np.linspace(0.45, 1, r)[None] * np.ones((ok.sum(), 1)))
    fq = fq.reshape(-1, 3)
    a2 = np.tile(np.arange(r) * 2.1, ok.sum()) * 0.45 + np.repeat(az[ok], r) - 1.4
    sz = np.repeat(s[ok], r) * 0.030
    face = sph(a2, np.full(len(a2), 0.15))
    fq = fq + face * 0.012
    rot = frame(face)
    white = lin("#fdfcf7")
    # Standard, two wings and a keel make a pea flower.
    blades(bloom, fq, np.pi / 2, 1.15, sz, sz * 1.35, -0.1, cup=-0.45, prof=fan, c0=lin("#eef0d8"), c1=white, rot=rot, nu=5, nv=4)
    for j in (-0.4, 0.4):
        blades(bloom, fq + face * 0.004, -np.pi / 2 + j, 1.25, sz * 0.75, sz * 0.5, 0.2, cup=0.6, prof=petal, c0=white, rot=rot, nu=4)


def clematis(leaf, bloom, wood, t):
    rng = np.random.default_rng(83)
    n = 24
    start = np.stack([-1.42 + rng.normal(0, 0.035, n), np.full(n, 0.665)], -1)
    gx, wz = rng.uniform(-2.2, -0.55, n), rng.uniform(0.6, 1.16, n)
    led = float(curve(t, (6.6, 0), (7.6, 1), (10.4, 1), (10.8, 0), (18, 0)))
    lead = np.arange(n) % 3 != 0
    goal = np.stack([gx, np.where(lead, 0.62 - led * rng.uniform(0.3, 0.62, n), 0.66), wz - np.where(lead, led * 0.16, 0)], -1)
    whole = _vines(rng, n, at(*start.T), goal, 0.12)
    whole[..., 1] = np.minimum(whole[..., 1], 0.69)
    g = float(curve(t, (0, 0.6), (3.0, 0.6), (5.5, 0.85), (7.2, 1), (10.4, 1), (10.9, 0.6)))
    path = _cut_path(whole, g)
    tubes(wood, path, 0.0062, 0.0022, lin("#8a6a4a"), lin("#9b7a52"), 6)
    size = float(curve(t, (2.7, 0), (4.6, 1), (9.7, 1), (10.8, 0.75), (10.95, 0), (14.6, 0)))
    fade = float(curve(t, (9.0, 0), (10.4, 1), (12, 1), (14.7, 0)))
    m = 22
    where = np.linspace(0.12, 0.99, m)[None] + rng.uniform(-0.015, 0.015, (n, m))
    q, d = along(path, where)
    q = q.reshape(-1, 3)
    nn = n * m
    az, lose = -np.pi / 2 + rng.normal(0, 1.0, nn), rng.uniform(0.55, 1.05, nn)
    lc = vary(rng, lin("#5b8443"), nn, 0.05, 0.1)
    if size > 0.02:
        ok = fade < lose
        f = np.clip(fade * 1.2, 0, 1)
        for j in (-0.9, 0, 0.9):
            blades(leaf, q[ok], (az + j)[ok], 0.35, 0.062 * size, 0.034 * size, 0.7, c0=mix(lc, YELLOW * 0.9, f)[ok], c1=mix(lc * 1.1, BROWN, f)[ok], nu=5, fold=0.15, rib=1.15)
    m = 10
    where = rng.uniform(0.2, 1.0, (n, m))
    q, d = along(path, where)
    q = q.reshape(-1, 3)
    nn = n * m
    first = rng.uniform(6.7, 8.0, nn)
    s = (ramp(t, first, first + 0.3) * (1 - ramp(t, first + 1.15, first + 1.5))) if t > 5 else np.zeros(nn)
    face = unit(np.stack([rng.normal(0, 0.45, nn), np.full(nn, -1.0), rng.normal(0.35, 0.3, nn)], -1))
    ln = rng.uniform(0.05, 0.09, nn)
    ok = s > 0.05
    if not ok.any():
        return
    p = q + face * ln[:, None]
    u = np.linspace(0, 1, 4)[None, :, None]
    tubes(leaf, q[ok][:, None] * (1 - u) + p[ok][:, None] * u, 0.0016, 0.0013, lin("#7f9a55"), m=4)
    c = vary(rng, lin("#5b2a9c"), nn, 0.05, 0.08)
    flower(bloom, p[ok], face[ok], 0.060 * s[ok], 4, 1.2 - 1.05 * s[ok], c[ok] * 0.8, c[ok], width=0.74, bend=0.35, cup=0.12, rng=rng, nu=6, nv=4, rib=1.35, wave=0.05)
    flower(bloom, p[ok] + face[ok] * 0.002, face[ok], 0.014 * s[ok], 14, 1.0, lin("#dfe6b4"), width=0.2, bend=0.5, rng=rng, jitter=0.2, nu=2, nv=1)


# ---------------------------------------------------------------- the frame, the fire and the last word
def stachys(leaf, bloom, t):
    rng = np.random.default_rng(91)
    c = np.concatenate([spread(rng, 26, -2.3, -1.02, -0.68, -0.14, 0.145), spread(rng, 11, 1.5, 2.3, -0.68, -0.42, 0.14)])
    k = 26
    n = len(c) * k
    p = np.repeat(c, k, 0) + rng.normal(0, 0.026, (n, 2))
    size = float(curve(t, (0, 0.66), (2.4, 0.7), (4.8, 1), (8.5, 1), (10.5, 0.8)))
    az = np.tile(np.arange(k) * 2.4, len(c)) + rng.normal(0, 0.2, n)
    el = np.tile(np.linspace(1.25, 0.2, k), len(c)) + rng.normal(0, 0.1, n)
    ln = rng.uniform(0.085, 0.13, n) * size
    dull = float(curve(t, (1, 1), (3.5, 0), (9.5, 0), (11, 1)))
    col = mix(vary(rng, lin("#b9c4b4"), n, 0.02, 0.06), vary(rng, lin("#9aa191"), n, 0.03, 0.1), dull)
    blades(leaf, at(*p.T), az, el, ln, ln * 0.4, 0.75, fold=0.22, prof=lance, c0=col * 0.85, c1=np.clip(col * 1.12, 0, 1), nu=6, nv=4, rib=0.86, wave=0.05)
    m = 3
    n = len(c) * m
    p = np.repeat(c, m, 0) + rng.normal(0, 0.03, (n, 2))
    tall = rng.uniform(0.24, 0.36, n) * curve(t, (4.6, 0), (5.8, 1), (7.6, 1), (8.3, 0), (16, 0))
    on = tall > 0.02
    az, bend = rng.uniform(0, TAU, n), rng.uniform(0, 0.35, n)
    if not on.any():
        return
    path = stalk(at(*p[on].T), az[on], 1.45, tall[on], bend[on], 8)
    old = float(ramp(t, 7.0, 8.0))
    tubes(leaf, path, 0.0058, 0.0042, mix(lin("#c3ccbd"), STRAW, old), m=7)
    r = 9
    q, d = along(path, np.linspace(0.5, 1, r)[None] * np.ones((on.sum(), 1)))
    q, d = q.reshape(-1, 3), d.reshape(-1, 3)
    balls(leaf, q, np.tile([0.0125, 0.0125, 0.009], (len(q), 1)), mix(lin("#c9d1c4"), STRAW, old), a=4, b=8, rough=0.2)
    s = float(curve(t, (5.4, 0), (5.9, 1), (6.9, 1), (7.4, 0), (17, 0)))
    if s > 0.05:
        flower(bloom, q, d, 0.017 * s, 6, 0.35, lin("#b06fb0"), lin("#cf97cb"), width=0.55, bend=0.3, start=0.6, nu=2, nv=2, rng=rng)


def dahlia(leaf, bloom, wood, t):
    rng = np.random.default_rng(101)
    if not 4.8 < t < 10.6:
        return
    up = float(curve(t, (4.8, 0.0), (5.0, 0.16), (7.0, 0.95), (8.2, 1), (10.3, 1), (10.45, 0.12), (10.6, 0.0)))
    frost = float(ramp(t, 9.95, 10.12))
    c = np.array([[1.16, 0.3], [1.42, 0.0], [1.02, -0.08], [1.28, -0.34], [0.88, 0.42]])
    big = np.array([1.05, 0.86, 0.72, 0.56, 0.92])
    k = 7
    n = len(c) * k
    p = np.repeat(c, k, 0) + rng.normal(0, 0.03, (n, 2))
    b = np.repeat(big, k)
    az = np.tile(np.arange(k) / k * TAU, len(c)) + rng.normal(0, 0.2, n)
    el = rng.uniform(1.12, 1.45, n)
    path = stalk(at(*p.T), az, el, 0.98 * b * up * rng.uniform(0.82, 1.05, n), rng.uniform(-0.2, 0.1, n) + 0.9 * frost, 12)
    dead = lin("#2f2a1c")
    tubes(leaf, path, 0.0095 * b, 0.0045, mix(lin("#5f7d3b"), dead, frost), m=7)
    m = 11
    q, d = along(path, np.linspace(0.12, 0.93, m)[None] * np.ones((n, 1)))
    q = q.reshape(-1, 3)
    nn = n * m
    a2, ln = np.repeat(az, m) + np.tile(np.arange(m) * 1.57, n) + rng.normal(0, 0.25, nn), rng.uniform(0.15, 0.22, nn) * np.repeat(b, m) * min(1, 0.35 + up)
    lc = mix(vary(rng, lin("#3f6b33"), nn, 0.05, 0.1), dead, frost)
    ray = stalk(q, a2, 0.55 - 1.4 * frost, ln * 0.6, 0.5 + 0.6 * frost, 4)
    tubes(leaf, ray, 0.0028, 0.002, lc, m=4)
    for share, turn, sz in ((1.0, 0, 0.72), (0.85, 0.85, 0.55), (0.85, -0.85, 0.55), (0.45, 1.0, 0.42), (0.45, -1.0, 0.42)):
        lp, _ = along(ray, np.full((nn, 1), share))
        blades(leaf, lp[:, 0], a2 + turn, 0.2 - 1.3 * frost, ln * sz * (1 - 0.3 * frost), ln * sz * 0.52 * (1 - 0.5 * frost), 0.7, c0=lc, c1=np.clip(lc * 1.2, 0, 1), nu=7, fold=0.18, rib=1.2, wave=0.08)
    m = 4
    q, d = along(path, np.array([[0.68, 0.8, 0.9, 1.0]]) * np.ones((n, 1)))
    q, d = q.reshape(-1, 3), d.reshape(-1, 3)
    nn = n * m
    az, tall = np.repeat(az, m) + np.tile(np.arange(m) * 1.9, n), rng.uniform(0.1, 0.2, nn) * np.repeat(b, m)
    first = np.tile([7.7, 7.35, 7.0, 6.75], n) + rng.uniform(-0.15, 0.5, nn)
    grow = ramp(t, first - 0.6, first)
    ray = stalk(q, az, 1.15, tall * np.maximum(grow, 0.02), 0.15 + 1.8 * frost, 5)
    ok = grow > 0.05
    tubes(leaf, ray[ok], 0.0036, 0.003, mix(lin("#6b7f3b"), dead, frost), m=5)
    end, d = ray[:, -1], unit(ray[:, -1] - ray[:, -2] + np.array([0, -0.75, -0.05]) * (1 - frost))
    op = ramp(t, first, first + 0.45)
    bud = ok & (op < 0.05)
    if bud.any():
        balls(leaf, end[bud], np.full(bud.sum(), 0.012), mix(lin("#6f8a3c"), dead, frost), a=5, b=8)
    show = op >= 0.05
    if show.any():
        red = vary(rng, lin("#d3170f"), nn, 0.03, 0.06)[show]
        red = mix(red, lin("#3a1a10"), frost)
        s = 0.066 * (0.35 + 0.65 * op[show]) * np.repeat(0.75 + 0.25 * b, m)[show] * (1 - 0.35 * frost)
        for j, (e, sc, cnt) in enumerate(((0.05, 1.0, 13), (0.3, 0.93, 13), (0.56, 0.82, 12), (0.82, 0.68, 11), (1.08, 0.52, 9), (1.32, 0.36, 7))):
            flower(bloom, end[show] + d[show] * (0.004 * j) * op[show][:, None], d[show], s * sc, cnt, e + 0.55 * (1 - op[show]) - 0.9 * frost, red * (0.62 + 0.03 * j), np.clip(red * 1.12, 0, 1), width=0.44, bend=-0.35, cup=0.55, turn=j * 0.27, rng=rng, jitter=0.07, nu=5, nv=2)


ASTER = np.array([[1.72, 0.36], [1.98, 0.1], [2.16, 0.42], [1.7, 0.02], [2.06, -0.2], [1.78, -0.32], [1.5, 0.5]])


def aster(leaf, bloom, wood, t):
    rng = np.random.default_rng(113)
    # The old stems stand until the end of February; the new shoots follow in April.
    winter = t < 2.0 or t >= 10.4
    if 2.0 <= t < 3.0:
        return
    up = 1.0 if winter else float(curve(t, (3.0, 0), (4.5, 0.3), (6.5, 0.75), (8.0, 1), (12, 1), (14.9, 0)))
    dry = 1.0 if t < 2 else float(ramp(t, 9.7, 10.7))
    drop = 1.0 if t < 2 else float(ramp(t, 10.0, 10.9))
    big = np.array([1.02, 0.86, 1.1, 0.74, 0.58, 0.48, 1.0])
    k = 19
    n = len(ASTER) * k
    p = np.repeat(ASTER, k, 0) + rng.normal(0, 0.055, (n, 2))
    b = np.repeat(big, k)
    az = rng.uniform(0, TAU, n)
    path = stalk(at(*p.T), az, rng.uniform(1.25, 1.53, n), b * up * rng.uniform(0.8, 1.04, n), rng.uniform(-0.1, 0.22, n), 12, 0.02)
    sc = mix(lin("#6c7f45"), lin("#8b6c42"), dry)
    tubes(wood if dry > 0.8 else leaf, path, 0.0046, 0.0024, sc * 0.85, sc, 5)
    m = 26
    q, d = along(path, np.linspace(0.06, 0.95, m)[None] * np.ones((n, 1)))
    q = q.reshape(-1, 3)
    nn = n * m
    a2, ln = np.tile(np.arange(m) * 2.4, n) + rng.normal(0, 0.3, nn), rng.uniform(0.05, 0.085, nn) * np.tile(np.linspace(1.1, 0.6, m), n) * min(1, 0.4 + up)
    stay = rng.uniform(0, 1, nn) > drop * 0.88
    lc = mix(vary(rng, lin("#55773f"), nn, 0.05, 0.1), vary(rng, lin("#7a5c39"), nn, 0.05, 0.12), dry)
    blades(leaf, q[stay], a2[stay], 0.7 - 1.2 * dry, ln[stay], ln[stay] * 0.2, 0.5 + 0.9 * dry, c0=lc[stay], nu=4, fold=0.15)
    if up < 0.7:
        return
    m = 15
    q, d = along(path, rng.uniform(0.62, 1.0, (n, m)))
    q = q.reshape(-1, 3)
    nn = n * m
    az = rng.uniform(0, TAU, nn)
    ray = stalk(q, az, rng.uniform(0.7, 1.2, nn), rng.uniform(0.05, 0.15, nn) * np.repeat(0.7 + 0.3 * b, m) * ramp(up, 0.7, 1), -0.3, 4)
    tubes(wood if dry > 0.8 else leaf, ray, 0.0017, 0.0012, sc, m=4)
    end = ray[:, -1]
    d = unit(ray[:, -1] - ray[:, -2] + [0, -0.55, 0.1])
    first = 7.9 + rng.uniform(0, 0.85, nn)
    op = np.zeros(nn) if t < 2 else ramp(t, first, first + 0.3)
    old = np.ones(nn) if t < 2 else ramp(t, first + 1.25, first + 1.75)
    pick = np.repeat(np.repeat(np.array([0, 1, 0, 2, 1, 2, 1]), k), m)
    col = np.array([lin("#7a55b8"), lin("#a48bd6"), lin("#c06aa8")])[pick] * (1 + rng.normal(0, 0.06, (nn, 1)))
    bud = (op < 0.05) & (old < 0.5)
    if bud.any():
        balls(leaf, end[bud], np.full(bud.sum(), 0.0042), lin("#6f8450"), a=4, b=6)
    show = (op >= 0.05) & (old < 0.95)
    if show.any():
        c = mix(np.clip(col, 0, 1), lin("#8b7358"), old)[show]
        flower(bloom, end[show], d[show], 0.0185 * (0.4 + 0.6 * op[show]) * (1 - 0.55 * old[show]), 17, 1.25 - 1.1 * op[show] + 0.6 * old[show], c, width=0.24, bend=0.15, rng=rng, start=0.12, nu=2, nv=1, jitter=0.1)
        balls(bloom, end[show] + d[show] * 0.001, np.tile([0.0052, 0.0052, 0.0034], (show.sum(), 1)), mix(lin("#e9b52c"), lin("#6b4a2c"), old[show]), rot=frame(d[show]), a=4, b=8)
    seed = old > 0.6
    if seed.any():
        s = 0.0105 * ramp(old[seed], 0.6, 1.0)
        flower(bloom, end[seed], d[seed], s, 22, 0.75, lin("#c9b28a"), lin("#e6d8b8"), width=0.10, bend=0.1, rng=rng, jitter=0.45, nu=2, nv=1)


def litter(leaf, t):
    """Leaves that blow in from outside in October and rot over the winter."""
    rng = np.random.default_rng(127)
    n = 170
    x, y, land = rng.uniform(-2.3, 2.3, n), rng.uniform(FRONT + 0.03, 0.66, n), rng.uniform(9.4, 10.9, n)
    m = t + 12 if t < 4 else t
    fall = np.clip((m - land + 0.16) / 0.16, 0, 1)
    size = rng.uniform(0.032, 0.055, n) * (1 - ramp(m, 12.3, 14.6)) * (fall > 0) * (m > 9)
    z = ground(x, y) + 0.012 + (1 - fall) * 1.7
    x = x + (1 - fall) * 0.8 + 0.08 * np.sin(fall * 9 + x * 5) * (1 - fall)
    c = np.array([lin("#c9842a"), lin("#a8512a"), lin("#d3a83c"), lin("#8a5a34")])[rng.integers(0, 4, n)]
    c = mix(c, lin("#4d3a28"), ramp(m, 11.2, 13.2))
    ok = size > 0.004
    az, el, roll = rng.uniform(0, TAU, n), rng.uniform(-0.3, 0.5, n), rng.normal(0, 0.5, n)
    if ok.any():
        blades(leaf, np.stack([x, y, z], -1)[ok], az[ok] + 6 * (1 - fall[ok]), el[ok] * (1 + 3 * (1 - fall[ok])), size[ok], size[ok] * 0.72, 0.5, roll=roll[ok] * (1 + 4 * (1 - fall[ok])), prof=lobed(2.5), c0=c[ok], c1=c[ok] * 1.1, nu=9, rib=1.3)


def everything(t):
    leaf, bloom, wood = Bag(), Bag(), Bag()
    t = t % 12
    bulbs(leaf, wood, t)
    snowdrop(leaf, bloom, t)
    tulip(leaf, bloom, t)
    poppy(leaf, bloom, t)
    gypsophila(leaf, bloom, t)
    nasturtium(leaf, bloom, t)
    delphinium(leaf, bloom, t)
    pea(leaf, bloom, t)
    clematis(leaf, bloom, wood, t)
    stachys(leaf, bloom, t)
    dahlia(leaf, bloom, wood, t)
    aster(leaf, bloom, wood, t)
    litter(leaf, t)
    return leaf, bloom, wood


if __name__ == "__main__":
    import time
    for m in np.arange(0, 12, 0.5):
        s = time.time()
        bags = everything(m)
        ok = all(np.isfinite(b.arrays()[0]).all() and np.isfinite(b.arrays()[2]).all() for b in bags)
        print(m, [len(b.arrays()[1]) for b in bags], round(time.time() - s, 2), "s", "" if ok else "NOT FINITE")
