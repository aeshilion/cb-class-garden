"""Class pictures: one border, a quarter of it in each season.
python3 tools/cover.py PICTURES OUT.webp WIDTH HEIGHT CUT CUT CUT   (cuts as shares of the width)"""
import glob
import os
import subprocess
import sys
from PIL import Image, ImageDraw
src, out, W, H, *cuts = sys.argv[1:]
W, H = int(W), int(H)
edges = [0, *(round(float(c) * W) for c in cuts), W]
seasons = sorted(glob.glob(f'{src}/m*.png'))  # January, April, August, October
assert len(seasons) == 4, seasons
cover = Image.new('RGB', (W, H))
for a, b, f in zip(edges, edges[1:], seasons):
    picture = Image.open(f).convert('RGB').resize((W, H), Image.LANCZOS)
    cover.paste(picture.crop((a, 0, b, H)), (a, 0))
line = ImageDraw.Draw(cover)
for x in edges[1:-1]:
    line.rectangle((x - W // 640, 0, x + W // 640, H), fill='white')
cover.save(f'{src}/cover.png')
for q in range(86, 50, -4):  # at most 300 KB
    subprocess.run(['cwebp', '-quiet', '-m', '6', '-q', str(q), f'{src}/cover.png', '-o', out], check=True)

    if os.path.getsize(out) <= 300_000:
        break
print(out, q, os.path.getsize(out))
