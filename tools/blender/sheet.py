"""Contact sheet of a folder of pictures: sheet.py DIR [columns] [width]"""
import glob, os, sys
from PIL import Image, ImageDraw
d = sys.argv[1]; k = int(sys.argv[2]) if len(sys.argv) > 2 else 2; w = int(sys.argv[3]) if len(sys.argv) > 3 else 800
fs = sorted(f for f in glob.glob(d + "/*.png") if not f.endswith(("sheet.png", ".part.png")))
h = w * 9 // 16
s = Image.new("RGB", (k * w, -(-len(fs) // k) * h), "white")
for i, f in enumerate(fs):
    s.paste(Image.open(f).convert("RGB").resize((w, h), Image.LANCZOS), (i % k * w, i // k * h))
    ImageDraw.Draw(s).text((i % k * w + 8, i // k * h + 6), os.path.basename(f)[:-4], fill="black")
s.save(d + "/sheet.png")
