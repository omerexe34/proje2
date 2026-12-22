"""Puts pictures under or beside each other: python tools/sheet.py out.png a.png b.png … [--w 960] [--cols 1]"""
import sys
from PIL import Image
a = sys.argv[1:]; w = 960; cols = 1
if '--w' in a: i = a.index('--w'); w = int(a[i + 1]); del a[i:i + 2]
if '--cols' in a: i = a.index('--cols'); cols = int(a[i + 1]); del a[i:i + 2]
P = [Image.open(p).convert('RGB') for p in a[1:]]; P = [p.resize((w, round(p.height * w / p.width)), Image.LANCZOS) for p in P]; rows = [P[i:i + cols] for i in range(0, len(P), cols)]
o = Image.new('RGB', (w * cols, sum(max(p.height for p in r) for r in rows))); y = 0
for r in rows:
    for i, p in enumerate(r): o.paste(p, (i * w, y))
    y += max(p.height for p in r)
o.save(a[0])
