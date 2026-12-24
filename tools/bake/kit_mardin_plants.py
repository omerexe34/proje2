"""Where do the plants of the pots belong? Builds every house, terrace, wall and roof of the kit "mardin" (nothing is baked), collects the places its pots leave free and writes them as
PLANTS into src/render/biomes/mardin.js: model → [x, y, z, size, kind, …] in the axes of the game, size 1 = as baked (flower_red … in kit_mardin_green.py), kind = place in KINDS.
Once more after every change of a pot:   python tools/bake/kit_mardin_plants.py"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit_mardin as KM

KINDS = ['red', 'pink', 'coral', 'herb']; FILE = os.path.join(KM.ROOT, 'src/render/biomes/mardin.js')


def places(name):
    b = KM.MODELS[name](); out = []
    for (x, y, z), r, kind, color in getattr(b, 'green', None) or (): out += [round(float(x), 2), round(float(z), 2), round(float(-y), 2), round(r / 0.20, 2), color % 3 if kind == 'geranium' else 3]
    return out


def main():
    P = {n: places(n) for n in [*KM.BUILD, *KM.SETS['yard'][1], *KM.SETS['side_roofs'][1]]}; P = {n: p for n, p in P.items() if p}; num = lambda v: re.sub(r'^(-?)0\.', r'\1.', f'{v:g}'); t = 'const PLANTS = { ' + ', '.join(f'{n}: [' + ', '.join(map(num, p)) + ']' for n, p in P.items()) + ' };'
    s = open(FILE).read(); s, n = re.subn(r'const PLANTS = \{.*?\};', lambda m: t, s, flags=re.S); assert n == 1, 'no line "const PLANTS = {…};" in mardin.js'; open(FILE, 'w').write(s); print(len(P), 'models,', sum(len(p) // 5 for p in P.values()), 'plants', json.dumps({n: len(p) // 5 for n, p in P.items()}))


if __name__ == '__main__': main()
