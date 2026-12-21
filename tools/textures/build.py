"""Builds the shared tileable PBR texture set: assets/textures/<name>_{c,n,r}.webp for every entry of LIB in src/render/materials.js.

    PY=/tmp/claude-0/s/937855865124/scratchpad/venv/bin/python      # numpy, scipy, pillow, bpy 5.3
    $PY tools/textures/build.py soil grass      # some textures (each takes 15-60 s on two threads)
    $PY tools/textures/build.py all             # everything, one after the other, each in its own process
    options: --render    only render and cache the Blender passes in $TEX_SCRATCH (ground.py textures; keeps single commands short)
             --compose   reuse those cached passes (only colour grading and packing)
             --pack      only encode the finished maps in $TEX_SCRATCH/final again (after a change of texkit.Q)
             --draft     half resolution and few samples, for look development
             --sheet     also write <scratch>/<name>_sheet.png and <name>_tiled.png

Generators: ground.py (soil, forestfloor, grass, tuffsoil, gravel: real geometry rendered from above in Blender),
mineral.py (tuffrock, rock, snow, ice), built.py (cobble, stonewall, planks, bark, rooftile, plaster, metal); helpers in
texkit.py (periodic numpy noise, AO, packing) and patch.py (Blender patch renderer). Everything is seeded and deterministic.
check.py writes 4×4 sheets and checks seams, sizes and value ranges; dev/texture_check.js shows the set in the engine.
"""
import os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import texkit

WHERE = dict(soil='ground', forestfloor='ground', grass='ground', tuffsoil='ground', gravel='ground', tuffrock='mineral', rock='mineral', snow='mineral',
             ice='mineral', cobble='built', stonewall='built', planks='built', bark='built', rooftile='built', plaster='built', metal='built')


def main():
    args = sys.argv[1:]; flags = {a for a in args if a.startswith('--')}; names = [a for a in args if not a.startswith('--')]
    if names == ['all']:
        for n in WHERE: subprocess.run([sys.executable, __file__, n, *flags], check=True)
        return
    for n in names:
        t = time.time(); mod = __import__(WHERE[n])
        if '--pack' in flags: print(n, texkit.pack(n), 'KB', flush=True); continue
        if '--render' in flags:
            if WHERE[n] != 'ground': continue                  # nothing to render, numpy only
            mod.RENDER_ONLY = True
            try: getattr(mod, n)(draft='--draft' in flags)
            except mod.Rendered: print(f'{n} passes rendered in {time.time() - t:.0f}s', flush=True); continue
        getattr(mod, n)(draft='--draft' in flags, compose='--compose' in flags)
        if '--sheet' in flags: print(texkit.sheet(n), texkit.tiled(n))
        print(f'{n} done in {time.time() - t:.0f}s', flush=True)


if __name__ == '__main__': main()
