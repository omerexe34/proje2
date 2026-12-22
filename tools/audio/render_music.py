"""Renders the soundtrack.   python tools/audio/render_music.py [track ...] [--wav DIR] [--no-mp3] [--solo ch,ch] [--stems]

Each track is composed and synthesised by tracks/<name>.py; this script mixes it to two loop stems, encodes
assets/audio/<track>_a.mp3 / _b.mp3 with a wrapped lead-in and lead-out, and writes the loop points to assets/audio/music.json.
META of a track goes into the same file: bFloor = level of stem b at intensity 0, drops = [first bar, last bar] of the climaxes.
The bar before each climax is written as a fill, so the game can jump there at any moment without losing the beat.
A track takes 60-100 s on one core; two may run at the same time. Needs numpy, scipy and ffmpeg (libmp3lame).
"""
import argparse, fcntl, importlib, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.dont_write_bytecode = True; sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'tracks'))
from dsp import *

ROOT = os.path.abspath(os.path.join(HERE, '..', '..')); OUT = os.path.join(ROOT, 'assets', 'audio')
TRACKS = ['menu', 'balat', 'uludag', 'kapadokya', 'kackar', 'erciyes', 'istanbul']
PRE, POST = 0.5, 0.5                     # seconds of wrapped material before and after the loop
RATE, KBPS, MAX_KB = 32000, 86, 785       # 32 kHz spends the few bits below 15 kHz, where they are audible; files stay under 800 kB


def write_wav(path, x, sr=SR):
    from scipy.io import wavfile
    os.makedirs(os.path.dirname(path), exist_ok=True); wavfile.write(path, sr, np.asarray(x.T, np.float32))


def encode(x, path):
    """Loop buffer -> MP3 with lead-in and lead-out, always under MAX_KB: the encoder may overshoot its average, then it tries again with less."""
    kbps = int(min(KBPS, MAX_KB * 8 / (x.shape[1] / SR + PRE + POST))); p, q = smp(PRE), smp(POST); y = np.concatenate([x[:, -p:], x, x[:, :q]], -1).astype(np.float32)
    while True:
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-threads', '1', '-f', 'f32le', '-ar', str(SR), '-ac', '2', '-i', '-', '-af', f'aresample={RATE}:filter_size=64:cutoff=0.95', '-ar', str(RATE),
                        '-c:a', 'libmp3lame', '-b:a', f'{kbps}k', '-abr', '1', '-joint_stereo', '1', '-compression_level', '0', '-cutoff', '15200', '-map_metadata', '-1', '-id3v2_version', '0', '-fflags', '+bitexact', '-flags:a', '+bitexact', path],
                       input=y.T.tobytes(), check=True)
        if os.path.getsize(path) <= MAX_KB * 1000: return
        kbps -= 1


def decode(path, sr=SR):
    r = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-f', 'f32le', '-ar', str(sr), '-ac', '2', '-'], capture_output=True, check=True)
    return np.frombuffer(r.stdout, np.float32).reshape(-1, 2).T.astype(float)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('tracks', nargs='*'); ap.add_argument('--wav'); ap.add_argument('--no-mp3', action='store_true'); ap.add_argument('--solo'); ap.add_argument('--stems', action='store_true')
    o = ap.parse_args(); meta_path = os.path.join(OUT, 'music.json')
    for name in o.tracks or TRACKS:
        t = time.time(); mod = importlib.import_module(name); song = mod.build(); M = dict(getattr(mod, 'MIX', {}))
        for k in ('hall', 'room'):
            if callable(M.get(k)): M[k] = M[k](song)
        keep = {} if o.stems else None
        a, b = song.mix(solo=o.solo.split(',') if o.solo else None, keep=keep, **M)
        if o.wav:
            write_wav(f'{o.wav}/{name}_a.wav', a); write_wav(f'{o.wav}/{name}_b.wav', b)
            if keep is not None: np.savez(f'{o.wav}/{name}_ch.npz', **keep)
            json.dump(dict(bpm=song.bpm, spb=song.spb, bpb=song.bpb, bars=song.bars, sec=song.sec, key=song.key, sections=song.sections, log=song.log), open(f'{o.wav}/{name}.json', 'w'))
        if not o.no_mp3 and not o.solo:
            os.makedirs(OUT, exist_ok=True)
            for s, x in (('a', a), ('b', b)): encode(x, f'{OUT}/{name}_{s}.mp3')
            lock = open(os.path.join(HERE, 'render_music.py')); fcntl.flock(lock, fcntl.LOCK_EX)                       # two renders may finish together
            meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
            meta.update(version=1, start=PRE); tr = meta.setdefault('tracks', {})
            tr[name] = dict(title=song.title, a=f'{name}_a.mp3', b=f'{name}_b.mp3', start=PRE, length=song.sec, bpm=round(song.bpm, 4), beatsPerBar=song.bpb, bars=song.bars, key=song.key, **getattr(mod, 'META', {}))
            meta['tracks'] = {k: tr[k] for k in TRACKS if k in tr}
            with open(meta_path, 'w') as f: json.dump(meta, f, ensure_ascii=False, indent=1); f.write('\n')
            lock.close(); print(f'  mp3 {os.path.getsize(f"{OUT}/{name}_a.mp3") / 1000:.0f} + {os.path.getsize(f"{OUT}/{name}_b.mp3") / 1000:.0f} kB')
        print(f'  total {time.time() - t:.0f} s')


if __name__ == '__main__': main()
