#!/usr/bin/env python3
"""AeroHorizon 2026 - fine relief.

Writes terrain/dem/<z>/<x>_<y>.webp (512 px Web Mercator tiles, lossless; height = (G*256 + B) / 2 - 12000 m)
and terrain/dem/index.json from the public AWS Terrain Tiles (Terrarium: EU-DEM, SRTM, 3DEP, ...).

  pip install numpy pillow requests
  python3 tools/build_dem.py tools/hd_sites.json      z11 (~58 m) over Spain and Portugal and around every airport, z12 (~29 m) in the mountains
"""
import io, json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np, requests
from PIL import Image
T = 512; ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'terrain', 'dem'); RAW = os.environ.get('DEM_RAW', os.path.join(ROOT, '.raw')); URL = 'https://elevation-tiles-prod.s3.amazonaws.com/terrarium/{}/{}/{}.png'
def px(la, lo, z): s = math.sin(math.radians(la)); w = 2 ** (z - 1); return (lo + 180) / 360 * w, (.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * w   # in 512 px tiles
S = requests.Session(); S.mount('https://', requests.adapters.HTTPAdapter(pool_connections=48, pool_maxsize=48, max_retries=4))
def one(z, x, y):
    for i in range(5):
        try:
            r = S.get(URL.format(z, x, y), timeout=40)
            if r.status_code in (403, 404): return None
            r.raise_for_status(); return np.asarray(Image.open(io.BytesIO(r.content)).convert('RGB')).astype('i4')
        except Exception:
            if i == 4: raise
            time.sleep(1 + i)
def despike(h):
    p = np.pad(h, 1, mode='edge'); n = np.stack([p[1 + a:p.shape[0] - 1 + a, 1 + b:p.shape[1] - 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]); m = np.median(n, 0)
    bad = (np.abs(h - m) > 250) & ((h > np.sort(n, 0)[-2] + 200) | (h < np.sort(n, 0)[1] - 200)) | (h < -11000) | (h > 8900); return np.where(bad, m, h)
def tile(j):
    z, x, y = j; p = os.path.join(RAW, str(z), f'{x}_{y}.webp')
    if os.path.exists(p): return 0
    q = [[one(z, 2 * x + i, 2 * y + k) for i in range(2)] for k in range(2)]; h = np.zeros((T, T))
    for k in range(2):
        for i in range(2):
            a = q[k][i]
            if a is not None: h[k * 256:k * 256 + 256, i * 256:i * 256 + 256] = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
    return save(p, despike(h))
def save(p, h):
    v = (np.round((h + 32768) * 2) * 2).astype('i4'); im = np.stack([v >> 16, v >> 8 & 255, v & 255], -1).astype('u1')
    Image.fromarray(im).save(p + '.tmp', 'WEBP', lossless=True, quality=70, method=5); os.replace(p + '.tmp', p); return os.path.getsize(p)
def save16(p, h):
    v = np.clip(np.round((h + 12000) * 2), 0, 65535).astype('i4'); im = np.stack([v * 0, v >> 8, v & 255], -1).astype('u1')
    Image.fromarray(im).save(p + '.tmp', 'WEBP', lossless=True, quality=70, method=5); os.replace(p + '.tmp', p); return os.path.getsize(p)
def load(p): a = np.asarray(Image.open(p).convert('RGB')).astype('i4'); return ((a[..., 0] << 16 | a[..., 1] << 8 | a[..., 2]) / 4 - 32768).astype('f4')
def smooth(a, b, v): t = np.clip((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
import functools
@functools.lru_cache(160)
def alpha(x, y):
    """water share (0..1) and brightness (0..255) of a z12 tile of the HD photo, 256 x 256 x 2; None where there is no photo"""
    p = os.path.join(ROOT, '..', 'hd', '12', f'{x}_{y}.avif')
    if not os.path.exists(p): return None
    import cv2
    try: import pillow_avif  # noqa
    except ImportError: pass
    im = Image.open(p)
    rs = lambda a: cv2.resize(a.astype('f4'), (256, 256), interpolation=cv2.INTER_AREA); lum = rs(np.asarray(im.convert('RGB')).astype('f4').mean(-1))
    return np.stack([np.zeros((256, 256), 'f4') if 'A' not in im.getbands() else rs((255 - np.asarray(im.getchannel('A')).astype('f4')) / 127), lum], -1)   # (no alpha: all land)
@functools.lru_cache(1)
def decks():
    """bridges over water look like land in the photo: their lines (tools/build_roads.py) keep them out of the relief"""
    p = os.path.join(ROOT, '..', 'road', '.bridges.json'); L = json.load(open(p)) if os.path.exists(p) else []
    P = [np.array(l) for l in L]; return P, np.array([[*q.min(0), *q.max(0)] for q in P]) if P else np.zeros((0, 4))
def coast(B, z, x, y):
    """3 x 3 tiles of relief: land and sea follow the coastline of the photo (reclaimed islands, harbours, lagoons)"""
    import cv2; W = np.full((*B.shape, 2), np.nan, 'f4'); any_ = False
    if z == 11:
        for k in range(6):
            for i in range(6):
                a = alpha(2 * (x - 1) + i, 2 * (y - 1) + k)
                if a is not None: W[k * 256:k * 256 + 256, i * 256:i * 256 + 256] = a; any_ = True
    else:
        for k in range(3):
            for i in range(3):
                a = alpha(x - 1 + i, y - 1 + k)
                if a is not None: W[k * T:k * T + T, i * T:i * T + T] = cv2.resize(a, (T, T), interpolation=cv2.INTER_LINEAR); any_ = True
    if not any_ or not np.nanmin(B) <= 1.5: return B
    W, lum = W[..., 0], W[..., 1]
    with np.errstate(invalid='ignore'):
        land = W < .3; wet = W > .7; ok = land & ((lum > 80) | (B > 0)); n, lab, st, _ = cv2.connectedComponentsWithStats(ok.astype('u1'), connectivity=8); land = ok & (st[:, 4] >= 6)[lab]   # glints and waves on the open sea are not islands: new ground must be bright (sand, buildings)
        B = B.copy(); up = land & (B <= 1.6) & (B > -40)
        P, bb = decks(); k = 2.0 ** (z - 14)   # (stored in z14 tile units)
        if len(P):
            M = np.zeros(B.shape, 'u1'); x0, y0 = x - 1, y - 1
            for i in np.nonzero((bb[:, 2] * k > x0) & (bb[:, 0] * k < x0 + 3) & (bb[:, 3] * k > y0) & (bb[:, 1] * k < y0 + 3))[0]: cv2.polylines(M, [np.round((P[i] * k - [x0, y0]) * T).astype('i4')], False, 1, 3 if z == 11 else 5)
            up &= M == 0
        near = cv2.GaussianBlur(land.astype('f4'), (0, 0), 1.2)
        B[up] = 1.6 + 1.2 * np.clip(near[up] * 2 - 1, 0, 1)   # reclaimed ground: two or three metres above the sea
        n, lab = cv2.connectedComponents((wet & (B <= 9) | (B <= 0) & ~land & ~np.isnan(B)).astype('u1')); sea = np.unique(lab[(B <= 0) & ~land & ~np.isnan(B)]); m = np.isin(lab, sea[sea > 0]) & wet & (B > 0); B[m] = 0
    return B
def bake(j):
    """second pass, with the neighbouring tiles: crests sharpened on rugged ground, a sea bed under the coastal sea the source leaves flat at 0 m"""
    import cv2; cv2.setNumThreads(1); z, x, y = j; done = os.path.join(ROOT, str(z), f'{x}_{y}.webp')
    if os.environ.get('COAST_ONLY') and os.path.exists(done) and load(os.path.join(RAW, str(z), f'{x}_{y}.webp')).min() > 3: return os.path.getsize(done)
    M = 512 if z < 12 else 256; B = np.full((3 * T, 3 * T), np.nan, 'f4')
    for k in range(3):
        for i in range(3):
            q = os.path.join(RAW, str(z), f'{x + i - 1}_{y + k - 1}.webp')
            if os.path.exists(q): B[k * T:k * T + T, i * T:i * T + T] = load(q)
    la0 = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + .5) / 2 ** (z - 1))))); lo0 = (x + .5) / 2 ** (z - 1) * 360 - 180
    if not (51 < la0 < 53.6 and 3 < lo0 < 7.5): B = coast(B, z, x, y)   # (not in the Netherlands, much of it really is below the sea)
    s = slice(T, 2 * T); h = B[s, s].copy(); E = np.where(np.isnan(B), np.nan, B)[T - 1:2 * T + 1, T - 1:2 * T + 1]; C = np.pad(h, 1, mode='edge'); E = np.where(np.isnan(E), C, E)
    mn, mx = cv2.erode(E, np.ones((3, 3), 'u1'))[1:-1, 1:-1], cv2.dilate(E, np.ones((3, 3), 'u1'))[1:-1, 1:-1]; av = cv2.blur(E, (3, 3))[1:-1, 1:-1]; r = mx - mn; k = .75 * smooth(110, 420, r)
    out = np.where(h > 0, np.clip(h + k * (h - av), mn - r * .25, mx + r * .25), h)
    sea = (h <= 0) & (h >= -3)
    if sea.any():
        land = np.nan_to_num(B, nan=0) > 0; lat = math.atan(math.sinh(math.pi * (1 - 2 * (y + .5) / 2 ** (z - 1)))); mpp = 40075016 * math.cos(lat) / (T * 2 ** (z - 1))
        d = cv2.distanceTransform((~land).astype('u1'), cv2.DIST_L2, 5)[s, s] * mpp if land.any() else np.full_like(h, 30000)
        dep = np.minimum(160, .6 + 18 * (1 - np.exp(-d / 700)) + .0035 * d); out = np.where(sea, np.minimum(h, -dep), out)
    # rounding by ruggedness: half a metre on plains, 1-4 m on steep ground (invisible there, a third smaller)
    q = np.where(r > 24, 4, np.where(r > 8, 2, np.where(r > 3, 1, .5))); return save16(os.path.join(ROOT, str(z), f'{x}_{y}.webp'), np.where(out > 1, np.maximum(np.round(out / q) * q, 1), out))
def main():
    D = json.load(open(sys.argv[1])); W = {11: set(), 12: set()}
    def box(z, la, lo, km):
        x, y = px(la, lo, z); r = km * 1000 / (40075016 * math.cos(math.radians(la)) / 2 ** (z - 1)); W[z] |= {(i, j) for i in range(int(x - r), int(x + r) + 1) for j in range(int(y - r), int(y + r) + 1)}
    for s, w, n, e in [(35.7, -9.9, 43.95, 4.6), (27.4, -18.4, 29.6, -13.2)]:
        a, b = px(n, w, 11); c, d = px(s, e, 11); W[11] |= {(i, j) for i in range(int(a), int(c) + 1) for j in range(int(b), int(d) + 1)}
    for a in D['apt']: box(11, a['lat'], a['lon'], 40)
    for p in D['pts']: box(11, *p['p'], 30)
    for a in D['apt']:
        if a['i'] in {'LOWI', 'LSZH', 'LFLJ', 'VNLK', 'KASE', 'KSEZ', 'NZQN', 'SBRJ', 'LPMA', 'TNCM', 'TNCS', 'LXGB', 'VHHH', 'LESU', 'LEAS', 'LEGR', 'LEPA', 'GCXO', 'GCTS', 'GCLP', 'GCLA', 'GCHI', 'KSFO', 'SCEL', 'PHNL'}: box(12, a['lat'], a['lon'], 16)
    for la, lo, km in [(42.63, .35, 26), (42.6, .95, 26), (42.7, -.35, 18), (42.45, 1.75, 20), (43.19, -4.85, 22), (37.06, -3.25, 22), (40.82, -3.95, 26), (40.28, -5.25, 20), (39.82, 2.8, 26), (28.27, -16.6, 30), (27.95, -15.6, 22), (28.7, -17.87, 16), (41.6, 1.82, 14), (36.75, -5.35, 16), (43.05, -6.1, 20), (38.0, -2.85, 18), (40.1, -1.0, 14)]: box(12, la, lo, km)
    J = [(z, *t) for z in sorted(W) for t in sorted(W[z])]; print({z: len(v) for z, v in W.items()}, flush=True); t0 = time.time(); by = 0
    for z in W: os.makedirs(os.path.join(ROOT, str(z)), exist_ok=True); os.makedirs(os.path.join(RAW, str(z)), exist_ok=True)
    with ThreadPoolExecutor(20) as ex:
        for i, b in enumerate(ex.map(tile, J)):
            by += b
            if i % 200 == 0: print(f'{i}/{len(J)} {by / 1e6:.0f} MB {time.time() - t0:.0f} s', flush=True)
    print('baking', flush=True)
    with ProcessPoolExecutor() as ex: by = sum(ex.map(bake, J, chunksize=8))
    out = {}
    for z in W:
        rows = {}
        for f in os.listdir(os.path.join(ROOT, str(z))):
            if f.endswith('.webp'): x, y = map(int, f[:-5].split('_')); rows.setdefault(y, []).append(x)
        out[z] = []
        for y in sorted(rows):
            r = [y]
            for x in sorted(rows[y]):
                if len(r) > 1 and r[-1] == x - 1: r[-1] = x
                else: r += [x, x]
            out[z].append(r)
    json.dump(out, open(os.path.join(ROOT, 'index.json'), 'w'), separators=(',', ':')); print('done', f'{by / 1e6:.0f} MB')
if __name__ == '__main__': main()
