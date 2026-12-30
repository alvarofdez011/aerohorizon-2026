#!/usr/bin/env python3
"""AeroHorizon 2026 - HD satellite ground.

Builds the streamed HD imagery tiles (terrain/hd/<z>/<x>_<y>.avif + terrain/hd/index.json) from the ESA WorldCover
Sentinel-2 composite (10 m, cloud free, 2021, CC BY 4.0, public bucket on AWS; nothing to sign up for).

  pip install rasterio numpy opencv-python-headless pillow pillow-avif-plugin
  python3 tools/build_hd_sat.py --list tiles.json            build the tiles named in a list {"14":[[x,y],...],"12":[...]}
  python3 tools/build_hd_sat.py --bbox 35.9 -9.6 43.9 4.4 --z 14    build a whole area (all of Iberia at full detail: ~2 GB)
  python3 tools/build_hd_sat.py --index                      only rebuild index.json from the files on disk

Tiles are 512 px (Web Mercator, tile numbers of 512 px tiles: x = floor(mercator px at zoom z / 512)).
RGB = surface albedo (sRGB), alpha = 255 land .. 128 water (found with the near infrared band). Finished tiles are skipped, so a
build can be stopped and continued. Ocean tiles and tiles without data are not written (listed in terrain/hd/.skip while building).
"""
import argparse, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif', GDAL_HTTP_MULTIPLEX='YES', GDAL_HTTP_MAX_RETRY='6', GDAL_HTTP_RETRY_DELAY='2', VSI_CACHE='TRUE', GDAL_CACHEMAX='256')
T = 512
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'terrain', 'hd')
URL = '/vsicurl/https://esa-worldcover-s2.s3.amazonaws.com/rgbnir/2021/{ns}{la:02d}/ESA_WorldCover_10m_2021_v200_{ns}{la:02d}{ew}{lo:03d}_S2RGBNIR.tif'
QUAL = {14: 68, 13: 68, 12: 66, 10: 66}
MIS = set()

def world(z): return T * 2 ** (z - 1)          # mercator px at zoom z (256 px tiles convention)
def lonlat(px, py, z):
    n = world(z); return px / n * 360 - 180, np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * py / n))))

def src(la, lo):
    import rasterio
    from rasterio.errors import RasterioIOError
    k = (la, lo)
    if k in MIS: return None
    u = URL.format(ns='N' if la >= 0 else 'S', la=abs(la), ew='E' if lo >= 0 else 'W', lo=abs(lo))
    for i in range(4):
        try: return rasterio.open(u)
        except RasterioIOError as e:
            if '404' in str(e) or 'does not exist' in str(e) or 'not recognized' in str(e): break
            time.sleep(1 + i)
    MIS.add(k); return None

def region(lo0, la0, lo1, la1, step):
    """reads the composite over a lon/lat box at `step` degrees per pixel (>= 1/12000); returns 4 x H x W (0 = no data)"""
    from rasterio.windows import Window
    from rasterio.enums import Resampling
    f = max(1, int(step * 12000 + 1e-6)); f = 2 ** int(math.log2(f)); n = 12000 // f   # native or an exact overview
    x0, x1 = math.floor((lo0 + 180) * n) - 2, math.ceil((lo1 + 180) * n) + 2
    y0, y1 = math.floor((90 - la1) * n) - 2, math.ceil((90 - la0) * n) + 2
    out = np.zeros((4, y1 - y0, x1 - x0), 'f4')
    for ty in range(y0 // n, (y1 - 1) // n + 1):
        for tx in range(x0 // n, (x1 - 1) // n + 1):
            d = src(89 - ty, tx - 180)
            if d is None: continue
            a0, a1, b0, b1 = max(x0, tx * n), min(x1, tx * n + n), max(y0, ty * n), min(y1, ty * n + n)
            w = Window((a0 - tx * n) * f, (b0 - ty * n) * f, (a1 - a0) * f, (b1 - b0) * f)
            for i in range(5):
                try: out[:, b0 - y0:b1 - y0, a0 - x0:a1 - x0] = d.read(window=w, out_shape=(4, b1 - b0, a1 - a0), resampling=Resampling.nearest); break
                except Exception:
                    if i == 4: raise
                    time.sleep(2 + 2 * i)
            d.close()
    return out, x0 / n - 180, 90 - y0 / n, 1 / n

GAIN = np.array([1.9, 1.9, 1.85], 'f4')   # brighter storage: better use of the 8 bits; the shader brings it back
def colour(a, wat):
    """reflectance -> display albedo: a little haze is taken off the blue, bright roofs and snow roll off instead of clipping"""
    rgb = a[:3] / 10000.0
    rgb = np.maximum(rgb - np.array([.004, .006, .010], 'f4')[:, None, None], 0.0008) * GAIN[:, None, None]
    m = rgb.max(0); k = np.where(m > .45, (.45 + .5 * (1 - np.exp(-(m - .45) / .5))) / np.maximum(m, 1e-4), 1); rgb = rgb * k
    s = np.where(rgb <= .0031308, rgb * 12.92, 1.055 * np.maximum(rgb, 1e-6) ** (1 / 2.4) - .055)
    return np.clip(s * 255 + .5, 0, 255).astype('u1')

def block(job):
    """one group of tiles: read once, resample, write"""
    import cv2; cv2.setNumThreads(1)
    from PIL import Image
    try: import pillow_avif  # noqa
    except ImportError: pass
    z, tiles = job; X0 = min(t[0] for t in tiles); X1 = max(t[0] for t in tiles) + 1; Y0 = min(t[1] for t in tiles); Y1 = max(t[1] for t in tiles) + 1
    px = np.arange(X0 * T, X1 * T) + .5; py = np.arange(Y0 * T, Y1 * T) + .5
    lon, _ = lonlat(px, py[0], z); _, lat = lonlat(px[0], py, z)
    a, ax, ay, st = region(lon[0], lat[-1], lon[-1], lat[0], 360 / world(z))
    if not a.any(): return [(z, *t, 0) for t in tiles]
    mx, my = np.meshgrid(((lon - ax) / st - .5).astype('f4'), ((ay - lat) / st - .5).astype('f4'))
    a = np.stack([cv2.remap(b, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for b in a]); a = np.maximum(a, 0)
    has = cv2.remap((a[1] > 1).astype('f4'), *np.meshgrid(np.arange(a.shape[2], dtype='f4'), np.arange(a.shape[1], dtype='f4')), cv2.INTER_NEAREST) > 0
    g, n = a[1], a[3]; ndwi = (g - n) / np.maximum(g + n, 1); wat = np.clip((ndwi - .0) / .18, 0, 1) * np.clip((1500 - n) / 500, 0, 1)
    small = np.zeros_like(has)
    if not has.all():   # holes of the composite (very bright roofs masked as cloud): filled from their surroundings, and they count as land
        nl, lab, stt, _ = cv2.connectedComponentsWithStats((~has).astype('u1'))
        small = (stt[:, 4] < (6000 if z >= 13 else 500))[lab] & ~has
        if small.any():
            grow = cv2.dilate(small.astype('u1'), np.ones((5, 5), 'u1')) > 0; ok = has & ~grow; acc = np.zeros_like(a); ww = np.zeros(has.shape, 'f4')
            for sg in (3, 9, 27):
                w = cv2.GaussianBlur((ok & (wat < .5)).astype('f4'), (0, 0), sg) + 1e-5; k = np.clip(w * 20, 0, 1) * (1 - ww)
                acc += np.stack([cv2.GaussianBlur(b * (ok & (wat < .5)), (0, 0), sg) / w for b in a]) * k; ww += k
            f = grow & (ww > .5); a = np.where(f, acc / np.maximum(ww, 1e-3), a); wat = np.where(f & small, 0, wat); small &= f
    has = has | small
    rgb = colour(a, wat).astype('f4')
    if z >= 13:   # a light unsharp mask: the composite is a median of many passes and slightly soft
        rgb += .55 * (rgb - np.stack([cv2.GaussianBlur(c, (0, 0), 1.6) for c in rgb]))
    al = np.where(has, 255 - 127 * wat, 128); img = np.clip(np.concatenate([rgb, al[None]]), 0, 255).astype('u1').transpose(1, 2, 0)
    res = []
    for x, y in tiles:
        s = (slice((y - Y0) * T, (y - Y0 + 1) * T), slice((x - X0) * T, (x - X0 + 1) * T))
        if not has[s].any() or (wat[s] > .5).mean() > .9985: res.append((z, x, y, 0)); continue
        p = os.path.join(ROOT, str(z), f'{x}_{y}.avif'); im = Image.fromarray(img[s], 'RGBA')
        im.save(p + '.tmp', 'AVIF', quality=QUAL[z], speed=6, subsampling='4:2:0', max_threads=1); os.replace(p + '.tmp', p); res.append((z, x, y, os.path.getsize(p)))
    return res

def index():
    """index.json: per zoom, rows of [y, x0, x1, x0, x1, ...] runs of present tiles"""
    out = {}
    for z in sorted(d for d in os.listdir(ROOT) if d.isdigit()):
        rows = {}
        for f in os.listdir(os.path.join(ROOT, z)):
            if f.endswith('.avif'): x, y = map(int, f[:-5].split('_')); rows.setdefault(y, []).append(x)
        R = []
        for y in sorted(rows):
            r = [y]
            for x in sorted(rows[y]):
                if len(r) > 1 and r[-1] == x - 1: r[-1] = x
                else: r += [x, x]
            R.append(r)
        out[z] = R; print('z' + z, sum(map(len, rows.values())), 'tiles')
    json.dump(out, open(os.path.join(ROOT, 'index.json'), 'w'), separators=(',', ':'))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--list'); ap.add_argument('--bbox', nargs=4, type=float, metavar=('S', 'W', 'N', 'E')); ap.add_argument('--z', type=int, default=14)
    ap.add_argument('--index', action='store_true'); ap.add_argument('--jobs', type=int, default=os.cpu_count() or 4); ap.add_argument('--limit', type=float, default=0, help='stop after this many MB'); o = ap.parse_args()
    want = {}
    if o.list: want = {int(z): [tuple(t) for t in v] for z, v in json.load(open(o.list)).items()}
    if o.bbox:
        s, w, n, e = o.bbox; W = world(o.z); fx = lambda v: int((v + 180) / 360 * W // T); fy = lambda v: int((.5 - math.asinh(math.tan(math.radians(v))) / (2 * math.pi)) * W // T)
        want[o.z] = [(x, y) for y in range(fy(n), fy(s) + 1) for x in range(fx(w), fx(e) + 1)]
    os.makedirs(ROOT, exist_ok=True); sk = os.path.join(ROOT, '.skip'); skip = set(open(sk).read().split()) if os.path.exists(sk) else set(); jobs = []
    for z, ts in want.items():
        os.makedirs(os.path.join(ROOT, str(z)), exist_ok=True); g = {}
        for t in ts:
            if f'{z}/{t[0]}_{t[1]}' in skip or os.path.exists(os.path.join(ROOT, str(z), f'{t[0]}_{t[1]}.avif')): continue
            g.setdefault((t[0] // 4, t[1] // 4), []).append(t)
        jobs += [(z, v) for v in g.values()]
    t0 = time.time(); tot = cnt = bad = 0; print(len(jobs), 'groups to build', flush=True)
    if jobs:
        with ProcessPoolExecutor(o.jobs) as ex, open(sk, 'a') as S:
            fs = [ex.submit(block, j) for j in jobs]
            for i, f in enumerate(as_completed(fs)):
                try:
                    for z, x, y, b in f.result():
                        tot += b; cnt += b > 0
                        if not b: S.write(f'{z}/{x}_{y}\n')
                except Exception as e: bad += 1; print('failed group:', repr(e)[:160], flush=True)
                if i % 20 == 0: S.flush(); print(f'{i + 1}/{len(jobs)} groups, {cnt} tiles, {tot / 1e6:.0f} MB, {time.time() - t0:.0f} s', flush=True)
                if o.limit and tot > o.limit * 1e6: [q.cancel() for q in fs]; print('size limit reached'); break
        print(f'done: {cnt} tiles, {tot / 1e6:.0f} MB, {bad} failed groups (run again to retry)')
    index()
