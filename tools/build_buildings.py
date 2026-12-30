#!/usr/bin/env python3
"""AeroHorizon 2026 - real buildings.

Writes terrain/bld/<x>_<y>.bin.gz (one file per z14 tile of the HD ground that exists) from the Overture Maps buildings (OpenStreetMap,
Microsoft and Google footprints; ODbL). Run after build_hd_sat.py: the roof colours come from its tiles.

  pip install pyarrow shapely numpy pillow pillow-avif-plugin
  python3 tools/build_buildings.py [--release 2026-12-16.0] [--jobs 4]

Header: u32 boxes, u32 bytes of outlines. Boxes, 10 bytes each, stored by columns, largest first: x u16, z u16 (position in the tile),
roof colour u16 (RGB565, sRGB), w u8, d u8, h u8 (metres = (v / 255)^2 * 300), rotation u8 (0..pi). Then the large or irregular buildings
with their real outline, as varints: rings, height (dm), colour, and per ring points n, zz(dx), zz(dy) ... in 1/16384 of the tile."""
import argparse, gzip, json, math, os, sys, time, warnings
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'terrain'); HD = os.path.join(R, 'hd', '14'); OUT = os.path.join(R, 'bld')
N = 8192; MAXT = 9000
_fs = None
def FS():
    global _fs
    if _fs is None:
        import pyarrow.fs as fs
        kw = {}
        if os.environ.get('HTTPS_PROXY'): kw['proxy_options'] = os.environ['HTTPS_PROXY']
        ca = os.environ.get('SSL_CERT_FILE') or os.environ.get('REQUESTS_CA_BUNDLE')
        if ca: kw['tls_ca_file_path'] = ca
        _fs = fs.S3FileSystem(anonymous=True, region='us-west-2', **kw)
    return _fs
def footer(path):
    import pyarrow.parquet as pq
    for i in range(4):
        try: m = pq.ParquetFile(path, filesystem=FS()).metadata; break
        except Exception:
            if i == 3: raise
            time.sleep(2)
    out = []
    for g in range(m.num_row_groups):
        rg = m.row_group(g); b = {}
        for c in range(rg.num_columns):
            q = rg.column(c)
            if q.path_in_schema.startswith('bbox.'): b[q.path_in_schema[5:]] = q.statistics
        out.append([path, g, b['xmin'].min, b['ymin'].min, b['xmax'].max, b['ymax'].max])
    return out
def tx(lon): return (lon + 180) / 360 * N
def ty(lat): s = np.sin(np.radians(lat)); return (.5 - np.log((1 + s) / (1 - s)) / (4 * np.pi)) * N
_pf = {}
def group(job):
    """one row group: the wanted buildings as rows [tile x, tile y, fx, fy, w, d, h, rot, area]"""
    import pyarrow.parquet as pq, shapely
    path, g, tiles = job; tiles = set(map(tuple, tiles))
    for i in range(5):
        try:
            if path not in _pf: _pf.clear(); _pf[path] = pq.ParquetFile(path, filesystem=FS())
            t = _pf[path].read_row_group(g, columns=['bbox', 'geometry', 'height', 'num_floors', 'is_underground']); break
        except Exception:
            _pf.clear()
            if i == 4: raise
            time.sleep(2 + i * 2)
    b = t.column('bbox').combine_chunks(); f = lambda n: b.field(n).to_numpy(zero_copy_only=False).astype('f8')
    lon = (f('xmin') + f('xmax')) / 2; lat = (f('ymin') + f('ymax')) / 2; X = np.floor(tx(lon)).astype(int); Y = np.floor(ty(lat)).astype(int)
    keep = np.fromiter(((x, y) in tiles for x, y in zip(X, Y)), bool, len(X))
    ug = t.column('is_underground').to_pandas().fillna(False).to_numpy(bool) if 'is_underground' in t.column_names else np.zeros(len(X), bool)
    keep &= ~ug
    if not keep.any(): return np.zeros((0, 10), 'f4'), []
    ix = np.nonzero(keep)[0]; geo = shapely.from_wkb(np.array(t.column('geometry').take(ix).to_pylist(), object)); la, lo = lat[ix], lon[ix]; kx = 111320 * np.cos(np.radians(la)); ky = 110900.
    h = t.column('height').take(ix).to_pandas().to_numpy('f8'); nf = t.column('num_floors').take(ix).to_pandas().to_numpy('f8'); h = np.where(np.isfinite(h) & (h > 1), h, np.where(np.isfinite(nf) & (nf > 0), nf * 3.2 + 1, 0))
    co, id_ = shapely.get_coordinates(geo, return_index=True); co = np.stack([(co[:, 0] - lo[id_]) * kx[id_], (la[id_] - co[:, 1]) * ky], 1); geo = shapely.set_coordinates(geo, co)   # metres, z south
    ar = shapely.area(geo); env = shapely.oriented_envelope(geo); ok = (shapely.get_type_id(env) == 3) & (ar > 14)
    if not ok.any(): return np.zeros((0, 10), 'f4'), []
    env, ar, h, la, lo, ix, kx, geo = env[ok], ar[ok], h[ok], la[ok], lo[ok], ix[ok], kx[ok], geo[ok]
    p = shapely.get_coordinates(env).reshape(-1, 5, 2)[:, :4]; c = p.mean(1); e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 1]; w, d = np.hypot(*e1.T), np.hypot(*e2.T)
    pol = (np.maximum(w, d) > 95) | (ar > 2600) | (ar > 230) & (ar / np.maximum(w * d, 1) < .74); pid = np.full(len(ar), -1.0); P = []
    k = np.sqrt(np.clip(ar / np.maximum(w * d, 1), .25, 1)); k = np.where(k > .92, 1, k); w, d = w * k, d * k   # L and U shaped plans: a box of the same floor area
    rot = np.mod(-np.arctan2(e1[:, 1], e1[:, 0]), np.pi); lo2 = lo + c[:, 0] / kx; la2 = la - c[:, 1] / ky; fx, fy = tx(lo2), ty(la2); X, Y = np.floor(tx(lo)), np.floor(ty(la))
    for i in np.nonzero(pol)[0]:   # outline in 1/16384 of the tile
        g = shapely.simplify(geo[i], 1.3); parts = [q for q in shapely.get_parts(g) if q.geom_type == 'Polygon' and q.area > 60]
        if not parts: continue
        rings = []
        for q in parts: rings.append([q.exterior] + [v for v in q.interiors if abs(shapely.Polygon(v).area) > 70])
        out = []
        for rr in rings:
            R2 = []
            for v in rr:
                c2 = shapely.get_coordinates(v)[:-1]; u = np.stack([(tx(lo[i] + c2[:, 0] / kx[i]) - X[i]) * 16384, (ty(la[i] - c2[:, 1] / ky) - Y[i]) * 16384], 1); R2.append(np.round(u).astype('i4').tolist())
            out.append(R2)
        pid[i] = len(P); P.append(out)
    return np.stack([X, Y, np.clip(fx - X, 0, .99999), np.clip(fy - Y, 0, .99999), w, d, h, rot, ar, pid], 1).astype('f4'), P
def vint(o, v):
    while v > 127: o.append(v & 127 | 128); v >>= 7
    o.append(v)
def write(X, Y, a, P):
    from PIL import Image
    try: import pillow_avif  # noqa
    except ImportError: pass
    a = a[np.argsort(-a[:, 8] * np.maximum(a[:, 6], 5) ** .5)]
    # heights nobody mapped: from the density of the neighbourhood (built share of a ~230 m cell), a known local median, and the size of the plan
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (Y + .5) / N)))); S = 40075016 * math.cos(math.radians(lat)) / N; G = 16; cx = (a[:, 2] * G).astype(int); cy = (a[:, 3] * G).astype(int)
    den = np.zeros((G, G)); np.add.at(den, (cy, cx), a[:, 8]); den /= (S / G) ** 2; dn = den[cy, cx]; no = a[:, 6] <= 0; rnd = np.random.default_rng(X * 9176 + Y).random(len(a))
    if no.any():
        med = np.zeros((G, G))
        for q in set(zip(cy[~no], cx[~no])): v = a[(cy == q[0]) & (cx == q[1]) & ~no, 6]; med[q] = np.median(v) if len(v) > 5 else 0
        m = med[cy, cx]; est = np.where(a[:, 8] > 6000, 10 + 6 * rnd, np.where(a[:, 8] > 1200, 7 + 4 * rnd, np.where(dn > .42, 13 + 9 * rnd, np.where(dn > .28, 8 + 8 * rnd, np.where(a[:, 8] < 60, 3.2 + rnd, 4.5 + 3.5 * rnd)))))
        a[:, 6] = np.where(no, np.where((m > 0) & (a[:, 8] > 60) & (a[:, 8] < 1200), m * (.8 + .4 * rnd), est), a[:, 6])
    im = np.asarray(Image.open(os.path.join(HD, f'{X}_{Y}.avif')).convert('RGB')); px = im[np.clip((a[:, 3] * 512).astype(int), 0, 511), np.clip((a[:, 2] * 512).astype(int), 0, 511)].astype('u2'); rgb565 = lambda px: (px[:, 0] >> 3) << 11 | (px[:, 1] >> 2) << 5 | px[:, 2] >> 3
    poly = bytearray(); np_ = 0
    for i in np.nonzero(a[:, 9] >= 0)[0]:
        for rr in P[int(a[i, 9])]:
            u = np.array(rr[0]); c = np.clip(np.concatenate([u.mean(0)[None], u * .5 + u.mean(0) * .5]) / 32, 0, 511).astype(int); cl = np.median(im[c[:, 1], c[:, 0]], 0).astype('u2')[None]
            vint(poly, len(rr)); vint(poly, int(min(a[i, 6], 300) * 10)); vint(poly, int(rgb565(cl)[0])); np_ += 1
            for g in rr:
                vint(poly, len(g)); x0 = y0 = 0
                for x, y in g: dx, dy = x - x0, y - y0; vint(poly, (dx << 1) ^ (dx >> 31)); vint(poly, (dy << 1) ^ (dy >> 31)); x0, y0 = x, y
    b = a[:, 9] < 0; a, px = a[b][:MAXT], px[b][:MAXT]
    q = lambda v, m=300: np.clip(np.round(np.sqrt(np.clip(v, 0, m) / 300) * 255), 1, 255).astype('u1')
    x16, z16 = (a[:, 2] * 65536).astype('<u2'), (a[:, 3] * 65536).astype('<u2'); col = rgb565(px).astype('<u2')
    raw = np.array([len(a), len(poly)], '<u4').tobytes() + b''.join(v.tobytes() for v in (x16, z16, col, q(a[:, 4]), q(a[:, 5]), q(a[:, 6]), (a[:, 7] / np.pi * 255.99).astype('u1'))) + bytes(poly)
    p = os.path.join(OUT, f'{X}_{Y}.bin.gz'); open(p, 'wb').write(gzip.compress(raw, 9, mtime=0)); return len(a) + np_, os.path.getsize(p)
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--release', default='2026-12-16.0'); ap.add_argument('--jobs', type=int, default=os.cpu_count() or 4); ap.add_argument('--cache', default=os.path.join(OUT, '.footers.json')); ap.add_argument('--near', nargs=3, type=float, help='lat lon tiles: only this area'); o = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); done = os.path.join(OUT, '.done'); D = set(open(done).read().split()) if os.path.exists(done) else set()
    want = [tuple(map(int, f[:-5].split('_'))) for f in os.listdir(HD) if f.endswith('.avif')]; want = [t for t in want if f'{t[0]}_{t[1]}' not in D]
    if o.near: a, b = tx(o.near[1]), ty(o.near[0]); want = [t for t in want if abs(t[0] + .5 - a) < o.near[2] and abs(t[1] + .5 - b) < o.near[2]]
    if os.path.exists(o.cache): F = json.load(open(o.cache))
    else:
        import pyarrow.fs as fs
        L = [f.path for f in FS().get_file_info(fs.FileSelector(f'overturemaps-us-west-2/release/{o.release}/theme=buildings/type=building/'))]
        with ThreadPoolExecutor(24) as ex: F = [r for q in ex.map(footer, L) for r in q]
        json.dump(F, open(o.cache, 'w'))
    print(len(F), 'row groups,', len(want), 'tiles,', round(time.time() - t0), 's', flush=True)
    # tiles in batches of neighbours, so that memory stays small and finished work is kept
    bat = {}
    for t in want: bat.setdefault((t[0] // 16, t[1] // 16), []).append(t)
    B = np.array([r[2:] for r in F]); n = by = 0
    with ProcessPoolExecutor(o.jobs) as ex:
        for bi, ts in enumerate(sorted(bat.values(), key=lambda v: (v[0][1], v[0][0]))):
            T = np.array(ts); hit = {}
            x0, x1, y0, y1 = tx(B[:, 0]), tx(B[:, 2]), ty(B[:, 3]), ty(B[:, 1])
            for i in np.nonzero((x1 > T[:, 0].min()) & (x0 < T[:, 0].max() + 1) & (y1 > T[:, 1].min()) & (y0 < T[:, 1].max() + 1))[0]:
                s = T[(T[:, 0] + 1 > x0[i]) & (T[:, 0] < x1[i]) & (T[:, 1] + 1 > y0[i]) & (T[:, 1] < y1[i])]
                if len(s): hit[i] = s.tolist()
            res, PL = [], []
            for A, P in ex.map(group, [(F[i][0], F[i][1], s) for i, s in sorted(hit.items())]):
                if len(A): A = A.astype('f8'); A[A[:, 9] >= 0, 9] += len(PL); PL += P; res.append(A)
            if res:
                A = np.concatenate(res); key = A[:, 0].astype(int) * N + A[:, 1].astype(int); od = np.argsort(key, kind='stable'); A, key = A[od], key[od]; cut = np.nonzero(np.diff(key))[0] + 1
                args = []
                for q in np.split(A, cut):
                    i = np.nonzero(q[:, 9] >= 0)[0]; pl = [PL[int(k)] for k in q[i, 9]]; q[i, 9] = np.arange(len(i)); args.append((int(q[0, 0]), int(q[0, 1]), q, pl))
                for r in ex.map(write, *zip(*args)): n += r[0]; by += r[1]
            open(done, 'a').write(''.join(f'{x}_{y}\n' for x, y in ts))
            if bi % 5 == 0 or o.near: print(f'{bi + 1}/{len(bat)} areas, {n} buildings, {by / 1e6:.1f} MB, {time.time() - t0:.0f} s', flush=True)
    json.dump({'t': sorted([int(v) for v in f[:-7].split('_')] for f in os.listdir(OUT) if f.endswith('.bin.gz'))}, open(os.path.join(OUT, 'index.json'), 'w'), separators=(',', ':')); print('done')
