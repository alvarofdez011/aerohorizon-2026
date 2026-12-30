#!/usr/bin/env python3
"""AeroHorizon 2026 - real roads, railways, taxiways and aprons.

Writes terrain/road/<x>_<y>.bin.gz for every z14 tile of the HD ground that exists, from the Overture Maps transportation segments and
airport infrastructure (OpenStreetMap; ODbL).   python3 tools/build_roads.py [--release 2026-12-16.0] [--jobs 4]

A file is one stream of varints: for each line [class, points n, zz(x0), zz(y0), zz(dx), zz(dy), ...] in 1/4096 of the tile (~0.9 m), minor
roads first. Classes: 0 track, 1 service, 2 street, 3 tertiary, 4 secondary, 5 primary or link, 6 trunk, 7 motorway, 8 railway, 9 tram,
10 taxiway, 11 taxilane, 12 apron (polygon ring), 13 pedestrian street, 14 airport gate (a single point).
16 + class: a bridge or viaduct of 80 m or more, with a third value per point: height of the deck in decimetres above sea level. Run after
build_dem.py: the decks rest on that relief."""
import argparse, functools, gzip, json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_buildings as B
R = B.R; HD = B.HD; OUT = os.path.join(R, 'road'); N = 8192; U = 4096
RD = {'motorway': 7, 'trunk': 6, 'primary': 5, 'secondary': 4, 'tertiary': 3, 'residential': 2, 'living_street': 2, 'unclassified': 2, 'unknown': 1, 'service': 1, 'track': 0, 'pedestrian': 13}
RL = {'standard_gauge': 8, 'narrow_gauge': 8, 'light_rail': 9, 'tram': 9, 'unknown': 8, 'funicular': 9}
AW = {'taxiway': 10, 'taxilane': 11, 'apron': 12, 'airport_gate': 14}
TOL = {0: 2.0, 1: 1.2, 2: 1.2, 13: 1.4}
_pf = {}
def table(path, g, cols):
    import pyarrow.parquet as pq
    for i in range(5):
        try:
            if path not in _pf: _pf.clear(); _pf[path] = pq.ParquetFile(path, filesystem=B.FS())
            return _pf[path].read_row_group(g, columns=cols)
        except Exception:
            _pf.clear()
            if i == 4: raise
            time.sleep(2 + 2 * i)
def varints(v):
    """unsigned ints -> little-endian base-128 bytes, vectorised"""
    v = v.astype('u4'); n = 1 + (v > 127) + (v > 16383) + (v > 2097151); e = np.cumsum(n); s = e - n; o = np.zeros(int(e[-1]) if len(e) else 0, 'u1')
    for k in range(4):
        m = n > k; o[s[m] + k] = ((v[m] >> (7 * k)) & 127) | np.where(n[m] > k + 1, 128, 0)
    return o.tobytes()
def encode(cls, geoms):
    """lines (or rings) in tile units -> bytes"""
    import shapely
    co, ix = shapely.get_coordinates(geoms, return_index=True); q = np.round(co).astype('i4'); first = np.r_[True, ix[1:] != ix[:-1]]
    keep = first | np.r_[True, (q[1:] != q[:-1]).any(1)]; q, ix, first = q[keep], ix[keep], first[keep]
    n = np.bincount(ix, minlength=len(geoms)); d = q.copy(); d[1:] -= q[:-1]; d[first] = q[first]; zz = (d << 1) ^ (d >> 31)
    out = []; ok = n >= (1 if cls == 14 else 2); st = np.r_[0, np.cumsum(n)[:-1]]
    vals = np.empty(len(q) * 2 + len(geoms) * 2, 'i8'); pos = np.arange(len(q)) * 2 + (ix + 1) * 2; vals[pos] = zz[:, 0]; vals[pos + 1] = zz[:, 1]; h = st * 2 + np.arange(len(geoms)) * 2; vals[h] = cls; vals[h + 1] = n
    good = np.repeat(ok, n * 2 + 2); return varints(vals[good])
def group(job):
    import shapely
    kind, path, g, tiles = job; res = {}
    t = table(path, g, ['bbox', 'geometry', 'subtype', 'class', 'subclass', 'road_flags'] if kind == 'road' else ['bbox', 'geometry', 'subtype', 'class'])
    sub = np.array(t.column('subtype').to_pylist(), object); c = np.array(t.column('class').to_pylist(), object); cls = np.full(len(c), -1)
    if kind == 'road':
        sc = np.array(t.column('subclass').to_pylist(), object)
        for k, v in RD.items(): cls[(sub == 'road') & (c == k)] = v
        for k, v in RL.items(): cls[(sub == 'rail') & (c == k)] = v
        cls[np.isin(sc, ['parking_aisle', 'driveway', 'sidewalk', 'crosswalk'])] = -1; cls[(sc == 'link') & (cls >= 5) & (cls <= 7)] = 5; cls[(sc == 'link') & ((cls == 3) | (cls == 4))] = 3
        fl = t.column('road_flags').to_pylist()
        tun = {}; bri = {}   # parts of a road that run in a tunnel are cut out, long bridges are kept apart
        for i, f in enumerate(fl):
            if not f or cls[i] < 0: continue
            for x in f:
                if x.get('values') and 'is_tunnel' in x['values']:
                    if x.get('between') is None: cls[i] = -1
                    else: tun.setdefault(i, []).append(tuple(x['between']))
                if x.get('values') and 'is_bridge' in x['values'] and 2 <= cls[i] <= 9: bri.setdefault(i, []).append(tuple(x['between']) if x.get('between') is not None else (0.0, 1.0))
    else:
        for k, v in AW.items(): cls[(sub == 'airport') & (c == k)] = v
    b = t.column('bbox').combine_chunks(); f = lambda n: b.field(n).to_numpy(zero_copy_only=False).astype('f8'); x0, x1, y0, y1 = B.tx(f('xmin')), B.tx(f('xmax')), B.ty(f('ymax')), B.ty(f('ymin'))
    T = np.array(tiles); keep = (cls >= 0) & (x1 > T[:, 0].min()) & (x0 < T[:, 0].max() + 1) & (y1 > T[:, 1].min()) & (y0 < T[:, 1].max() + 1)
    ix = np.nonzero(keep)[0]
    if not len(ix): return res
    geo = shapely.from_wkb(np.array(t.column('geometry').take(ix).to_pylist(), object))
    if kind == 'road' and bri:
        from shapely.ops import substring
        for q, i in enumerate(ix):
            if int(i) in bri and cls[i] >= 0 and shapely.get_type_id(geo[q]) == 1:
                c = shapely.get_coordinates(geo[q]); L = np.hypot(np.diff(c[:, 0]) * 111320 * math.cos(math.radians(c[0, 1])), np.diff(c[:, 1]) * 110900).sum()
                for u, v in bri[int(i)]:
                    if (v - u) * L < 2: continue
                    g2 = substring(geo[q], u, v, normalized=True)
                    if g2.geom_type == 'LineString': res.setdefault('bridges', []).append((int(cls[i]), shapely.to_wkb(g2)))
                    if (v - u) * L >= 80: tun.setdefault(int(i), []).append((u, v))   # (its ground copy goes)
    if kind == 'road' and tun:
        from shapely.ops import substring
        for q, i in enumerate(ix):
            if int(i) in tun and shapely.get_type_id(geo[q]) == 1:
                a, parts = 0.0, []
                for u, v in sorted(tun[int(i)]) + [(1.0, 1.0)]:
                    if u - a > .01: parts.append(substring(geo[q], a, u, normalized=True))
                    a = max(a, v)
                parts = [p for p in parts if p.geom_type == 'LineString']; geo[q] = shapely.MultiLineString(parts)
    cls, x0, x1, y0, y1 = cls[ix], x0[ix], x1[ix], y0[ix], y1[ix]
    ty = shapely.get_type_id(geo); m = np.isin(ty, (1, 3, 5, 6)) | (cls == 14) & (ty == 0); geo, cls, x0, x1, y0, y1 = geo[m], cls[m], x0[m], x1[m], y0[m], y1[m]
    if not len(geo): return res
    co, id_ = shapely.get_coordinates(geo, return_index=True); W = np.stack([B.tx(co[:, 0]), B.ty(co[:, 1])], 1)
    for X, Y in tiles:
        i = np.nonzero((x1 > X) & (x0 < X + 1) & (y1 > Y) & (y0 < Y + 1))[0]
        if not len(i): continue
        sel = np.isin(id_, i); gg = shapely.set_coordinates(geo[i].copy(), (W[sel] - [X, Y]) * U); parts = {}
        for k in np.unique(cls[i]):
            a = gg[cls[i] == k]
            if k == 12: a = shapely.make_valid(a)
            else:   # a taxiway mapped as an area keeps its outline as a filled ring
                p = np.isin(shapely.get_type_id(a), (3, 6))
                if p.any(): parts.setdefault(12, []).append(shapely.make_valid(a[p])); a = a[~p]
            if len(a): parts.setdefault(int(k), []).append(a)
        for k, v in parts.items():
            if k == 14:
                a = np.concatenate(v); q = shapely.get_coordinates(a); a = a[(q >= 0).all(1) & (q < U).all(1)]
                if len(a): res.setdefault((X, Y), {}).setdefault(k, []).append(encode(k, a))
                continue
            a = shapely.clip_by_rect(np.concatenate(v), -48, -48, U + 48, U + 48); a = a[~shapely.is_empty(a)]; a = shapely.get_parts(a); ti = shapely.get_type_id(a)
            if k == 12: a = shapely.get_exterior_ring(a[ti == 3])
            else: a = a[ti == 1]
            if not len(a): continue
            a = shapely.simplify(a, TOL.get(k, 1.0), preserve_topology=False); a = a[(~shapely.is_empty(a)) & (shapely.length(a) > (6 if k in (0, 1) else 2))]
            if len(a): res.setdefault((X, Y), {}).setdefault(k, []).append(encode(k, a))
    return res
@functools.lru_cache(400)
def dem(x, y):
    from PIL import Image
    p = os.path.join(R, 'dem', '11', f'{x}_{y}.webp')
    if not os.path.exists(p): return None
    a = np.asarray(Image.open(p).convert('RGB')).astype('i4'); return (a[..., 1] << 8 | a[..., 2]) / 2 - 12000
def ground(lon, lat):
    x, y = B.tx(lon) / 8, B.ty(lat) / 8; o = np.zeros(len(x))
    for i in range(len(x)):
        t = dem(int(x[i]), int(y[i])); o[i] = 0 if t is None else t[min(511, int(y[i] % 1 * 512)), min(511, int(x[i] % 1 * 512))]
    return o
ALLB = []
def bridges(L, want):
    """joins the bridge pieces of an area into whole bridges, gives them a deck height and cuts them into tiles"""
    import shapely
    out = {}; by = {}
    for c, w in L: by.setdefault(c, set()).add(w)
    for c, ws in by.items():
        m = shapely.line_merge(shapely.union_all(shapely.from_wkb(list(ws)))) if len(ws) > 1 else shapely.from_wkb(next(iter(ws)))
        for g in shapely.get_parts(m):
            if g.geom_type != 'LineString': continue
            p = shapely.get_coordinates(g); k = 111320 * math.cos(math.radians(p[0, 1])); d = np.r_[0, np.cumsum(np.hypot(np.diff(p[:, 0]) * k, np.diff(p[:, 1]) * 110900))]; T = d[-1]
            if T < 80: continue
            s = np.unique(np.r_[np.linspace(0, T, max(2, int(T // 30) + 1)), d]); lon, lat = np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1]); gr = np.maximum(ground(lon, lat), 0); h0, h1 = max(gr[0], 1), max(gr[-1], 1); t = s / T; z = h0 + (h1 - h0) * t
            low = gr.min() < 3 and max(h0, h1) < 30; e = np.clip(np.minimum(s, T - s) / 230, 0, 1); z = z + (min(16, T * .035) if low else min(5, T * .02)) * e * e * (3 - 2 * e) + .6; z = np.maximum(z, gr + .8)
            for _ in range(3): z[1:-1] = np.maximum((z[:-2] + z[1:-1] * 2 + z[2:]) / 4, gr[1:-1] + .8)
            X, Y = B.tx(lon), B.ty(lat); ALLB.append(np.round(np.stack([X, Y], 1), 5).tolist()); q = list(zip(np.floor((X[:-1] + X[1:]) / 2).astype(int), np.floor((Y[:-1] + Y[1:]) / 2).astype(int))); a = 0
            for i in range(1, len(q) + 1):   # runs of steps inside one tile
                if i == len(q) or q[i] != q[a]:
                    if q[a] in want:
                        v = np.stack([np.round((X[a:i + 1] - q[a][0]) * U), np.round((Y[a:i + 1] - q[a][1]) * U), np.round(z[a:i + 1] * 10)], 1).astype('i8'); w = v.copy(); w[1:] -= v[:-1]; zz = (w << 1) ^ (w >> 63); ends = (1 if a == 0 else 0) | (2 if i == len(q) else 0)
                        out.setdefault(q[a], []).append(varints(np.r_[16 + c, len(v), ends, zz.ravel()]))
                    a = i
    return out
def footers(o):
    if os.path.exists(o.cache): return json.load(open(o.cache))
    import pyarrow.fs as fs; out = {}
    for kind, th in (('road', 'theme=transportation/type=segment/'), ('aero', 'theme=base/type=infrastructure/')):
        L = [f.path for f in B.FS().get_file_info(fs.FileSelector(f'overturemaps-us-west-2/release/{o.release}/{th}'))]
        with ThreadPoolExecutor(24) as ex: out[kind] = [r for q in ex.map(B.footer, L) for r in q]
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(o.cache, 'w')); return out
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--release', default='2026-12-16.0'); ap.add_argument('--jobs', type=int, default=os.cpu_count() or 4); ap.add_argument('--cache', default=os.path.join(OUT, '.footers.json')); ap.add_argument('--near', nargs=3, type=float); o = ap.parse_args()
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); F = footers(o); done = os.path.join(OUT, '.done'); D = set(open(done).read().split()) if os.path.exists(done) else set()
    want = [tuple(map(int, f[:-5].split('_'))) for f in os.listdir(HD) if f.endswith('.avif')]; want = [t for t in want if f'{t[0]}_{t[1]}' not in D]
    if o.near: a, b = B.tx(o.near[1]), B.ty(o.near[0]); want = [t for t in want if abs(t[0] + .5 - a) < o.near[2] and abs(t[1] + .5 - b) < o.near[2]]
    bat = {}
    for t in want: bat.setdefault((t[0] // 16, t[1] // 16), []).append(t)
    print({k: len(v) for k, v in F.items()}, 'row groups,', len(want), 'tiles,', round(time.time() - t0), 's', flush=True); by = nt = 0; Q = {k: np.array([r[2:] for r in v]) for k, v in F.items()}
    with ProcessPoolExecutor(o.jobs) as ex:
        for bi, ts in enumerate(sorted(bat.values(), key=lambda v: (v[0][1], v[0][0]))):
            T = np.array(ts); jobs = []
            for kind, q in Q.items():
                x0, x1, y0, y1 = B.tx(q[:, 0]), B.tx(q[:, 2]), B.ty(q[:, 3]), B.ty(q[:, 1])
                for i in np.nonzero((x1 > T[:, 0].min()) & (x0 < T[:, 0].max() + 1) & (y1 > T[:, 1].min()) & (y0 < T[:, 1].max() + 1))[0]:
                    s = T[(T[:, 0] + 1 > x0[i]) & (T[:, 0] < x1[i]) & (T[:, 1] + 1 > y0[i]) & (T[:, 1] < y1[i])]
                    if len(s): jobs.append((kind, F[kind][i][0], F[kind][i][1], [tuple(map(int, v)) for v in s]))
            acc = {}; BR = []
            for r in ex.map(group, jobs):
                BR += r.pop('bridges', [])
                for k, v in r.items():
                    for c, l in v.items(): acc.setdefault(k, {}).setdefault(c, []).extend(l)
            for k, l in bridges(BR, set(ts)).items(): acc.setdefault(k, {})[16] = l
            for (X, Y), v in acc.items():
                raw = b''.join(b''.join(v[c]) for c in [14, 12, 0, 1, 13, 9, 8, 11, 10, 2, 3, 4, 5, 6, 7, 16] if c in v); p = os.path.join(OUT, f'{X}_{Y}.bin.gz'); open(p, 'wb').write(gzip.compress(raw, 9, mtime=0)); by += os.path.getsize(p); nt += 1
            open(done, 'a').write(''.join(f'{x}_{y}\n' for x, y in ts))
            if bi % 5 == 0 or o.near: print(f'{bi + 1}/{len(bat)} areas, {nt} tiles, {by / 1e6:.1f} MB, {time.time() - t0:.0f} s', flush=True)
    if ALLB:
        p = os.path.join(OUT, '.bridges.json'); old = json.load(open(p)) if os.path.exists(p) else []; json.dump(old + ALLB, open(p, 'w'))
    json.dump({'t': sorted([int(v) for v in f[:-7].split('_')] for f in os.listdir(OUT) if f.endswith('.bin.gz'))}, open(os.path.join(OUT, 'index.json'), 'w'), separators=(',', ':')); print('done')
