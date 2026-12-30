#!/usr/bin/env python3
"""Writes the default list of HD tiles: full detail (z14, ~7 m) around every airport, mission and discovery flight; z12 (~29 m) over all of
Spain and Portugal and widely around the world's airports.   python3 tools/hd_tiles_list.py sites.json tiles.json"""
import json, math, sys
T = 512; W = lambda z: T * 2 ** (z - 1)
def px(la, lo, z): s = math.sin(math.radians(la)); return (lo + 180) / 360 * W(z), (.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * W(z)
S = json.load(open(sys.argv[1])); out = {14: set(), 12: set(), 10: set()}
def disc(z, la, lo, km):
    x, y = px(la, lo, z); r = km * 1000 / (40075016 * math.cos(math.radians(la)) / W(z))
    for ty in range(int((y - r) // T), int((y + r) // T) + 1):
        for tx in range(int((x - r) // T), int((x + r) // T) + 1):
            dx = max(tx * T - x, 0, x - tx * T - T); dy = max(ty * T - y, 0, y - ty * T - T)
            if dx * dx + dy * dy <= r * r: out[z].add((tx, ty))
def go(la, lo, h, m): return la + math.cos(math.radians(h)) * m / 110900, lo + math.sin(math.radians(h)) * m / (111320 * math.cos(math.radians(la)))
for a in S['apt']: disc(14, a['lat'], a['lon'], 12); disc(12, a['lat'], a['lon'], 60); disc(10, a['lat'], a['lon'], 130)
for p in S['pts']:
    la, lo = p['p']; disc(12, la, lo, 60); fast = (p.get('alt') or 0) > 7000
    if fast: continue
    disc(14, la, lo, 9)
    if p.get('ll'): [disc(14, q[0], q[1], 7) for q in p['ll']]
    if p.get('c'): disc(14, *p['c']['c'], 11)
    if p.get('path'):
        h = p.get('hdg') or 180; q = (la, lo)
        for d, t, _ in p['path']: h += t; q = go(*q, h, d); disc(14, *q, 7)
    elif p.get('hdg') is not None:
        for k in range(1, 5): disc(14, *go(la, lo, p['hdg'], k * 5500), 8)
for s, w, n, e in [(35.9, -9.6, 43.9, 3.4), (38.6, 1.1, 40.2, 4.4), (27.5, -18.3, 29.5, -13.3)]:
    for z in (10, 12):
        x0, y0 = px(n, w, z); x1, y1 = px(s, e, z)
        out[z] |= {(x, y) for x in range(int(x0 // T), int(x1 // T) + 1) for y in range(int(y0 // T), int(y1 // T) + 1)}
# mountains and islands worth flying low over
for la, lo, km in [(42.63, .35, 26), (42.6, .95, 26), (43.19, -4.85, 20), (37.06, -3.25, 22), (40.82, -3.95, 24), (39.82, 2.8, 28), (28.27, -16.6, 34), (41.6, 1.82, 10), (36.75, -5.35, 14), (43.32, -2.0, 14)]: disc(14, la, lo, km)
print({z: len(v) for z, v in out.items()})
json.dump({str(z): sorted(v) for z, v in out.items()}, open(sys.argv[2], 'w'))
