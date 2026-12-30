#!/usr/bin/env python3
"""Writes the fingerprints of the inline scripts of index.html into its security policy (Content-Security-Policy).
Run it after every change to index.html:   python3 tools/csp.py          (--check only looks, exit code 1 if they are out of date;
another file can be given as an argument)"""
import base64, hashlib, os, re, sys

P = next((a for a in sys.argv[1:] if not a.startswith('-')), os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'index.html'))


def stamp(html):
    """html with the right fingerprints"""
    head = re.compile(r"(<meta http-equiv=\"Content-Security-Policy\" content=\"[^\"]*?script-src 'self')((?: 'sha256-[^']*')*)")
    body = html[head.search(html).end():]
    codes = re.findall(r'^<script(?: type="(?:importmap|module)")?>(.*?)</script>', body, re.S | re.M)
    if len(codes) != 2: raise SystemExit(f'expected 2 inline scripts, found {len(codes)}')
    h = ''.join(" 'sha256-%s'" % base64.b64encode(hashlib.sha256(c.replace('\r\n', '\n').encode()).digest()).decode() for c in codes)
    return head.sub(lambda m: m.group(1) + h, html, count=1)


if __name__ == '__main__':
    with open(P, encoding='utf-8', newline='') as f: old = f.read()
    new = stamp(old)
    if '--check' in sys.argv: sys.exit(print('out of date: run python3 tools/csp.py') or 1 if new != old else print('ok'))
    if new != old:
        with open(P, 'w', encoding='utf-8', newline='') as f: f.write(new)
    print('policy updated' if new != old else 'policy already right')
