"""Classify the 90 words of the cuBLAS CUTLASS Params across fp16 shapes.
usage: b7_cov.py gt.tsv dump1 words1 dump2 words2 ...   (gt = DWARF leaves of the 360-B rebuild)"""
import re, struct, sys
gt = [(int(r.split('\t')[0], 16), int(r.split('\t')[1]), '.'.join(x for x in r.split('\t')[3].split('.') if not x.startswith('__b_')))
      for r in open(sys.argv[1])]
def name(o):
    for off, sz, p in gt:
        if off <= o < off + sz: return p
    return 'PADDING'
shapes, matched, kern = [], set(), set()
for d, w in zip(sys.argv[2::2], sys.argv[3::2]):
    raw = b''
    for l in open(d):
        f = l.rstrip('\n').split('\t')
        if f[0] == 'K': kern.add(f[2])
        if f[0] == 'P' and not raw: raw = bytes.fromhex(f[4].replace(' ', ''))
    shapes.append(raw)
    for l in open(w):
        m = re.match(r'\s*w\+(\d+)\s+int=\S+\s+float=\S+\s+(.*)$', l)
        if m and m.group(2).strip() != '-':
            o = int(m.group(1)); matched.add(o)
            if '64-bit' in m.group(2): matched.add(o + 4)
print(f'kernels across shapes: {len(kern)}  sizes: {[len(s) for s in shapes]}')
cls = {}
for o in range(0, len(shapes[0]), 4):
    v = [struct.unpack_from('<I', s, o)[0] for s in shapes]
    c = 'canary' if o in matched else 'zero' if not any(v) else 'constant' if len(set(v)) == 1 else 'derived'
    cls.setdefault(c, []).append(o)
    shown = ['REDACTED(uninitialised host bytes)'] if name(o) == 'PADDING' else [hex(x) for x in v]
    if c in ('constant', 'derived'): print(f'  +{o:<4} {c:<8} {name(o)[-48:]:<48} {shown}')
print('COUNTS ' + '  '.join(f'{k}={len(v)}' for k, v in sorted(cls.items())) + f'  total={sum(map(len, cls.values()))}')
