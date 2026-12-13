"""Map one captured parameter struct: offsets of the 11 API canaries + word classes.
usage: map_struct.py dump.tsv [launch_index]
Offsets are relative to the struct start. canary = word holding a verbatim API value (4-byte match, or either half of an
8-byte match); zero; other = everything else (multiples of a canary are counted inside 'other' and reported separately)."""
import struct, sys
I, F, M, L = {}, {}, {}, []
for l in open(sys.argv[1]):
    f = l.rstrip('\n').split('\t')
    if f[0] == 'V': I[f[1]] = int(f[2])
    elif f[0] == 'F': F[f[1]] = float(f[2])
    elif f[0] == 'M': M[f[1]] = int(f[2], 16)
    elif f[0] == 'K': L.append((f[2], []))
    elif f[0] == 'P': L[-1][1].append((int(f[2]), int(f[3]), bytes.fromhex(f[4])))
name, ps = L[int(sys.argv[2]) if len(sys.argv) > 2 else 0]
off, sz, b = max(ps, key=lambda p: p[1])
print(f'kernel {name}\nparam offset={off} size={sz} B = {sz // 4} words, params={len(ps)}')
hits = {k: [] for k in ['A', 'B', 'C', *I, *F]}; cls = {}
w = lambda o: struct.unpack_from('<I', b, o)[0]
for o in range(0, sz - 7, 8):
    q = struct.unpack_from('<Q', b, o)[0]
    for k in 'ABC':
        if q == M[k]: hits[k].append((o, 8)); cls[o] = cls[o + 4] = 'canary'
    for k, v in I.items():
        if q == v: hits[k].append((o, 8)); cls[o] = cls[o + 4] = 'canary'
for o in range(0, sz, 4):
    if o in cls: continue
    for k, v in I.items():
        if w(o) == v: hits[k].append((o, 4)); cls[o] = 'canary'
    for k, v in F.items():
        if struct.unpack_from('<f', b, o)[0] == v: hits[k].append((o, 4)); cls[o] = 'canary'
mult = []
for o in range(0, sz, 4):
    if o in cls: continue
    cls[o] = 'zero' if w(o) == 0 else 'other'
    for k, v in I.items():
        for m in (2, 4, 8, 16, 32, 64, 128):
            if w(o) == v * m: mult.append((o, f'{k}*{m}'))
for k, v in hits.items(): print(f'  {k:<6} n={len(v):<3} ' + ' '.join(f'+{o}' + (f'/{s}B' if s == 8 else '') for o, s in v))
c = {k: sum(x == k for x in cls.values()) for k in ('canary', 'zero', 'other')}
print('COUNTS', c, 'total', sum(c.values()), '| multiples inside other:', len({o for o, _ in mult}), mult[:20])
