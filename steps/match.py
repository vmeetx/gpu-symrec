"""Match captured kernel-argument bytes to cuBLAS API argument names using the canary values in the dump.
usage: match.py dump.tsv [--words]     prints one block per launch + a per-launch score line"""
import struct, sys
API_INT, API_F, bufs, kernels, cur = {}, {}, {}, [], None
for line in open(sys.argv[1]):
    f = line.rstrip('\n').split('\t')
    if f[0] == 'V': API_INT[f[1]] = int(f[2])
    elif f[0] == 'F': API_F[f[1]] = float(f[2])
    elif f[0] == 'M' and f[2].startswith('0x'): bufs[f[1]] = (int(f[2], 16), int(f[3]))
    elif f[0] == 'K': cur = dict(phase=f[1], name=f[2], params=[]); kernels.append(cur)
    elif f[0] == 'P': cur['params'].append((int(f[1]), int(f[2]), int(f[3]), bytes.fromhex(f[4]) if len(f) > 4 else b''))
derived = {}                                              # simple derivations: element size x tile multiples, products
for a, v in API_INT.items():
    for mul in (2, 4, 8, 16, 32, 64, 128): derived.setdefault(v * mul, f'{a}*{mul}')
    derived.setdefault(v - 1, f'{a}-1')
for a, b in (('m', 'n'), ('lda', 'k'), ('ldb', 'n'), ('ldc', 'n')):
    if a in API_INT and b in API_INT: derived.setdefault(API_INT[a] * API_INT[b], f'{a}*{b}')
def name4(b):
    i, fl = struct.unpack('<i', b)[0], struct.unpack('<f', b)[0]
    for a, v in API_INT.items():
        if i == v: return a
    for a, v in API_F.items():
        if fl == v: return a
    if i in derived and i > 16: return derived[i] + ' [derived]'
def name8(b):
    q = struct.unpack('<Q', b)[0]
    for a, (base, sz) in bufs.items():
        if base <= q < base + sz: return a if q == base else f'{a}+{q - base:#x}'
    if q < 2**31 and (q in API_INT.values() or q in derived): return name4(b[:4]) + ' (as 64-bit)'
API_NAMES = set(API_INT) | set(API_F) | {'A', 'B', 'C'}
for K in kernels:
    if K['phase'] in ('init', 'lt_setup'): continue
    tot = sum(p[2] for p in K['params'])
    print(f"## {K['phase']}: {K['name'][:120]}  nparams={len(K['params'])} bytes={tot}")
    names, nderiv, words = set(), 0, 0
    for idx, off, sz, b in K['params']:
        if not b: print(f'  p{idx} off={off} size={sz}: <no bytes captured>'); continue
        found = []
        for o in range(0, sz - 3, 4):                          # scan every aligned word (flat arg or struct)
            words += 1
            n8 = name8(b[o:o + 8]) if o + 8 <= sz and o % 8 == 0 else None
            n4 = name4(b[o:o + 4])
            hit = n8 or n4
            if hit:
                found.append(f'+{o}:{hit}')
                base = hit.split(' ')[0].split('+')[0]
                if '[derived]' in hit: nderiv += 1
                elif base in API_NAMES or base in ('D', 'workspace'): names.add(base)
        if '--words' in sys.argv:
            for o in range(0, sz - 3, 4):
                hit = [x for x in found if x.startswith(f'+{o}:')]
                i, fl = struct.unpack('<i', b[o:o + 4])[0], struct.unpack('<f', b[o:o + 4])[0]
                print(f'    w+{o:<3} int={i:<12} float={fl:<12.6g} {hit[0].split(":", 1)[1] if hit else "-"}')
        val = b.hex() if sz <= 8 else f'{b[:16].hex()}...'
        print(f'  p{idx} off={off} size={sz} val={val} -> {", ".join(found) if found else "UNMATCHED"}')
    api_hit = names & API_NAMES
    print(f"  SCORE {K['phase']} api_verbatim={len(api_hit)}/{len(API_NAMES)} missing={sorted(API_NAMES - api_hit)} "
          f"extra={sorted(names - API_NAMES)} derived_words={nderiv} scanned_words={words}")
