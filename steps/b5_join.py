"""Join canary-matched words of the cuBLAS CUTLASS kernel with DWARF Params fields of our -G rebuild.
Checks the operand-swap rule: cuBLAS (A, lda, m) <-> CUTLASS (B side, problem_size[1]); (B, ldb, n) <-> (A side, [0]).
usage: b5_join.py gt.tsv words_fp16.txt [gap_at gap_bytes]   (cuBLAS offset >= gap_at maps to ours + gap_bytes)"""
import re, sys
GAP_AT, GAP = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (1 << 30, 0)
gt = []
for r in open(sys.argv[1]):
    off, sz, ty, path, cls = r.rstrip('\n').split('\t')
    gt.append((int(off, 16), int(sz), ty, path))
def field(o):
    for off, sz, ty, path in gt:
        if off <= o < off + sz: return off, path
    return None, 'PADDING'
def short(p):  # drop mangled base-class hops, keep readable member path
    return '.'.join(x for x in p.split('.') if not x.startswith('__b_'))
RULE = {'n': ('problem_size', '[0]'), 'm': ('problem_size', '[1]'), 'k': ('problem_size', '[2]'),
        'B': ('_A',), 'ldb': ('_A',), 'A': ('_B',), 'lda': ('_B',),
        'C': ('_C', '_D'), 'ldc': ('_C', '_D'), 'alpha': ('alpha',), 'beta': ('beta',)}
ok = tot = 0; rows = []
for line in open(sys.argv[2]):
    m = re.match(r'\s*w\+(\d+)\s+int=\S+\s+float=\S+\s+(.*)$', line)
    if not m or m.group(2).strip() == '-': continue
    o, api = int(m.group(1)), m.group(2).strip()
    base = re.split(r'[\s*+]', api)[0]
    start, path = field(o + GAP if o >= GAP_AT else o); sp = short(path)
    want = RULE.get(base, ())
    good = bool(want) and (all(w in sp for w in want) if base in 'nmk' else any(w in sp for w in want))
    tot += 1; ok += good
    rows.append(f'+{o:<4} {api:<34} {sp[-60:]:<60} {"OK" if good else "NO"}')
print('\n'.join(rows))
print(f'swap_rule_consistent={ok}/{tot}  padding_hits={sum("PADDING" in r for r in rows)}')
