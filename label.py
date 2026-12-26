"""Rule-based baseline: label each params offset in -O3 SASS as pointer/stride/dim/scalar from its uses.
usage: label.py k_O3.sass gt_params.tsv [--table]"""
import re, sys, collections
BASE = 0x160                                   # sm_86 kernel params start at c[0x0][0x160]
uses = collections.defaultdict(set); live = {}       # live: register -> param offset it holds
for line in open(sys.argv[1]):
    m = re.search(r'\*/\s+(@!?U?P\w+\s+)?([A-Z][A-Z0-9.]*)\s+([^;]*)', line)
    if not m: continue
    op, args = m.group(2), m.group(3)
    regs = re.findall(r'\bU?R\d+\b', args)
    for r in set(regs[1:]):                           # one-hop: uses of a register loaded from params
        if r in live: uses[live[r]].add(op)
    if regs: live.pop(regs[0], None)
    for o in re.findall(r'c\[0x0\]\[0x([0-9a-f]+)\]', args):
        o = int(o, 16) - BASE
        if not 0 <= o < 0x170: continue
        uses[o].add(op)
        if regs and op.split('.')[0] in ('MOV', 'ULDC', 'IMAD'):
            live[regs[0]] = o
            if '.64' in op: live[re.sub(r'\d+', lambda d: str(int(d.group()) + 1), regs[0])] = o + 4
def label(o, ops):
    hi = o - 4 in uses and o % 8 == 4                 # upper half of a 64-bit value
    s = ' '.join(ops | uses.get(o - 4 if hi else o + 4, set()))
    if re.search(r'\bF(MUL|FMA|ADD|SETP)', s): return 'scalar'
    if re.search(r'LDG|STG|ISETP\.NE\.U32', s): return 'pointer'   # dereferenced or null-checked
    if re.search(r'ISETP|IMNMX|I2F|IABS|USEL', s) and not re.search(r'WIDE', s): return 'dim'
    if re.search(r'IMAD|LEA|SHF|IADD3', s): return 'stride'
    return 'dim'
gt = {}
for r in open(sys.argv[2]):
    off, sz, ty, path, cls = r.rstrip('\n').split('\t')
    gt[int(off, 16)] = (int(sz), cls, path.split('.')[-1] if '[' not in path.split('.')[-1] else '.'.join(path.split('.')[-3::2]))
def field(o):                                   # (field start, class, name) containing offset o
    for s in sorted(gt, reverse=True):
        if s <= o < s + gt[s][0]: return s, gt[s][1], gt[s][2]
    return None, 'pad', '-'
hit = tot = 0; seen = set()
for o in sorted(uses):
    s, cls, nm = field(o)
    if s is None or s in seen: continue
    seen.add(s); p = label(s, uses.get(s, set()) | uses.get(s + 4, set())); tot += 1; hit += p == cls
    if '--table' in sys.argv: print(f'0x{o:03x}\t0x{s:03x}\t{nm[:24]}\t{cls}\t{p}\t{" ".join(sorted(uses[o]))[:60]}')
print(f'fields_read={tot}/{len(gt)} offsets_read={len(uses)} pad_reads={sum(field(o)[0] is None for o in uses)} accuracy={hit}/{tot}={hit/tot:.2f}')
majority = collections.Counter(gt[s][1] for s in seen).most_common(1)[0]
print(f'majority_baseline={majority[0]} {majority[1]}/{tot}={majority[1]/tot:.2f}')
