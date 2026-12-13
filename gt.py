"""Flatten the CUTLASS kernel Params struct from -G DWARF into leaf fields: offset size type path class."""
import sys, re
from elftools.elf.elffile import ELFFile

def name(d): a = d.attributes.get('DW_AT_name'); return a.value.decode() if a else ''
def ref(d):  return d.get_DIE_from_attribute('DW_AT_type') if 'DW_AT_type' in d.attributes else None
def size(d):
    while d is not None:
        if 'DW_AT_byte_size' in d.attributes: return d.attributes['DW_AT_byte_size'].value
        if d.tag == 'DW_TAG_pointer_type': return 8
        d = ref(d)
    return 0
def loc(c):  # int, or DW_OP_plus_uconst (0x23) + ULEB128
    v = c.attributes['DW_AT_data_member_location'].value
    if isinstance(v, int): return v
    r, s = 0, 0
    for b in v[1:]:
        r |= (b & 0x7f) << s; s += 7
        if b < 0x80: break
    return r
def strip(d):  # follow typedef/const/volatile
    while d is not None and d.tag in ('DW_TAG_typedef', 'DW_TAG_const_type', 'DW_TAG_volatile_type'): d = ref(d)
    return d

def leaves(t, off, path):
    t = strip(t)
    if t is None: return
    if t.tag in ('DW_TAG_structure_type', 'DW_TAG_class_type', 'DW_TAG_union_type'):
        kids = [c for c in t.iter_children() if c.tag in ('DW_TAG_member', 'DW_TAG_inheritance')]
        kids = [c for c in kids if 'DW_AT_data_member_location' in c.attributes]
        if not kids and size(t): yield off, size(t), name(t) or 'struct', path; return
        for c in kids:
            yield from leaves(ref(c), off + loc(c), path + [name(c) or '<base>'])
    elif t.tag == 'DW_TAG_array_type':
        e = ref(t); es = size(e); n = 1
        for s in t.iter_children():
            a = s.attributes
            if 'DW_AT_count' in a: n = a['DW_AT_count'].value
            elif 'DW_AT_upper_bound' in a: n = a['DW_AT_upper_bound'].value + 1
        for i in range(n): yield from leaves(e, off + i * es, path + [f'[{i}]'])
    else:
        yield off, size(t), ('ptr' if t.tag == 'DW_TAG_pointer_type' else name(t)), path

def klass(ty, path):  # ground-truth class from source type + field names
    p = '.'.join(path).lower(); leaf = path[-1].lower()
    if ty == 'ptr' or 'pointer' in p: return 'pointer'
    if re.search(r'stride|inc_|increment|advance', leaf): return 'stride'
    if ty in ('float', 'double', '__half') or re.search(r'alpha|beta|scalar', p): return 'scalar'
    if re.search(r'problem_size|grid|extent|tile|swizzle|count|iterations|size|split|_[mnk]\b|\.[mnk]\b|\[\d\]', p): return 'dim'
    return 'other'

f = ELFFile(open(sys.argv[1], 'rb'))
cands = []
for cu in f.get_dwarf_info(relocate_dwarf_sections=False).iter_CUs():
    for d in cu.iter_DIEs():
        if d.tag in ('DW_TAG_structure_type', 'DW_TAG_class_type') and size(d) == 0x170:  # name is mangled Gemm<...>::Params
            cands.append(d)
# Pick by size AND member offsets: every params offset the -O3 kernel reads must fall inside a leaf.
reads = {int(o, 16) - 0x160 for o in re.findall(r'c\[0x0\]\[0x([0-9a-f]+)\]', open(sys.argv[2]).read())}
reads = {o for o in reads if 0 <= o < 0x170}
def fits(d):
    L = list(leaves(d, 0, []))
    return all(any(o <= r < o + s for o, s, _, _ in L) for r in reads), L
ok = [(d, L) for d in cands for good, L in [fits(d)] if good]
print(f'Params: {len(cands)} DWARF struct(s) of 0x170 B, {len(ok)} cover all {len(reads)} -O3 reads', file=sys.stderr)
for off, sz, ty, path in ok[0][1]:
    print(f'0x{off:03x}\t{sz}\t{ty}\t{".".join(path)}\t{klass(ty, path)}')
