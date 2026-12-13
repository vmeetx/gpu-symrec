"""Phase A search: arXiv API queries + specific IDs + Semantic Scholar (backoff). Writes raw/A/hits.tsv, prints a short summary."""
import json, re, sys, time, urllib.parse, urllib.request
OUT = sys.argv[1]
Q = [  # (tag, arXiv search_query)  -- one entry = one search
 ('closest', 'all:SASS AND (all:decompil* OR all:lifting OR all:reverse)'),
 ('closest', 'all:"GPU binary" AND (all:analysis OR all:security)'),
 ('closest', 'all:cubin OR all:"CUDA binary"'),
 ('closest', 'all:"kernel argument" AND all:GPU AND all:binary'),
 ('method',  'all:"variable name" AND all:decompiled'),
 ('method',  'all:"stripped binar*" AND (all:name OR all:type) AND all:recover*'),
 ('method',  'all:"cross-language" AND (all:JNI OR all:FFI) AND all:analysis'),
 ('method',  'all:"language model" AND all:assembly AND (all:decompil* OR all:binary)'),
 ('method',  'all:taint AND all:"ground truth" AND all:binary AND all:type'),
 ('data',    'all:Triton AND all:compiler AND all:GPU AND all:kernels'),
 ('data',    'all:CUTLASS OR (all:cuBLAS AND all:reverse)'),
]
IDS = ['2611.24437', '2609.11356', '2604.27486', '2306.02546', '2311.13721']
def get(url):
    for a in range(3):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'scout-lit/0.1'}), timeout=60).read().decode()
        except Exception as e:
            if '429' in str(e): time.sleep(10 * (a + 1)); continue
            raise
    return ''
def entries(xml):
    for e in xml.split('<entry>')[1:]:
        g = lambda k: ' '.join(re.search(f'<{k}>(.*?)</{k}>', e, re.S).group(1).split())
        yield g('id').split('/abs/')[-1], g('published')[:4], g('title'), ';'.join(re.findall('<name>(.*?)</name>', e)[:3]), g('summary')
rows, n = [], 0
for tag, q in Q:
    n += 1
    x = get('https://export.arxiv.org/api/query?' + urllib.parse.urlencode({'search_query': q, 'max_results': 12, 'sortBy': 'relevance'}))
    rows += [(tag, *r) for r in entries(x)]; time.sleep(3)
n += 1
x = get('https://export.arxiv.org/api/query?id_list=' + ','.join(IDS))
rows += [('id', *r) for r in entries(x)]
for q in ['GPU SASS binary type recovery', 'CUDA kernel decompilation']:
    n += 1; time.sleep(3)
    try:
        d = json.loads(get('https://api.semanticscholar.org/graph/v1/paper/search?' + urllib.parse.urlencode({'query': q, 'limit': 15, 'fields': 'title,year,authors,venue,externalIds,abstract'})) or '{}')
        for p in d.get('data', []):
            rows.append(('s2', (p.get('externalIds') or {}).get('ArXiv', 'S2:' + p['paperId'][:8]), str(p.get('year')), p['title'], ';'.join(a['name'] for a in p['authors'][:3]), (p.get('abstract') or '')))
    except Exception as e: print('s2 fail', q, e)
seen, out = set(), open(OUT, 'w')
for r in rows:
    if r[1] in seen: continue
    seen.add(r[1]); out.write('\t'.join(c.replace('\t', ' ') for c in r) + '\n')
print(f'searches={n} unique_hits={len(seen)}')
