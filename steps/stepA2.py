"""Phase A round 2: 6 targeted arXiv queries -> append to raw/A/hits2.tsv."""
import re, sys, time, urllib.parse, urllib.request
Q = [('ffi', 'all:JNI AND all:native AND (all:"static analysis" OR all:"data flow")'),
     ('capture', 'all:GPU AND all:kernel AND all:launch AND (all:intercept* OR all:capture OR all:replay)'),
     ('dyn', 'all:"type inference" AND all:dynamic AND all:binar*'),
     ('varbert', 'all:"Len or index or count"'),
     ('cublas', 'all:cuBLAS AND (all:"closed-source" OR all:proprietary OR all:"binary")'),
     ('ptxllm', 'all:PTX AND (all:"language model" OR all:LLM)')]
out = open(sys.argv[1], 'w')
for tag, q in Q:
    x = urllib.request.urlopen('https://export.arxiv.org/api/query?' + urllib.parse.urlencode({'search_query': q, 'max_results': 8}), timeout=60).read().decode()
    for e in x.split('<entry>')[1:]:
        g = lambda k: ' '.join(re.search(f'<{k}>(.*?)</{k}>', e, re.S).group(1).split())
        out.write('\t'.join([tag, g('id').split('/abs/')[-1], g('published')[:4], g('title'), ';'.join(re.findall('<name>(.*?)</name>', e)[:2])]) + '\n')
    time.sleep(3)
print('searches=6')
