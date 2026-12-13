#!/bin/bash
# Download the 15 triaged papers, extract text, grep limitations/future work + stop-gate terms.
set -euo pipefail
cd "$(dirname "$0")/.."
D=${PAPERS_DIR:-raw/A/papers}; mkdir -p $D raw/A/txt
R=raw/A; S=$R/SUMMARY_A3.txt; : > $S
. venv/bin/activate; pip -q install pypdf==4.3.1
pdf2txt(){ python -c "import sys,pypdf; print('\n'.join((p.extract_text() or '') for p in pypdf.PdfReader(sys.argv[1]).pages))" "$1" > "$2" 2>/dev/null || : > "$2"; }
# id|year|firstauthor|short|area
L="2604.27486|2026|zhao|culifter|closest
2607.13640|2026|santosgrueiro|warpguard_attest|closest
2606.11871|2026|santosgrueiro|warpguard_cfi|closest
2611.24437|2026|na|sass_controlcode|closest
2609.11356|2026|na|tensorcore_bitwise|closest
2608.20532|2026|gai|sass_encoders|closest
2605.03208|2026|na|kerncap|closest
2604.11109|2026|na|record_remix_replay|closest
2306.02546|2023|xu|gennm|method
2311.13721|2023|jiang|nova|method
1909.09029|2019|lacomis|dire|method
2108.06363|2021|chen|dirty|method
2502.04536|2025|dramko|idioms|method
2407.02733|2024|green|stride|method
2610.30218|2026|zhang|janus_crosslang|method"
echo "$L" | while IFS='|' read id y a s area; do
  f=$D/${y}_${a}_${s}.pdf
  [ -s $f ] || { curl -sL -o $f https://arxiv.org/pdf/$id; sleep 2; }
  t=$R/txt/$s.txt; [ -s $t ] || pdf2txt $f $t
  w=$(wc -w < $t 2>/dev/null || echo 0)
  lim=$(grep -ciE 'limitation|future work|we leave|threats to validity' $t || true)
  gate=$(grep -ciE 'host.{0,20}(api|side|code).{0,60}(kernel|device)|argument name|parameter name|cudaLaunchKernel|cuLaunchKernel|kernel argument' $t || true)
  echo "$s|$area|$id|words=$w|lim_hits=$lim|gate_hits=$gate|$(du -k $f | cut -f1)KB" | tee -a $S
done
