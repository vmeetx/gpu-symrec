#!/bin/bash
# Phase A search driver: queries -> raw/A/hits.tsv; relevance filter -> raw/A/shortlist.tsv
set -euo pipefail
cd "$(dirname "$0")/.."
R=raw/A; mkdir -p $R; S=$R/SUMMARY.txt; : > $S
say(){ echo "$*" | tee -a $S; }
[ -d venv ] || python3 -m venv venv
. venv/bin/activate
python steps/stepA_search.py $R/hits.tsv | tee -a $S
# keyword relevance: GPU binary side or name/type recovery side
grep -iE 'sass|cubin|gpu binar|cuda binar|ptx|decompil|stripped|variable name|type recover|jni|ffi|cross-language|taint' $R/hits.tsv > $R/shortlist.tsv || true
say "shortlist=$(wc -l < $R/shortlist.tsv)"
cut -f1-5 $R/shortlist.tsv | cut -c1-150 | head -40 | tee -a $S >/dev/null
head -25 $S
