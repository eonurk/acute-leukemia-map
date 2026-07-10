#!/usr/bin/env bash
# Download the 16 matched Leucegene scRNA specimens (10x filtered matrices) from GSE241989.
# Skips 17H065 (no matched bulk) and the pooled Sample 18 (02H017/03H112, not deposited demuxed).
set -euo pipefail
DEST="$(cd "$(dirname "$0")" && pwd)/scrna"
mkdir -p "$DEST"
BASE="https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7747nnn"
# GSM<TAB>specimen
MAP="GSM7747223 05H034
GSM7747224 05H066
GSM7747225 07H134
GSM7747226 08H087
GSM7747227 09H010
GSM7747228 09H032
GSM7747229 09H070
GSM7747230 11H097
GSM7747231 11H103
GSM7747232 12H010
GSM7747233 12H106
GSM7747234 12H138
GSM7747235 14H007
GSM7747237 04H096
GSM7747238 05H193
GSM7747239 06H088"
echo "$MAP" | while read gsm spec; do
  sd="$DEST/$spec"; mkdir -p "$sd"
  for suf in barcodes.tsv features.tsv matrix.mtx; do
    url="$BASE/$gsm/suppl/${gsm}_${spec}-${suf}.gz"
    out="$sd/${suf}.gz"
    if [ -s "$out" ]; then echo "have $spec/$suf"; continue; fi
    echo "get  $spec/$suf"
    curl -fsS --retry 3 -o "$out" "$url"
  done
done
echo "DONE downloading $(echo "$MAP" | wc -l | tr -d ' ') specimens to $DEST"
