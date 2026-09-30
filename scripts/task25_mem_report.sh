#!/bin/bash
# Tasks 25/26 -- run the memorisation report per frame (the pair-key radix is the
# vocabulary size, so frames cannot be mixed in one invocation) and merge the results.
#   bash scripts/task25_mem_report.sh [workers]
set -e
cd "$(dirname "$0")/.."
W=${1:-20}
source /sw/ubuntu2204/ebu082024/software/common/core/miniforge/24.7.1-py3.11/etc/profile.d/conda.sh
conda activate swm

# One process per (frame, min-obs). Each is single-threaded and spends most of its time
# in numpy sorts over tens of millions of rows, so running the eight concurrently is
# roughly eight times faster on this box and they do not contend for memory.
run () {   # frame V minobs nquery outfile tags...
  local frame=$1 V=$2 mo=$3 nq=$4 out=$5; shift 5
  local have=()
  for t in "$@"; do [ -f "runs/aug21/mem/${t}_w0.npz" ] && have+=("$t"); done
  [ ${#have[@]} -eq 0 ] && { echo "  (no arms for $frame)"; return; }
  echo "== $frame min-obs $mo: ${have[*]}"
  python -u scripts/report_label_memorisation.py --tags "${have[@]}" --workers "$W" \
      --vocab "$V" --min-obs "$mo" --n-query "$nq" --out "$out" \
      > "logs/memrep_${frame}_${mo}.log" 2>&1 &
}

P250="m_pop250k_n50 m_pop250k_n100 m_pop250k_n150 m_pop250k_n250 m_ref_r3000 m_ref_r3000_win"
P100="m_pop100k_n50 m_pop100k_n100 m_pop100k_n150 m_pop100k_n250"
P50="m_pop50k_n50 m_pop50k_n100 m_pop50k_n150 m_pop50k_n250"
P15="m_pop15k_n50 m_pop15k_n100"

for mo in 10 2; do
  nq=40000; [ "$mo" = 2 ] && nq=120000
  run pop250k 2117  "$mo" "$nq" "runs/aug21/mem${mo}_pop250k.json" $P250
  run pop100k 5034  "$mo" "$nq" "runs/aug21/mem${mo}_pop100k.json" $P100
  run pop50k  9521  "$mo" "$nq" "runs/aug21/mem${mo}_pop50k.json"  $P50
  run pop15k  23147 "$mo" "$nq" "runs/aug21/mem${mo}_pop15k.json"  $P15
done
wait
echo "all report processes finished"

python - <<'PY'
import json, glob
from pathlib import Path
# t17_ref IS the corpus-regime arm at the corpus configuration -- same vocabulary, n
# range, radius range and subset-median cap. It is the published anchor (§22b), so the
# corpus row is read from it rather than regenerated.
for mo, ref in (("10", "runs/aug21/task17_t17_ref.json"), ("2", None)):
    out = {}
    for f in sorted(glob.glob(f"runs/aug21/mem{mo}_pop*.json")):
        out.update(json.loads(Path(f).read_text()))
    if ref and Path(ref).exists():
        out["m_ref_corpus"] = json.loads(Path(ref).read_text())["t17_ref"]
    dst = f"runs/aug21/task25_mem_obs{mo}.json"
    Path(dst).write_text(json.dumps(out, indent=2))
    print(f"wrote {dst}  ({len(out)} arms)")
PY
