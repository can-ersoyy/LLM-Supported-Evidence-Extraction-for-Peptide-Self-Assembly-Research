#!/usr/bin/env bash
# Overnight dev10 run for the local-model (gemma4:26b) comparison, 07.12.2026.
#   1. ollama_prose_series @dev10 : fully local, gemma4 everywhere (prose per peptide, series items, merge + vague filter)
#   2. ollama_scout          @dev10 : same, but prose on gemini-3.5-flash-lite
# Reference (already done, cached): table_split @dev10 (all Gemini, runs 1796589958 / 1796590020).
# Step 2 reuses step 1's scout/table/figure calls from the LLM cache, so it is fast.
# Needs the Ollama tunnel on localhost:11435 and a laptop that does not sleep.
#
#   bash experiments/scripts/run_dev10_local.sh            # logs to data/logs/dev10_local_<date>.out
set -u
cd "$(dirname "$0")/../.."
out="data/logs/dev10_local_$(date +%Y%m%d_%H%M).out"
mkdir -p data/logs

if ! curl -s -m 10 localhost:11435/api/tags | grep -q 'gemma4:26b'; then
  echo "Ollama on localhost:11435 not reachable or gemma4:26b missing; aborting." | tee "$out"
  exit 1
fi

for spec in ollama_prose_series ollama_scout; do
  echo "=== $(date +%T) START $spec @dev10" | tee -a "$out"
  uv run python -m peptide_extractor.cli experiment run "experiments/history/ollama/$spec.yaml" --corpus dev10 --repeats 2 2>&1 \
    | grep -E "done:|ERROR|Traceback|Error" | tee -a "$out"
done
echo "=== $(date +%T) SERIES DONE" | tee -a "$out"
uv run python -m peptide_extractor.cli experiment diff table_split@dev10 ollama_prose_series@dev10 2>/dev/null | tee -a "$out"
uv run python -m peptide_extractor.cli experiment diff table_split@dev10 ollama_scout@dev10 2>/dev/null | tee -a "$out"
