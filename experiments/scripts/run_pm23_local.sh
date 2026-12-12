#!/usr/bin/env bash
# Fully local (gemma4:26b) run of ollama_prose_series on the held-out PeptideMiner test set, 07.12.2026.
# Optionally waits for a running experiment (PID as $1) to finish first, so two Ollama runs never overlap.
#
#   bash experiments/scripts/run_pm23_local.sh [wait_pid]   # logs to data/logs/pm23_local_<date>.out
set -u
cd "$(dirname "$0")/../.."
mkdir -p data/logs

if [ -n "${1:-}" ]; then
  while kill -0 "$1" 2>/dev/null; do sleep 30; done
fi

out="data/logs/pm23_local_$(date +%Y%m%d_%H%M).out"
if ! curl -s -m 10 localhost:11435/api/tags | grep -q 'gemma4:26b'; then
  echo "Ollama on localhost:11435 not reachable or gemma4:26b missing; aborting." | tee "$out"
  exit 1
fi

echo "=== $(date +%T) START ollama_prose_series @pm_test23" | tee -a "$out"
uv run python -m peptide_extractor.cli experiment run experiments/history/ollama/ollama_prose_series.yaml --corpus pm_test23 --repeats 2 2>&1 \
  | grep -E "done:|ERROR|Traceback|Error" | tee -a "$out"
echo "=== $(date +%T) SERIES DONE" | tee -a "$out"
uv run python -m peptide_extractor.cli experiment diff legacy_agentic_hybrid_pm23 ollama_prose_series@pm_test23 2>/dev/null | tee -a "$out"
