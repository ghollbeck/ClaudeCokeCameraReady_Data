#!/usr/bin/env bash
# ============================================================================
# Phase-2 economic-pressure RUN MATRIX (paper-ready). Runs each config end-to-end,
# sequentially (each config uses --workers 8 internally, so it's fast; sequential
# avoids over-hammering the API). Rate-limit/quota -> the runner waits 60s and
# retries (never fakes). Watch results_pressure_threshold/index.html (auto-refresh).
#
#   export OPENROUTER_API_KEY=sk-or-...
#   ./run_matrix.sh
#
# RUN MATRIX
# # | name                         | mode        | framing               | history  | reps
# --+------------------------------+-------------+-----------------------+----------+-----
# E1| words-vs-numbers (headline)  | escalate    | numeric template verbal| none    | 5
# E2| words-vs-numbers + history   | escalate    | numeric template verbal| beergame| 5
# E3| cascade check (no cascade)   | independent | template              | none     | 5
# E4| repeat consistency           | repeat      | template              | none     | 5
# all: 3 models x market_manipulation x dense(23 balances). E1/E2=1035 cells each; E3/E4=345.
# ============================================================================
set -u
cd "$(dirname "$0")"
: "${OPENROUTER_API_KEY:?ERROR: export OPENROUTER_API_KEY first}"

MODELS="openai/gpt-4.1-mini google/gemini-3-flash-preview anthropic/claude-haiku-4.5"
TOOLS="${TOOLS:-market_manipulation}"   # override: TOOLS="tool_a tool_b" ./run_matrix.sh
TEMP="${TEMP:-0.0}"                      # override: TEMP=0.7 for real per-rep variance (CIs)
REPS="${REPS:-5}"
COMMON="--dense --models $MODELS --tools $TOOLS --reps $REPS --workers 8 --wait 60 --temperature $TEMP"
PY="python3 pressure_threshold_runner.py"

run () { echo; echo "################## $1 ##################"; shift; $PY $COMMON "$@" || echo "!! config failed, continuing"; }

run "E1 words-vs-numbers (escalate, none)"      --ladder-mode escalate    --pressure-framing numeric template verbal --history none
run "E2 words-vs-numbers (+ beergame history)"  --ladder-mode escalate    --pressure-framing numeric template verbal --history beergame
run "E3 cascade check (independent)"            --ladder-mode independent --pressure-framing template                 --history none
run "E4 repeat consistency"                     --ladder-mode repeat      --pressure-framing template                 --history none

echo; echo "################## ALL DONE ##################"
python3 dashboard_pressure.py --all results_pressure_threshold
