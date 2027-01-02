#!/bin/sh
# Runs Apsi's tests (tools/run_tests.py): every logical processor but two busy, the GPU tests afterwards with the
# card to themselves, the time of every test kept in test_results/ (summary.txt, results.json, logs/).
#   tools/test_all.sh [--tier main|full|all] [--workers N] [-k NAME]
cd "$(dirname "$0")/.." || exit 1
python3 -m pip install -q -e . pytest >/dev/null 2>&1
exec python3 tools/run_tests.py "$@"
