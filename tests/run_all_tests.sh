#!/bin/sh
# Every test of Apsi in one run (see run_all_tests.bat): the suite and 10,000 generated programs.
#   sh tests/run_all_tests.sh [pytest options]       APSI_MASS_CASES=1000 for fewer generated programs
cd "$(dirname "$0")/.." || exit 2
export PYTHONIOENCODING=utf-8 APSI_MASS_TESTS=1 PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python3 -c "import pytest" 2>/dev/null || python3 -m pip install --quiet pytest
mkdir -p tests/results
python3 -m pytest tests -q -rfEs -p no:cacheprovider --junitxml=tests/results/junit.xml "$@" > tests/results/run.txt 2>&1
rc=$?
tail -n 60 tests/results/run.txt | tee tests/results/summary.txt
[ $rc -eq 0 ] && echo "ALL PASSED" || echo "SOME TESTS FAILED: see tests/results/run.txt"
exit $rc
