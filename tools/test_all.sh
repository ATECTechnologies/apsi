#!/bin/sh
# Runs every Apsi test once and keeps the whole log in test_results.txt; tests needing what this machine lacks are
# skipped, not failed.
cd "$(dirname "$0")/.." || exit 1
W=${APSI_TEST_WORKERS:-5}                # test files at once (pytest-xdist, whole files per worker); 1: one at a time
python3 -m pip install -q -e . pytest pytest-xdist >/dev/null 2>&1
X=""; [ "$W" != "1" ] && X="-n $W --dist loadfile"
python3 -m pytest tests -q -p no:cacheprovider $X -rfE --durations=15 > test_results.txt 2>&1
rc=$?
tail -40 test_results.txt
[ $rc -eq 0 ] && echo "ALL PASSED" || echo "SOME TESTS FAILED: send test_results.txt"
exit $rc
