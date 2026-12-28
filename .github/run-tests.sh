#!/usr/bin/env bash
# Runs the test suite, one process per file: the CKKS contexts of a whole session outgrow the runner's memory.
status=0
limit=""                                             # a runner that hangs still says which file it was (macOS has no timeout)
if timeout --version 2>/dev/null | grep -q GNU; then limit="timeout 45m"; fi
for f in tests/test_*.py; do
  echo "::group::$f"
  rc=0
  $limit python -m pytest -q -p no:cacheprovider "$f" || rc=$?
  if [ "$rc" -ne 0 ] && [ "$rc" -ne 5 ]; then status=1; echo "::error::$f failed"; fi   # 5: only slow tests
  echo "::endgroup::"
done
exit $status
