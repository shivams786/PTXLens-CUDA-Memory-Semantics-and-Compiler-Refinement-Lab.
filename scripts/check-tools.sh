#!/usr/bin/env bash
# Run after make gpu. Keep application success separate from tool success.
set -eu
mkdir -p build/tool-check
failed=0
for backend in cuda ptx; do
  exe="./build/gpu/smoke_$backend"
  test -x "$exe"
  log="build/tool-check/memcheck-$backend.log"
  if compute-sanitizer --tool memcheck --error-exitcode 9 "$exe" 0 513 128 128 42 0 32 >"$log" 2>&1 && grep -q 'ERROR SUMMARY: 0 errors' "$log"; then
    echo "memcheck $backend passed"
  else
    failed=1
    echo "memcheck $backend failed, see $log"
  fi
  for tool in memcheck racecheck synccheck initcheck; do
    log="build/tool-check/collector-$tool-$backend.log"
    options=()
    if [[ "$tool" == initcheck ]]; then options+=(--initcheck-address-space all); fi
    if compute-sanitizer --tool "$tool" "${options[@]}" --error-exitcode 9 "$exe" 0 1031 513 128 42 0 32 verify >"$log" 2>&1 &&
       grep -q 'COLLECT 3 0 ' "$log" &&
       grep -Eq 'ERROR SUMMARY: 0 errors|RACECHECK SUMMARY: 0 hazards displayed' "$log"; then
      echo "collector $tool $backend passed"
    else
      failed=1
      echo "collector $tool $backend failed, see $log"
    fi
  done
  log="build/tool-check/ncu-$backend.log"
  if ncu --set basic --launch-count 1 "$exe" 0 1024 512 128 42 0 32 >"$log" 2>&1 && ! grep -q '==ERROR==' "$log" && grep -q 'Section:' "$log"; then
    echo "ncu $backend collected metrics"
  else
    failed=1
    echo "ncu $backend failed, see $log"
  fi
done
exit "$failed"
