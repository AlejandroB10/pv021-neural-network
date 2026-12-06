#!/bin/bash
# Compiles everything under src/ and test/ with plain javac and runs every
# test class (any file named *Test.java under test/). No external libraries.
#
# Usage: ./test.sh            run all tests
#        ./test.sh XorTest    run only the tests whose class name matches
#
# Exit code is non-zero if compilation fails or any test fails.
set -euo pipefail
cd "$(dirname "$0")"

OUT=build/test
FILTER="${1:-}"

rm -rf "$OUT"
mkdir -p "$OUT"

mapfile -t SOURCES < <(find src test -name '*.java' 2>/dev/null)
if [ "${#SOURCES[@]}" -eq 0 ]; then
    echo "No Java sources found under src/ or test/"
    exit 1
fi

# --release 17 keeps the bytecode runnable on any JDK >= 17 (Aura included).
javac --release 17 -Xlint:all -d "$OUT" "${SOURCES[@]}"

status=0
ran=0
while IFS= read -r file; do
    # test/foo/BarTest.java -> foo.BarTest (works for the default package too)
    cls="${file#test/}"
    cls="${cls%.java}"
    cls="${cls//\//.}"
    if [ -n "$FILTER" ] && [[ "$cls" != *"$FILTER"* ]]; then
        continue
    fi
    echo "== $cls"
    ran=$((ran + 1))
    java -ea -cp "$OUT" "$cls" || status=1
done < <(find test -name '*Test.java' | sort)

if [ "$ran" -eq 0 ]; then
    echo "No test classes found (files named *Test.java under test/)"
    exit 1
fi
exit "$status"
