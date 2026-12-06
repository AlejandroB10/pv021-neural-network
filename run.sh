#!/bin/bash
# Compiles the network (plain javac, no external libraries) and trains it on
# Fashion-MNIST. Writes train_predictions.csv and test_predictions.csv to the
# project root, next to example_test_predictions.csv.
set -euo pipefail
cd "$(dirname "$0")"

echo "#################"
echo "    COMPILING    "
echo "#################"

# Aura has only a Java runtime by default, so javac comes from a JDK module.
# A non-login shell does not define `module`, so /etc/profile is loaded first.
# Machines that already have javac skip this block.
if ! command -v javac >/dev/null 2>&1; then
  set +eu                    # system profile scripts are not written for -e / -u
  source /etc/profile
  module add jdk-21
  set -eu
fi
javac -version

rm -rf build/main
mkdir -p build/main
# --release 17 keeps the bytecode runnable on any JDK >= 17.
javac --release 17 -d build/main src/*.java

echo "#################"
echo "     RUNNING     "
echo "#################"

# nice: lower priority on the shared Aura server (course rules).
# -Xmx: the train set alone is ~376 MB of doubles.
nice -n 19 java -Xmx2g -cp build/main Main
