#!/bin/bash
# Compiles the network (plain javac, no external libraries) and trains it on
# Fashion-MNIST. Writes train_predictions.csv and test_predictions.csv to the
# project root, next to example_test_predictions.csv.
set -euo pipefail
cd "$(dirname "$0")"

echo "#################"
echo "    COMPILING    "
echo "#################"

# Aura: if javac is missing or older than 17, load a JDK module here, e.g.
#   module add <jdk module>      (list them with: module avail 2>&1 | grep -i jdk)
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
