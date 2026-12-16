#!/bin/bash
set -e
cd "$(dirname "$0")"
mkdir -p logs results
export PYTHONPATH="$(cd .. && pwd)" PYTHON="${PYTHON:-python}"
data="mult_r0 mult_r1 mult_r2 mult_r3 mult_r4 mult_r5 add_r1 add_r2 add_r3 add_r4 add_r5"
run() { printf "%s\n" $data | xargs -P $2 -I{} bash -c "$PYTHON train.py $1 --data {}.pt > logs/$1_{}.log 2>&1"; }
run dp 11
run pinn 3
