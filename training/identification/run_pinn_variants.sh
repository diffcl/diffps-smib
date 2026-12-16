#!/bin/bash
set -e
cd "$(dirname "$0")"
mkdir -p logs results
export PYTHONPATH="$(cd .. && pwd)" PYTHON="${PYTHON:-python}"
data="mult_r0 mult_r1 mult_r2 mult_r3 mult_r4 mult_r5 add_r1 add_r2 add_r3 add_r4 add_r5"
jobs=""; for v in noisyic noic; do for d in $data; do jobs+="$v:$d "; done; done
printf "%s\n" $jobs | xargs -P 4 -I{} bash -c 'IFS=: read v d <<< "{}"; "$PYTHON" train_pinn_variants.py $v --data $d.pt > logs/pinn_${v}_$d.log 2>&1'
