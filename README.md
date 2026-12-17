# SMIB case study: training code and per-run results

<p align="center">
  <img src="reference/lqr-dp-delta.png" width="49%" alt="Fig. 3, rotor angle response">
  <img src="reference/lqr-dp-omega.png" width="49%" alt="Fig. 3, speed response">
</p>

Fig. 3 of the article. Rotor angle `delta` (left) and speed `omega` (right) for the DP gain with the
largest `e_c` at `P_m = 0.5`. The lower panels show the absolute difference from the true system
under `K*`. Shading marks the disturbance, and the dotted vertical line marks the control start.

This repository contains the data, the training and evaluation code, and the per-run results that
reproduce the computed figures and tables in the main text and Appendices B and D of the following article.

*Physical Structure and Noisy Initial States in Learned Dynamics for Identification and LQR Control:
An SMIB Case Study* (S. Kang, S. Kim, S. Yun), IEEE Access (submitted)

The trained checkpoints are available from the corresponding author on reasonable request.

## Requirements

Python 3.12. All steps run on the CPU with one thread.

```bash
pip install -r requirements.txt
pip install torch==2.12.0 torchdiffeq==0.2.5 pyyaml==6.0.3
pip install -e training
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## Quick Check without training

Each command writes its article item to `out/` from the files in `results/`.

| Article item | Command | Input in `results/` |
|---|---|---|
| Table 2 | `python make_tables.py` | `identification_estimates.csv`, `identification_additional.csv` |
| Table 3 | `python make_tables.py` | `parameter_control_cases.csv` |
| Fig. 3 | `python make_fig3.py` | `lqr_dp_traces.npz` |
| Table 4 | `python make_tables.py` | `restart_r01_cases.csv` |
| Table 5 | `python make_tables.py` | `r01_cases.csv` |
| Fig. 4 | `python make_fig4.py` | `restart_r01_cases.csv`, `restart_weight_cases.csv` |
| Fig. 5 | `python make_fig5.py` | `restart_weight_cases.csv` |
| Table 6 | `python make_tables.py` | `restart_weight_cases.csv` |
| Table 7 | `python make_tables.py` | `restart_r01_cases.csv`, `procedure_r01_cases.csv` |
| Table 9 | `python make_tables.py` | `actuator_cases.csv` |

`make_tables.py` writes the table rows in LaTeX (`\xb` is the bold state `x`).
`make_fig3.py --simulate` first re-simulates the traces from the DP estimates.
`actuator_cases.csv` gives `eps_K` of the 160 noisy NODE runs of Step 3 with the first-order actuator
(`ratio` is `rho` in Appendix D).
`python check.py` recomputes the stored results, compares all items with `reference/` and prints PASS.

## Training and evaluation

### Step 1. Identification (Table 2)

```bash
cd training/identification
mkdir -p results logs
python output_error.py
bash run_all.sh
bash run_pinn_variants.sh
```

### Step 2. Control DP (Table 5)

```bash
cd training/control
while read s d n p; do python train_dp.py --sigma $s --draw $d --seed $n --protocol $p; done < dp_jobs.txt
```

### Step 3. NODE with MS and ES (Tables 4, 6 and 7, Figs. 4 and 5)

```bash
cd training/control
python ms_data_ratio.py
for d in 1 2 3 4 5; do for s in 42 43 44 45 46; do for k in 0 1; do echo primary $d $s $k; done; done; done > units.txt
for d in 1 2 3; do for s in 42 43 44 45 46; do for k in 0 1; do echo light $d $s $k; done; done; done >> units.txt
while read p d s k; do for protocol in measured estimated; do
  python train_node.py --plant $p --sigma 0.05 --draw $d --seed $s --structured $k --protocol $protocol
done; done < units.txt
for p in primary light; do for s in 42 43 44 45 46; do for k in 0 1; do
  python train_node.py --plant $p --sigma 0 --draw 0 --seed $s --structured $k --protocol measured
done; done; done
for key in $(ls results/node); do
  python restart.py --job $key
  python evaluate.py --folder results/restart/K1000/$key
  python metrics.py --folder results/restart/K1000/$key
done
```

### Step 4. Other NODE fitting procedures (Table 7)

```bash
cd training/control
while read p d s k; do for a in B E Aprime; do
  python train_procedure.py --plant $p --sigma 0.05 --draw $d --seed $s --structured $k --procedure $a
  key=${p}_s0.05_r${d}_seed${s}_struct${k}_arm${a}
  python restart.py --job $key
  python evaluate.py --folder results/restart/K1000/$key
  python metrics.py --folder results/restart/K1000/$key
done; done < units.txt
```

### Step 5. First-order actuator (Table 9)

```bash
cd training/control
for key in $(ls results/node | grep _s0.05_); do
  python actuator.py --folder results/restart/K1000/$key
done
```

## License

MIT
