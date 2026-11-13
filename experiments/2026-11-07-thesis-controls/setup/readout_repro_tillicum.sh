#!/usr/bin/env bash
# SMA-66 results stage: rerun the committed readout (approved 9acf895e compare.sh, readout.py,
# eval_stats.py) on Tillicum from the files in git: SMA-66's six collected directories, SMA-65's
# five merlin directories with their ImageNet-100 rows from main's Tillicum rescore (PR 110),
# judge pass 1 only (owner decision 6759855593). Then diff against seed's paired-a22 outputs.
set -euo pipefail
R=/gpfs/projects/krishna/jiaweigu/home-overflow/treehouse/small-vlm-41da10/5/small-vlm
S=/gpfs/projects/krishna/jiaweigu/firstmate/data/svlm-thesis-arms/readout-repro
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
export PATH=$R/.venv/bin:$PATH
echo "== host $(hostname -s) job ${SLURM_JOB_ID:-none} cpus ${SLURM_CPUS_PER_TASK:-1}"; python -c "import numpy; print('numpy', numpy.__version__)"
rm -rf $S/out
( cd $S/code && bash experiments/2026-11-07-thesis-controls/compare.sh $S/eval $S/eval65 $S/out )
echo "== diff readout.md vs seed"
diff $R/experiments/2026-11-07-thesis-controls/results/paired-a22/readout.md $S/out/readout.md && echo "readout.md identical"
