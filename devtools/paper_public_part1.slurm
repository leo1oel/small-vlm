#!/usr/bin/env bash
#SBATCH --job-name=paper-public-p1
#SBATCH --partition=gpu-h200-mig
#SBATCH --account=video
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=/gpfs/scrubbed/jiawei/encoder-free-study/e7/logs/paper-public-%j.out
set -euo pipefail
REPO=${REPO:-/gpfs/projects/krishna/jiaweigu/small-vlm}
cd "$REPO"
"$REPO/.venv/bin/python" -c 'import csv,json; print("public Part1 imports OK")'
"$REPO/.venv/bin/python" devtools/paper_public_part1.py \
  --mass-root /gpfs/scrubbed/jiawei/encoder-free-study/paper-public-20261002 \
  --modular-cuts /gpfs/scrubbed/jiawei/encoder-free-study/paper-public-20261002/modular-cuts \
  --output artifacts/paper-public-20261002-part1.json
