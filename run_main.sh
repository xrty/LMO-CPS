#!/bin/bash
#SBATCH --job-name=lmo_main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/lmo_main_%j.log
# Set your own cluster options before submitting, e.g.:
#   #SBATCH --partition=<your_partition>
# and activate whatever Python 3.9 + NumPy environment you use.

set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
CODE_DIR="$ROOT/code"

cd "$CODE_DIR"
python --version; echo

for ds in avocado utkface imdb temperature flightpriceall dew; do
    echo "############################################################"
    echo "# DATASET: $ds"
    echo "############################################################"
    python -u main_experiment.py "$ds" 4     # LMO-CPS (best-of-N over M in 1..4) and min-CPS
    python -u baselines.py       "$ds"       # Naive CDF, Ordinal APS, WCRC, OPI/OPS, LAC
    python -u min_rcps.py        "$ds"       # min-RCPS (full lambda grid including 0)
    echo
done
echo "=== MAIN TABLE REPRODUCTION DONE ==="
