#!/bin/bash
#SBATCH --job-name=sbfe
#SBATCH --account=public-users_v2
#SBATCH --partition=power-general-shared-pool
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --nice=10000
#SBATCH --requeue
#SBATCH --output=logs/sbfe_%A_%a.out
# One array task = one line of tasks.txt: <dataset> <variant> <aligner> <seed>. Submitted by submit_night.py
# (night window, low priority). Resumable: the next night continues from results/<run>/history.csv.
cd "$SLURM_SUBMIT_DIR"
read DS VAR AL SEED <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" tasks.txt)"
[ -f "results/${DS}_${VAR}_${AL}_seed${SEED}/summary.json" ] && { echo "already finished"; exit 0; }
module load miniconda3-24.5.0
eval "$(conda shell.bash hook)"
conda activate msa
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK TF_NUM_INTRAOP_THREADS=$SLURM_CPUS_PER_TASK TF_NUM_INTEROP_THREADS=2
# stop rule: all aligners together -> validation Spearman below 0.85 (as in Fig. 8); one aligner -> below
# FLOOR_FRAC (default 0.9 = a drop of 10%) of its own full-feature value (within-aligner values start below 0.85)
if [ "$AL" = "all" ]; then STOP="--floor 0.85"; else STOP="--floor-frac ${FLOOR_FRAC:-0.9}"; fi
# E + consistency: the 210 amino-acid pair counts are one unit and the 21 gap pairs another (146 units, not 375)
GROUP=""; [ "$VAR" = "E_cons" ] && GROUP="--group-pairs"
OUT="results/${DS}_${VAR}_${AL}_seed${SEED}"
ARGS="--dataset $DS --variant $VAR --aligner $AL --seed $SEED --data-dir data --out results $STOP $GROUP"
if [ -n "${EXTRA_ARGS:-}" ]; then python sbfe_multi.py $ARGS $EXTRA_ARGS; exit $?; fi
# TensorFlow keeps memory from round to round (about 1 GB per round: the first night ran out of 16 GB after
# ~10 rounds), so every few rounds a new python process continues from history.csv and starts with clean memory
while [ ! -f "$OUT/summary.json" ]; do
  python sbfe_multi.py $ARGS --max-rounds "${CHUNK:-3}" || exit 1
done
