#!/bin/bash

#PBS -N normalize_final
#PBS -l walltime=100:00:00
#PBS -o /dev/null
#PBS -e /dev/null
#PBS -l select=1

#SBATCH --job-name=normalize_final
#SBATCH --time=100:00:00
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --nodes=1

set -euo pipefail

METAPPUCCINO=${1:-$METAPPUCCINO}
RES=${2:-$RES}
ENV_REQUIREMENT=${3:-$ENV_REQUIREMENT}
VERBOSE=${4:-${VERBOSE:-FALSE}}
NODE_WORK_PATH=${5:-${NODE_WORK_PATH:-}}
WITHOUT_CELLOSAURUS=${6:-${WITHOUT_CELLOSAURUS:-}}

# Resolve paths before switching to the job directory.
METAPPUCCINO=$(cd "$METAPPUCCINO" && pwd)
RES=$(cd "$RES" && pwd)
LOG_DIR="$RES/logs"
TMP_DIR="$RES/tmp"
mkdir -p "$LOG_DIR" "$TMP_DIR" "$RES/COMPLETED_INFERENCE"
exec > "$LOG_DIR/normalize_final.out" 2> "$LOG_DIR/normalize_final.err"

source "$ENV_REQUIREMENT/bin/activate"
WORK_DIR=${NODE_WORK_PATH:-$TMP_DIR}
mkdir -p "$WORK_DIR"
WORK_DIR=$(cd "$WORK_DIR" && pwd)
SCRATCH_DIR=$(mktemp -d "$WORK_DIR/normalize_final.${PBS_JOBID:-${SLURM_JOB_ID:-local}}.XXXXX")
trap 'rm -rf -- "$SCRATCH_DIR"' EXIT
cd "$SCRATCH_DIR"
rm -f "$TMP_DIR/STEP4_1.flag"

cp "$TMP_DIR/database_metadata_curated.csv" .
cp -r "$RES/COMPLETED_INFERENCE/METADATA_LLM_INFERENCE" .
cp "$METAPPUCCINO/scripts/normalize_graph/norm_complete.py" .
cp "$METAPPUCCINO/scripts/normalize_graph/confidence_score.py" .


echo "Start $(date)"

PY_VERBOSE=()
if [[ "${VERBOSE^^}" == TRUE ]]; then
    PY_VERBOSE+=(--verbose)
fi

if [[ "${WITHOUT_CELLOSAURUS^^}" == TRUE ]]; then
    echo "norm_complete.py requires Cellosaurus for normalization." >&2
    exit 2
fi

RAW_FILE="$RES/ORIGINAL_METADATA/metadata_sra.txt"
if [[ ! -f "$RAW_FILE" && -f "$RAW_FILE.gz" ]]; then RAW_FILE="$RAW_FILE.gz"; fi

#cache ontology files across runs
DATA_DIR="$METAPPUCCINO/data"
REF_DIR="${REFERENCE_DIR:-$DATA_DIR/downloaded_references}"
MANIFEST_OPTIONS=()
if [[ -n "${REFERENCE_MANIFEST:-}" ]]; then
    MANIFEST_OPTIONS+=(--reference-manifest "$REFERENCE_MANIFEST")
fi
RULES="$DATA_DIR/metappuccino_confidence_rules.json"

python3 -u norm_complete.py --base_path "$SCRATCH_DIR" --raw "$RAW_FILE" \
    --reference-dir "$REF_DIR" "${MANIFEST_OPTIONS[@]}" \
    --manual-dir "$DATA_DIR/manual_annot_dicts" "${PY_VERBOSE[@]}"

UBERON="$REF_DIR/uberon-basic.obo"
if [[ -f "$REF_DIR/uberon.obo" ]]; then UBERON="$REF_DIR/uberon.obo"; fi
SCORE_OPTIONS=()
if [[ -f "$REF_DIR/hancestro.obo" ]]; then SCORE_OPTIONS+=(--hancestro "$REF_DIR/hancestro.obo"); fi

python3 -u confidence_score.py \
    --input "$SCRATCH_DIR/normalized_metadata.csv.gz" \
    --output "$RES/COMPLETED_INFERENCE/complete_metadata.csv" \
    --raw "$RAW_FILE" \
    --rules "$RULES" \
    --cache "$TMP_DIR/confidence_cache" \
    --uberon "$UBERON" --doid "$REF_DIR/doid.obo" --doid-owl "$REF_DIR/doid.owl" \
    --cl "$REF_DIR/cl.obo" --cellosaurus "$REF_DIR/cellosaurus.txt" "${SCORE_OPTIONS[@]}"

touch "$TMP_DIR/STEP4_1.flag"
echo "End $(date)"
