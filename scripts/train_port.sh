#!/usr/bin/env bash
# Train one SimCSE model with the port (simcse_port/, current transformers), using the paper's settings.
#
# Usage: bash scripts/train_port.sh <model> <mode> <seed> [options]
#   model: bert-base | roberta-base | roberta-large | modernbert-base (modernbert-base: unsup only)
#   mode:  unsup | sup
#   seed:  42 | 43 | 44
# Options:
#   --dropout_p P          set the dropout rate (required for modernbert-base, whose own config has 0.0)
#   --same_dropout_mask    use one dropout mask for both copies
#   --nproc 2              train on 2 GPUs with DDP; the total batch size stays the same
#   --tag NAME             add __NAME to the output folder, for short tests that are not results
#   --no_fp16              full precision
#   anything else          passed to train.py unchanged, for example --max_steps 200
# Environment variables:
#   PYTHON      Python to use                       (default python)
#   MODELS_DIR  folder with <model> subfolders      (default: download from Hugging Face)
#   RUNS_DIR    where runs are written              (default /kaggle/working/runs)
#
# Writes $RUNS_DIR/<run_id>/ and prints the run_id on the last line.
set -euo pipefail

usage() { sed -n '4,19p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
[ $# -ge 3 ] || usage
MODEL=$1; MODE=$2; SEED=$3; shift 3

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-python}"
RUNS_DIR="${RUNS_DIR:-/kaggle/working/runs}"

DROPOUT=""; SAME_MASK=0; NPROC=1; TAG=""; FP16=1; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dropout_p)         DROPOUT=$2; EXTRA+=(--dropout_p "$2"); shift 2 ;;
    --same_dropout_mask) SAME_MASK=1; EXTRA+=(--same_dropout_mask); shift ;;
    --nproc)             NPROC=$2; shift 2 ;;
    --tag)               TAG=$2; shift 2 ;;
    --no_fp16)           FP16=0; shift ;;
    *)                   EXTRA+=("$1"); shift ;;
  esac
done

# Paper settings (Table A.1 and the official run scripts): total batch size, learning rate, epochs.
# ModernBERT copies unsupervised BERT-base.
case "$MODEL-$MODE" in
  bert-base-unsup|modernbert-base-unsup) BATCH=64; LR=3e-5; EPOCHS=1 ;;
  roberta-base-unsup)  BATCH=512; LR=1e-5; EPOCHS=1 ;;
  roberta-large-unsup) BATCH=512; LR=3e-5; EPOCHS=1 ;;
  bert-base-sup)       BATCH=512; LR=5e-5; EPOCHS=3 ;;
  roberta-base-sup)    BATCH=512; LR=5e-5; EPOCHS=3 ;;
  roberta-large-sup)   BATCH=512; LR=1e-5; EPOCHS=3 ;;
  *) echo "unknown model/mode: $MODEL $MODE" >&2; usage ;;
esac
case "$MODEL" in
  bert-base)       HF_MODEL=google-bert/bert-base-uncased ;;
  roberta-base)    HF_MODEL=FacebookAI/roberta-base ;;
  roberta-large)   HF_MODEL=FacebookAI/roberta-large ;;
  modernbert-base) HF_MODEL=answerdotai/ModernBERT-base
                   [ -n "$DROPOUT" ] || { echo "modernbert-base needs --dropout_p: its own config has 0.0" >&2; exit 2; } ;;
esac
DROPOUT="${DROPOUT:-0.1}"     # the default in the BERT and RoBERTa configs
LOAD_FROM="${MODELS_DIR:+$MODELS_DIR/$MODEL}"; LOAD_FROM="${LOAD_FROM:-$HF_MODEL}"

if [ "$MODE" = unsup ]; then
  TRAIN_FILE=data/wiki1m_for_simcse.txt; MODE_ARGS=(--mlp_only_train); MLP_ONLY=true
else
  TRAIN_FILE=data/nli_for_simcse.csv; MODE_ARGS=(); MLP_ONLY=false
fi
[ $((BATCH % NPROC)) -eq 0 ] || { echo "batch $BATCH does not divide by --nproc $NPROC" >&2; exit 2; }
PER_DEVICE=$((BATCH / NPROC))

if [ $SAME_MASK = 1 ]; then DROP_NAME="samemask$DROPOUT"; else DROP_NAME="p$DROPOUT"; fi
RUN_ID="${MODEL}_${MODE}_${DROP_NAME}_port_seed${SEED}"
mkdir -p "$RUNS_DIR"
OUT="$(cd "$RUNS_DIR" && pwd)/$RUN_ID${TAG:+__$TAG}"
mkdir -p "$OUT"

# One process must see exactly one GPU. If it sees two, the Hugging Face Trainer switches to
# DataParallel and multiplies the batch size by two, which changes the experiment.
if [ "$NPROC" -gt 1 ]; then
  LAUNCH=("$PYTHON" -m torch.distributed.run --nproc_per_node "$NPROC" --master_port $((20000 + RANDOM % 20000)))
else
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
  LAUNCH=("$PYTHON")
fi
[ $FP16 = 1 ] && MODE_ARGS+=(--fp16)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=true

# "+local" marks a run whose code differs from that commit.
COMMIT="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
[ -z "$(git -C "$ROOT" status --porcelain 2>/dev/null)" ] || COMMIT="$COMMIT+local"

cat > "$OUT/run_info.json" <<JSON
{"run_id": "$RUN_ID", "tag": "$TAG", "model": "$MODEL", "hf_model": "$HF_MODEL", "mode": "$MODE", "seed": $SEED,
 "code": "port", "dropout": $DROPOUT, "same_mask": $([ $SAME_MASK = 1 ] && echo true || echo false),
 "git_commit": "$COMMIT", "extra_args": "${EXTRA[*]-}",
 "hparams": {"batch_size": $BATCH, "per_device_batch": $PER_DEVICE, "num_gpus": $NPROC, "lr": $LR,
  "epochs": $EPOCHS, "max_len": 32, "temp": 0.05, "pooler_type": "cls", "mlp_only_train": $MLP_ONLY,
  "fp16": $([ $FP16 = 1 ] && echo true || echo false), "grad_checkpointing": false}}
JSON

echo "run: $RUN_ID | batch $BATCH = $NPROC x $PER_DEVICE | lr $LR | epochs $EPOCHS | extra: ${EXTRA[*]-}"
cd "$ROOT/simcse_port"     # train.py finds SentEval and its data by relative paths
# logging_nan_inf_filter is off because by default the Trainer hides NaN losses from the log.
"${LAUNCH[@]}" train.py \
  --model_name_or_path "$LOAD_FROM" \
  --train_file "$TRAIN_FILE" \
  --output_dir "$OUT" \
  --num_train_epochs $EPOCHS \
  --per_device_train_batch_size $PER_DEVICE \
  --learning_rate $LR \
  --max_seq_length 32 \
  --eval_strategy steps \
  --save_strategy best \
  --metric_for_best_model stsb_spearman \
  --load_best_model_at_end \
  --eval_steps 125 \
  --pooler_type cls \
  --overwrite_output_dir \
  --temp 0.05 \
  --do_train \
  --do_eval \
  --seed "$SEED" \
  --report_to none \
  --logging_nan_inf_filter False \
  ${MODE_ARGS[@]+"${MODE_ARGS[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$OUT/train.log"

echo "$RUN_ID"
