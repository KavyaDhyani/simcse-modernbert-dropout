#!/usr/bin/env bash
# Train one SimCSE model with the authors' original code (simcse_orig/), using the paper's settings.
#
# Usage: bash scripts/train_orig.sh <model> <mode> <seed> [options]
#   model: bert-base | roberta-base | roberta-large
#   mode:  unsup | sup
#   seed:  42 | 43 | 44
# Options:
#   --dropout_p P          set the dropout rate (passed to train.py)
#   --same_dropout_mask    use one dropout mask for both copies (passed to train.py)
#   --nproc 2              train on 2 GPUs with DDP; the total batch size stays the same
#   --grad_checkpointing   save GPU memory by recomputing activations in the backward pass (slower, same gradients);
#                          batch 512 needs it on T4s
#   --tag NAME             add __NAME to the output folder, for short tests that are not results
#   --no_fp16              full precision (needed on a CPU)
#   anything else          passed to train.py unchanged, for example --max_steps 200
# Environment variables:
#   PYTHON      Python of the original environment  (default /kaggle/temp/venv-orig/bin/python)
#   MODELS_DIR  folder with the pretrained models   (default /kaggle/temp/models)
#   RUNS_DIR    where runs are written              (default /kaggle/working/runs)
#
# Writes $RUNS_DIR/<run_id>/ and prints the run_id on the last line.
set -euo pipefail

usage() { sed -n '4,22p' "$0" | sed 's/^# \{0,1\}//' >&2; exit 2; }
[ $# -ge 3 ] || usage
MODEL=$1; MODE=$2; SEED=$3; shift 3

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="${PYTHON:-/kaggle/temp/venv-orig/bin/python}"
MODELS_DIR="${MODELS_DIR:-/kaggle/temp/models}"
RUNS_DIR="${RUNS_DIR:-/kaggle/working/runs}"

DROPOUT=0.1; SAME_MASK=0; NPROC=1; TAG=""; FP16=1; CHECKPOINTING=0; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dropout_p)         DROPOUT=$2; EXTRA+=(--dropout_p "$2"); shift 2 ;;
    --same_dropout_mask) SAME_MASK=1; EXTRA+=(--same_dropout_mask); shift ;;
    --nproc)             NPROC=$2; shift 2 ;;
    --tag)               TAG=$2; shift 2 ;;
    --no_fp16)           FP16=0; shift ;;
    --grad_checkpointing) CHECKPOINTING=1; shift ;;
    *)                   EXTRA+=("$1"); shift ;;
  esac
done

# Paper settings (Table A.1 and the official run scripts): total batch size, learning rate, epochs.
case "$MODEL-$MODE" in
  bert-base-unsup)     BATCH=64;  LR=3e-5; EPOCHS=1 ;;
  roberta-base-unsup)  BATCH=512; LR=1e-5; EPOCHS=1 ;;
  roberta-large-unsup) BATCH=512; LR=3e-5; EPOCHS=1 ;;
  bert-base-sup)       BATCH=512; LR=5e-5; EPOCHS=3 ;;
  roberta-base-sup)    BATCH=512; LR=5e-5; EPOCHS=3 ;;
  roberta-large-sup)   BATCH=512; LR=1e-5; EPOCHS=3 ;;
  *) echo "unknown model/mode: $MODEL $MODE" >&2; usage ;;
esac
if [ "$MODE" = unsup ]; then
  TRAIN_FILE=data/wiki1m_for_simcse.txt; MODE_ARGS=(--mlp_only_train); MLP_ONLY=true
else
  TRAIN_FILE=data/nli_for_simcse.csv; MODE_ARGS=(); MLP_ONLY=false
fi
[ $((BATCH % NPROC)) -eq 0 ] || { echo "batch $BATCH does not divide by --nproc $NPROC" >&2; exit 2; }
PER_DEVICE=$((BATCH / NPROC))

if [ $SAME_MASK = 1 ]; then DROP_NAME="samemask$DROPOUT"; else DROP_NAME="p$DROPOUT"; fi
RUN_ID="${MODEL}_${MODE}_${DROP_NAME}_orig_seed${SEED}"
OUT="$RUNS_DIR/$RUN_ID${TAG:+__$TAG}"
mkdir -p "$OUT"

# One process must see exactly one GPU. If it sees two, the Hugging Face Trainer switches to
# DataParallel and multiplies the batch size by two, which changes the experiment.
if [ "$NPROC" -gt 1 ]; then
  LAUNCH=("$PYTHON" -m torch.distributed.launch --nproc_per_node "$NPROC" --master_port $((20000 + RANDOM % 20000)))
else
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
  LAUNCH=("$PYTHON")
fi
[ $FP16 = 1 ] && MODE_ARGS+=(--fp16)
if [ $CHECKPOINTING = 1 ]; then
  # transformers 4.2.1 reads this switch from the model's config, so train.py gets a copy with it turned on.
  CONFIG_DIR="$(mktemp -d)/$MODEL"; mkdir -p "$CONFIG_DIR"
  python3 -c 'import json, sys; c = json.load(open(sys.argv[1])); c["gradient_checkpointing"] = True; json.dump(c, open(sys.argv[2], "w"), indent=2)' \
    "$MODELS_DIR/$MODEL/config.json" "$CONFIG_DIR/config.json"
  MODE_ARGS+=(--config_name "$CONFIG_DIR")
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=true

cat > "$OUT/run_info.json" <<JSON
{"run_id": "$RUN_ID", "tag": "$TAG", "model": "$MODEL", "mode": "$MODE", "seed": $SEED, "code": "orig",
 "dropout": $DROPOUT, "same_mask": $([ $SAME_MASK = 1 ] && echo true || echo false),
 "git_commit": "$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)", "extra_args": "${EXTRA[*]-}",
 "hparams": {"batch_size": $BATCH, "per_device_batch": $PER_DEVICE, "num_gpus": $NPROC, "lr": $LR,
  "epochs": $EPOCHS, "max_len": 32, "temp": 0.05, "pooler_type": "cls", "mlp_only_train": $MLP_ONLY,
  "fp16": $([ $FP16 = 1 ] && echo true || echo false), "grad_checkpointing": $([ $CHECKPOINTING = 1 ] && echo true || echo false)}}
JSON

echo "run: $RUN_ID | batch $BATCH = $NPROC x $PER_DEVICE | lr $LR | epochs $EPOCHS | extra: ${EXTRA[*]-}"
cd "$ROOT/simcse_orig"     # train.py finds SentEval and its data by relative paths
"${LAUNCH[@]}" train.py \
  --model_name_or_path "$MODELS_DIR/$MODEL" \
  --train_file "$TRAIN_FILE" \
  --output_dir "$OUT" \
  --num_train_epochs $EPOCHS \
  --per_device_train_batch_size $PER_DEVICE \
  --learning_rate $LR \
  --max_seq_length 32 \
  --evaluation_strategy steps \
  --metric_for_best_model stsb_spearman \
  --load_best_model_at_end \
  --eval_steps 125 \
  --pooler_type cls \
  --overwrite_output_dir \
  --temp 0.05 \
  --do_train \
  --do_eval \
  --seed "$SEED" \
  ${MODE_ARGS[@]+"${MODE_ARGS[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 | tee "$OUT/train.log"

echo "$RUN_ID"
