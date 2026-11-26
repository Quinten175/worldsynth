#!/bin/bash
# Run a Cosmos3 Transfer spec with a memory watchdog (DGX Spark, unified memory).
#
# Usage: run_transfer.sh <spec>   e.g. run_transfer.sh multi_control   or   run_transfer.sh /path/to/my_spec.json
# A bare name refers to a cookbook spec in $TRANSFER_ROOT/specs. Output: $TRANSFER_ROOT/outputs/<model>/<spec name>/
# Logs: ~/cosmos-work/run_<spec>.log (inference) and ~/cosmos-work/run_<spec>_mem.log (free memory every 10 s).
#
# COSMOS_MODEL selects the model (default Cosmos3-Nano):
#   Cosmos3-Nano               the Cosmos checkpoint in $COSMOS_ROOT (several controls, 50 steps)
#   Cosmos3-Nano-Sim-Transfer  NVIDIA's sim-to-real model (one control, 4 steps), run from the cosmos-framework
#                              checkout in $COSMOS_FRAMEWORK with the commands of its
#                              cosmos3-inference-simulation-transfer skill
set -u
SPEC=$1
MODEL=${COSMOS_MODEL:-Cosmos3-Nano}
COSMOS_ROOT=${COSMOS_ROOT:-$HOME/cosmos-work/cosmos}
COSMOS_FRAMEWORK=${COSMOS_FRAMEWORK:-$HOME/cosmos-work/cosmos-framework}
TRANSFER_ROOT=$COSMOS_ROOT/cookbooks/cosmos3/generator/transfer
MIN_FREE_GIB=${MIN_FREE_GIB:-8}  # stop the run before the machine runs out of memory

[[ $SPEC == *.json ]] && SPEC_PATH=$SPEC || SPEC_PATH=$TRANSFER_ROOT/specs/$SPEC.json
NAME=$(basename "$SPEC_PATH" .json)
LOG=$HOME/cosmos-work/run_$NAME.log
MEM=$HOME/cosmos-work/run_${NAME}_mem.log
OUT=$TRANSFER_ROOT/outputs/$MODEL/
export LD_LIBRARY_PATH= PYTHONNOUSERSITE=1

case $MODEL in
  Cosmos3-Nano)
    cd "$COSMOS_ROOT/packages/cosmos3" || exit 1
    source .venv/bin/activate
    CMD=(python -m cosmos_framework.scripts.inference --parallelism-preset=latency
         -i "$SPEC_PATH" -o "$OUT" --checkpoint-path Cosmos3-Nano --seed 2026)
    ;;
  Cosmos3-Nano-Sim-Transfer)
    cd "$COSMOS_FRAMEWORK" || { echo "no cosmos-framework checkout in $COSMOS_FRAMEWORK"; exit 1; }
    source .venv/bin/activate
    unset PYTHONPATH COSMOS_DISTILLATION_IMPL
    export COSMOS_INTERNAL=0 COSMOS_TRAINING=1 WANDB_MODE=disabled OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
    SKILL=$COSMOS_FRAMEWORK/.agents/skills/cosmos3-inference-simulation-transfer
    # matched release, Nano text tokenizer and Wan VAE (downloaded once, then read from the Hugging Face cache)
    CKPT=$(hf download nvidia/Cosmos3-Nano-Sim-Transfer --revision main --exclude 'assets/*' 2>/dev/null | tail -1)
    TOK=$(hf download nvidia/Cosmos3-Nano --revision e59a53c25979a090fa8706c9acc0c254a6e89b92 \
          --include 'text_tokenizer/*' 2>/dev/null | tail -1)/text_tokenizer
    VAE=$(hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
          2>/dev/null | tail -1)
    # full attention history for short clips (NVIDIA's 121-frame example); clips longer than that (e.g. recorded
    # demos) use the skill's long-rollout setting, a 30-latent window with 3 sink entries, so memory stays bounded
    FRAMES=$(python -c "import json, sys; print(json.load(open(sys.argv[1])).get('num_frames', 0))" "$SPEC_PATH")
    if [ "$FRAMES" -gt 121 ]; then HISTORY=(--kv-cache-inference-size 30 --attention-sink-size 3)
    else HISTORY=(--kv-cache-inference-size 0 --attention-sink-size 0); fi
    CMD=(python -m cosmos_framework.scripts.inference -i "$SPEC_PATH" -o "$OUT"
         --checkpoint-path "$CKPT" --config-file "$CKPT/config.json" --credential-path ""
         --experiment-overrides model.config.tokenizer.bucket_name=
           model.config.tokenizer.object_store_credential_path_pretrained= "model.config.tokenizer.vae_path=$VAE"
           model.config.vlm_config.tokenizer.config_variant=hf
           "model.config.vlm_config.tokenizer.pretrained_model_name=$TOK"
           model.config.vlm_config.pretrained_weights.enabled=False model.config.teacher_forcing_frames_per_chunk=1
           model.config.kv_cache_dtype=null
         --defaults-file "$SKILL/assets/sample_args.json" --autoregressive=True
         --cp-size 1 --cfgp-size 1 --dp-shard-size 1 --dp-replicate-size 1
         --seed 2025 --num-outputs 1 --max-num-seqs 1 --num-steps 4 --guidance 1 --control-guidance 1
         "${HISTORY[@]}"
         --no-use-torch-compile --no-use-cuda-graphs --no-condition-stream-encode --no-diffusion-cache
         --prompt-upsampling=False)
    ;;
  *) echo "unknown COSMOS_MODEL $MODEL (Cosmos3-Nano or Cosmos3-Nano-Sim-Transfer)"; exit 1 ;;
esac

rm -f "$MEM"
start=$(date +%s)
"${CMD[@]}" > "$LOG" 2>&1 &
PID=$!
while kill -0 $PID 2>/dev/null; do
  avail=$(free -g | awk '/Mem:/{print $7}')
  echo "$(date +%T) available_GiB=$avail" >> "$MEM"
  if [ "$avail" -lt "$MIN_FREE_GIB" ]; then echo "$(date +%T) LOW MEMORY - stopping run" >> "$MEM"; kill $PID; fi
  sleep 10
done
wait $PID
status=$?
echo "exit $status after $(( $(date +%s) - start )) s ($MODEL)" >> "$LOG"
echo "exit $status after $(( $(date +%s) - start )) s ($MODEL); log: $LOG"
