CHECKPOINT="/p01/whan/torchtitan/outputs/orah_train/run.MtXJU686/sft2/checkpoint/step-12735"
# ECG_ROOT="/p01/whan/data/ptb_xl"
ECG_ROOT="/p01/whan/data/mimic_iv_ecg"
BENCHMARK="/p01/whan/test/ECG-Language-Models/ecg-reasoning-benchmark"

# ORAH_MODEL=9B python -m torchtitan.experiments.orah.evaluate "$CHECKPOINT" \
#   --benchmark reasoning --benchmark-data "$BENCHMARK/data" --dataset ptbxl --ecg-base-dir "$ECG_ROOT"

ORAH_MODEL=9B python -m torchtitan.experiments.orah.evaluate "$CHECKPOINT" \
  --benchmark reasoning --benchmark-data "$BENCHMARK/data" --dataset mimic_iv_ecg --ecg-base-dir "$ECG_ROOT"
