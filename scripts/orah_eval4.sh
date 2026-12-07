CHECKPOINT="/batch_data/run.M78A9rt8/sft2/checkpoint/step-12735/"
# ECG_ROOT="/p01/whan/data/mimic_iv_ecg"
ECG_ROOT="/p01/whan/data/ptb_xl"
BENCHMARK="/p01/whan/test/ECG-Language-Models/ecg-reasoning-benchmark"

ORAH_MODEL=4B python -m torchtitan.experiments.orah.evaluate "$CHECKPOINT" \
  --benchmark reasoning --benchmark-data "$BENCHMARK/data" --dataset ptbxl --ecg-base-dir "$ECG_ROOT"
