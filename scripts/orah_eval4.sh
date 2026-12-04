CHECKPOINT="/batch_data/run.M78A9rt8/sft2/checkpoint/step-12735/"
ECG_ROOT="/p01/whan/data/mimic_iv"
BENCHMARK="/p01/whan/test/ECG-Language-Models/ecg-reasoning-benchmark"

ORAH_MODEL=4B python -m torchtitan.experiments.orah.evaluate "$CHECKPOINT" \
  --benchmark reasoning --benchmark-data "$BENCHMARK/data" --dataset mimic_iv_ecg --ecg-base-dir "$ECG_ROOT"
