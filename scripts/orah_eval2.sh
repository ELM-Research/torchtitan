CHECKPOINT="/batch_data/run.M78A9rt8/sft2/checkpoint/step-12735/"
NUM_SEEDS=1
TEMPERATURE=1.0

ORAH_MODEL=4B python -m torchtitan.experiments.orah.evaluate "$CHECKPOINT" \
  --num-seeds "$NUM_SEEDS" --temperature "$TEMPERATURE" --benchmark cot
