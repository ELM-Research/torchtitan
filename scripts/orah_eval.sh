CHECKPOINT="/path/to/checkpoint/step-1000"
NUM_SEEDS=3
TEMPERATURE=1.0

ORAH_MODEL=4B python -m torchtitan.experiments.orah.evaluate "$CHECKPOINT" \
  --num-seeds "$NUM_SEEDS" --temperature "$TEMPERATURE"
