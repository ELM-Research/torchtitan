CHECKPOINT="/p01/whan/torchtitan/outputs/orah_train/run.MtXJU686/sft2/checkpoint/step-12735"
NUM_SEEDS=3
TEMPERATURE=1.0

ORAH_MODEL=9B python -m torchtitan.experiments.orah.evaluate "$CHECKPOINT" \
  --num-seeds "$NUM_SEEDS" --temperature "$TEMPERATURE" --benchmark cot
