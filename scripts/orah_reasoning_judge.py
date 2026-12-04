# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Judge saved Orah ECG-Reasoning predictions using the ELM benchmark settings."""

import argparse
import os
from functools import cache
from pathlib import Path

import pandas as pd
from ecg_reasoning_benchmark.evaluation import evaluate_results
from ecg_reasoning_benchmark.evaluators import Evaluator
from ecg_reasoning_benchmark.evaluators.gemini import prompt as JUDGE_PROMPT
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential


_JUDGE = "google/gemini-3-flash-preview"


class _OpenRouterEvaluator(Evaluator):
    def __init__(self):
        super().__init__(argparse.Namespace(use_builtin_metrics=False))
        self.name = _JUDGE.replace("/", "_")
        if not (api_key := os.environ.get("OPENROUTER_API_KEY")):
            raise ValueError("Set OPENROUTER_API_KEY before running the judge")
        self.client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")

    @cache
    @retry(
        wait=wait_exponential(multiplier=2, min=2, max=60), stop=stop_after_attempt(10)
    )
    def _judge(self, prompt):
        response = self.client.chat.completions.create(
            model=_JUDGE,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        verdict = (response.choices[0].message.content or "").strip().upper()
        first_line = verdict.split("\n", 1)[0]
        if "TRUE" in first_line or "FALSE" in first_line:
            verdict = first_line
        return "TRUE" in verdict

    def validate(self, question, gt, model_response, question_type, **kwargs):
        if question_type.endswith("grounding"):
            gt = ", ".join(gt)
        return self._judge(JUDGE_PROMPT.format(question, gt, model_response))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results", type=Path, help="ECG-Reasoning-Benchmark output directory"
    )
    parser.add_argument("--dataset", choices=("ptbxl", "mimic_iv_ecg"), required=True)
    parser.add_argument("--save-dir", type=Path, required=True)
    args = parser.parse_args()

    judge = _OpenRouterEvaluator()
    scores = evaluate_results(str(args.results), "orah", args.dataset, judge)
    output_dir = args.save_dir / judge.name / args.dataset
    output_dir.mkdir(parents=True, exist_ok=True)
    for diagnosis, rows in scores.items():
        pd.DataFrame(rows).to_csv(output_dir / f"{diagnosis}.csv", index=False)
    print(f"Saved ECG-Reasoning scores to {output_dir}")


if __name__ == "__main__":
    main()
