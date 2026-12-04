# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Adapt Orah's waveform input and prompts to ECG-Reasoning-Benchmark."""

import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from ecg_reasoning_benchmark.inference import Inferencer
from ecg_reasoning_benchmark.models import BaseModel, register_model
from scipy.interpolate import interp1d
from tqdm import tqdm

from torchtitan.experiments.orah.data import ECG_TOKEN


_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_ANSWER_ONLY = (
    "Your response must be **ONLY** the full text of the selected option. Do not include any "
    "uncertainty, explanation, reasoning, or extra words."
)


@register_model("orah")
class _OrahReasoningModel(BaseModel):
    ecg_modality_base = "signal"

    def __init__(self, *, tokenizer, encoder, generate):
        self.tokenizer = tokenizer
        self.encoder = encoder
        self.generate = generate

    def get_response(self, conversation, *, ecg_path, **_):
        turns = conversation.get_turns_for_prompt()
        messages = [{"role": "system", "content": conversation.conversation[0]["text"]}]
        for turn in turns:
            if turn["role"] == "model":
                messages.append({"role": "assistant", "content": turn["text"]})
                continue
            question = turn["question"]
            intro = (
                "This question may have multiple correct answers from the following options:"
                if "select all possible leads" in question.lower()
                else "This question has one of the following options as the correct answer:"
            )
            options = "".join(f"- {option}\n" for option in turn["options"])
            content = f"Question: {question}\n\n{intro}\n{options}{_ANSWER_ONLY}"
            if "signal" in turn:
                content = ECG_TOKEN * self.encoder.num_ecg_tokens + "\n" + content
            messages.append({"role": "user", "content": content})

        prompt = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=True
        ).removesuffix("<think>\n")
        text = self.generate(prompt=prompt, ecg=turns[0]["signal"], ecg_path=ecg_path)
        if "</think>" in text and "<think>" not in text:
            text = "<think>\n" + text
        answer, think = _ANSWER.search(text), _THINK.search(text)
        if answer:
            text = answer.group(1)
        elif think:
            text = text[think.end() :]
        return re.sub(r"</?(?:think|answer)>", "", text).strip()


class _SignalInferencer(Inferencer):
    def get_ecg_signal(self, *args, **kwargs):
        ecg, sampling_rate, path = super().get_ecg_signal(*args, **kwargs)
        if sampling_rate != 500:
            raise ValueError(f"Expected 500 Hz ECG at {path}, got {sampling_rate} Hz")
        # Match the ELM adapter's cubic resampling and fixed-length waveform.
        signal = ecg.T.numpy()
        duration = len(signal) / 500
        source = np.linspace(0, duration, len(signal), endpoint=True)
        target = np.linspace(0, duration, len(signal) // 2, endpoint=True)
        resampled = interp1d(
            source,
            signal,
            kind="cubic",
            axis=0,
            bounds_error=False,
            fill_value="extrapolate",
        )(target)
        length = self.model.encoder.segment_length
        ecg = torch.from_numpy(resampled.T).to(torch.float32)[:, :length]
        return torch.nn.functional.pad(ecg, (0, length - ecg.shape[-1])), 250, path

    def visualize_ecg(self, ecg_signal, sampling_rate):
        return None


def evaluate_reasoning(
    *, samples, dataset, ecg_base_dir, output_dir, tokenizer, encoder, generate
):
    model = _OrahReasoningModel(tokenizer=tokenizer, encoder=encoder, generate=generate)
    inferencer = _SignalInferencer(model)
    dataset_dir = output_dir / inferencer.model_name / dataset
    for sample in tqdm(samples, desc=dataset):
        metadata = sample["metadata"]
        path = dataset_dir / metadata["target_dx"] / f"{metadata['id']}.json"
        if path.is_file():
            continue
        result = inferencer.inference(sample, str(ecg_base_dir))
        path.parent.mkdir(parents=True, exist_ok=True)
        # Publish only completed cases so reruns can resume without scoring partial JSON.
        with TemporaryDirectory(dir=path.parent) as directory:
            pending = Path(directory) / path.name
            pending.write_text(json.dumps(result, indent=4), encoding="utf-8")
            pending.replace(path)
    print(f"Saved ECG-Reasoning predictions to {dataset_dir}", flush=True)
