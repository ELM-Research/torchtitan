"""Run from TorchTitan with the same DCP checkpoint used by Orah evaluation."""

import argparse
import os
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from website_server import DEFAULT_PORTS, LEADS, read_ecg, serve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--model", choices=("4B", "9B"), default=os.getenv("ORAH_MODEL", "4B"))
    parser.add_argument("--host", default=os.getenv("ORAH_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("ORAH_PORT", DEFAULT_PORTS["orah"])))
    args = parser.parse_args()
    checkpoint = args.checkpoint.expanduser()
    if not (checkpoint / ".metadata").is_file():
        parser.error("Expected a TorchTitan checkpoint/step-N directory.")
    if not torch.cuda.is_available():
        parser.error("Orah requires a CUDA GPU.")

    from torchtitan.experiments.orah import evaluate
    from torchtitan.experiments.orah.data import OrahTokenizer, prepare_sft_messages

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    path = os.getenv("ORAH_TOKENIZER") or snapshot_download(
        f"Qwen/Qwen3.5-{args.model}-Base",
        allow_patterns=["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"],
    )
    tokenizer = OrahTokenizer.Config().build(tokenizer_path=path)
    model = evaluate._load_model(
        checkpoint, flavor=args.model, tokenizer=tokenizer,
        device=device, max_context_length=8192 + 1024,
    )
    encoder = model.config.vision_encoder
    if encoder.num_leads != len(LEADS):
        raise RuntimeError(f"Orah encoder expects {encoder.num_leads} leads, got {len(LEADS)}.")

    def chat(messages, kind, raw):
        if kind != "xml":
            raise ValueError("Orah requires a 12-lead ECG XML file.")
        signal = read_ecg(raw, 250, target_length=encoder.segment_length)
        if signal.shape != (encoder.num_leads, encoder.segment_length):
            raise ValueError(
                f"Expected ECG shape ({encoder.num_leads}, {encoder.segment_length}), "
                f"got {signal.shape}."
            )
        history = prepare_sft_messages(
            messages, num_ecg_tokens=encoder.num_ecg_tokens
        )
        for message in history:
            if message["role"] == "assistant":
                message["reasoning_content"] = ""
        prompt = tokenizer.apply_chat_template(
            history, add_generation_prompt=True, enable_thinking=True
        ).removesuffix("<think>\n")
        response = evaluate._generate(
            model, tokenizer=tokenizer, prompt=prompt, ecg=signal, ecg_path="ECG",
            device=device, max_new_tokens=1024, temperature=None,
        )
        _, answer = evaluate._split_response(response)
        if not answer or ("<answer>" in response and "</answer>" not in response):
            raise RuntimeError("Orah did not finish its answer.")
        return answer

    serve("orah", chat, port=args.port, host=args.host)


if __name__ == "__main__":
    main()
