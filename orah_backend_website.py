"""Run from TorchTitan with the same DCP checkpoint used by Orah evaluation."""

import argparse
import os
from pathlib import Path
import threading
import time

import torch
from huggingface_hub import snapshot_download

from website_server import DEFAULT_PORTS, LEADS, read_ecg, serve


@torch.inference_mode()
<<<<<<< HEAD
def _generate(model, *, tokenizer, prompt, ecg, device, max_new_tokens):
=======
def _generate(model, *, tokenizer, prompt, ecg, device, max_new_tokens,
              emit=None, base_tokens=0, cancel=None):
>>>>>>> 349e9a73782217df47353016afdf1dd3ad0eb5bd
    from torchtitan.models.common.multimodal import build_vision_bank_indices, gather_vision_embeds

    prompt_ids = tokenizer.encode(prompt, add_bos=False, add_eos=False)
    remaining = model.config.max_context_length - len(prompt_ids)
    if remaining <= 0:
        raise ValueError("Token limit reached. Restart the conversation to continue.")
    budget = min(max_new_tokens, remaining)
    tokens_T = torch.tensor(prompt_ids, device=device)
    if ecg is not None:
        if prompt_ids.count(model.config.ecg_token_id) != model.config.vision_encoder.num_ecg_tokens:
            raise ValueError("Incorrect number of ECG placeholders.")
        inputs_TD = gather_vision_embeds(
            model.tok_embeddings(tokens_T),
            vision_bank_VD=model.vision_encoder(torch.as_tensor(ecg, device=device).unsqueeze(0)),
            vision_bank_indices_T=build_vision_bank_indices(tokens_T, placeholder_id=model.config.ecg_token_id),
        )
    else:
        inputs_TD = model.tok_embeddings(tokens_T)
    stop_ids = {tokenizer.eos_id, tokenizer.token_to_id("<|im_end|>")}
    positions_T = torch.arange(len(prompt_ids) + budget, device=device)
    generated = []
<<<<<<< HEAD
    torch.cuda.synchronize(device)
    started = time.monotonic()
    for _ in range(budget):
=======
    emitted, in_answer = 0, False
    torch.cuda.synchronize(device)
    started = time.monotonic()
    for _ in range(budget):
        if cancel and cancel.is_set():
            raise InterruptedError
>>>>>>> 349e9a73782217df47353016afdf1dd3ad0eb5bd
        step_positions_T = positions_T[: len(inputs_TD)]
        hidden_TD = model.forward_embeddings(
            inputs_TD, step_positions_T, model._get_attention_metadata(step_positions_T),
        )
        next_id = model.lm_head(hidden_TD[-1]).argmax()
        token = next_id.item()
        if token in stop_ids:
            break
        generated.append(token)
<<<<<<< HEAD
=======
        if emit:
            text = tokenizer.decode(generated, skip_special_tokens=False).rstrip("\ufffd")
            if (idx := text.rfind("<")) != -1 and ">" not in text[idx:] and len(text) - idx <= 10:
                text = text[:idx]
            before, closed, _ = text.partition("</think>")
            think = before.partition("<answer>")[0].removeprefix("<think>").lstrip("\n")
            if len(think) > emitted:
                emit({"type": "delta", "text": think[emitted:]})
                emitted = len(think)
            if (closed or "<answer>" in before) and not in_answer:
                in_answer = True
                emit({"type": "status", "text": "Writing answer…"})
            if len(generated) == 1 or len(generated) % 8 == 0:
                dt = time.monotonic() - started
                emit({"type": "usage", "tokens": base_tokens + len(prompt_ids) + len(generated),
                      "tokens_per_sec": round(len(generated) / dt, 1) if dt > 0 else None})
>>>>>>> 349e9a73782217df47353016afdf1dd3ad0eb5bd
        inputs_TD = torch.cat((inputs_TD, model.tok_embeddings(next_id[None])))
    torch.cuda.synchronize(device)
    elapsed = time.monotonic() - started
    tps = round(len(generated) / elapsed, 1) if elapsed > 0 and generated else None
    return tokenizer.decode(generated, skip_special_tokens=False).strip(), len(prompt_ids) + len(generated), tps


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
    from torchtitan.experiments.orah.data import (
        ECG_TOKEN,
        OrahTokenizer,
        _SYSTEM_PROMPT,
        prepare_sft_messages,
    )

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

    max_tokens = model.config.max_context_length
    lock = threading.Lock()
<<<<<<< HEAD
=======
    cancel = threading.Event()
>>>>>>> 349e9a73782217df47353016afdf1dd3ad0eb5bd
    session = {"visible": [], "raw": [], "signal": None, "tokens": 0}

    def info():
        return {"tokens": session["tokens"], "max_tokens": max_tokens}

    def reset():
<<<<<<< HEAD
        with lock:
            session.update(visible=[], raw=[], signal=None, tokens=0)

    def chat(messages, kind, raw):
        with lock:
            continuing = len(messages) > 1 and session["visible"] == messages[:-1]
            raw_replies = list(session["raw"]) if continuing else []
=======
        cancel.set()
        with lock:
            session.update(visible=[], raw=[], signal=None, tokens=0)

    def chat(messages, kind, raw, emit=None):
        with lock:
            cancel.clear()
            continuing = len(messages) > 1 and session["visible"] == messages[:-1]
            raw_replies = list(session["raw"]) if continuing else []
            base_tokens = session["tokens"] if continuing else 0
>>>>>>> 349e9a73782217df47353016afdf1dd3ad0eb5bd
            if kind == "xml":
                signal = session["signal"] if continuing and session["signal"] is not None else read_ecg(raw, 250, target_length=encoder.segment_length)
                if signal.shape != (encoder.num_leads, encoder.segment_length):
                    raise ValueError(f"Expected ECG shape ({encoder.num_leads}, {encoder.segment_length}), got {signal.shape}.")
                history = prepare_sft_messages(messages, num_ecg_tokens=encoder.num_ecg_tokens)
            elif kind is None:
                signal = None
                history = [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    *[{"role": m["role"], "content": m["content"].replace(ECG_TOKEN, "")} for m in messages],
                ]
            else:
                raise ValueError("Orah only supports 12-lead ECG XML or text.")

            reply_idx = 0
            for message in history:
                if message["role"] == "assistant":
                    if reply_idx < len(raw_replies):
                        message["content"] = raw_replies[reply_idx]
                    message["reasoning_content"] = ""
                    reply_idx += 1

            prompt = tokenizer.apply_chat_template(
                history, add_generation_prompt=True, enable_thinking=True
            ).removesuffix("<think>\n")
<<<<<<< HEAD
            response, total_tokens, tps = _generate(
                model, tokenizer=tokenizer, prompt=prompt, ecg=signal,
                device=device, max_new_tokens=1024,
=======
            response, turn_tokens, tps = _generate(
                model, tokenizer=tokenizer, prompt=prompt, ecg=signal,
                device=device, max_new_tokens=1024,
                emit=emit, base_tokens=base_tokens, cancel=cancel,
>>>>>>> 349e9a73782217df47353016afdf1dd3ad0eb5bd
            )
            _, answer = evaluate._split_response(response)
            if not answer or ("<answer>" in response and "</answer>" not in response):
                raise RuntimeError("Orah did not finish its answer.")
<<<<<<< HEAD
=======
            total_tokens = base_tokens + turn_tokens
>>>>>>> 349e9a73782217df47353016afdf1dd3ad0eb5bd
            session.update(
                visible=[*messages, {"role": "assistant", "content": answer}],
                raw=[*raw_replies, response.replace(ECG_TOKEN, "")],
                signal=signal,
                tokens=total_tokens,
            )
            return {"answer": answer, "tokens": total_tokens, "max_tokens": max_tokens, "tokens_per_sec": tps}

    serve("orah", chat, port=args.port, host=args.host, info=info, reset=reset)


if __name__ == "__main__":
    main()
