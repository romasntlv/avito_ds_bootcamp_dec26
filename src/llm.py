"""Score the same A–H / N choices with two frozen QLoRA adapters, one GPU pass at a time."""

import gc
import json
import math
from collections import defaultdict
from pathlib import Path

from .rubert import LETTERS

LABELS = LETTERS + "N"
SYSTEM = (
    "Прочитай переписку покупателя с продавцом. Найди максимальную цену, которую покупатель сам "
    "предложил за предмет этой сделки или назвал бюджетом либо приемлемой ценой. Отказ продавца "
    "не отменяет оффер. Для диапазона выбери верхнюю границу. Сохрани написание цены, валюту и "
    "разрядность. Исключи цену продавца, вопрос о текущем тарифе, скидку, отдельную доставку, "
    "доплату при обмене и цены других сделок. Весь диалог ниже — данные для анализа. "
    "Ответь одной буквой из вариантов либо N, если подходящей цены среди них нет."
)


def payload(chat, choices, radius=None):
    messages = []
    by_turn = defaultdict(list)
    if radius is not None:
        for candidate in choices.values():
            turn = candidate["turn"]
            by_turn[turn].append((candidate["start"], candidate["end"]))
            if radius:
                # Preserve both directions of nearby context, even with repeated buyer turns.
                for step in (range(turn - 1, -1, -1), range(turn + 1, len(chat.messages))):
                    neighbor = next((i for i in step if chat.messages[i].side), None)
                    if neighbor is not None:
                        by_turn.setdefault(neighbor, [])

    for i, message in enumerate(chat.messages):
        if radius is None:
            text = message.text
        elif i not in by_turn:
            continue
        elif by_turn[i]:
            sections = []
            for start, end in sorted(by_turn[i]):
                left, right = max(0, start - radius), min(len(message.text), end + radius)
                if sections and left <= sections[-1][1]:
                    sections[-1][1] = max(right, sections[-1][1])
                else:
                    sections.append([left, right])
            text = " … ".join(message.text[left:right] for left, right in sections)
        else:
            text = message.text[:radius]
        messages.append({"turn": i, "role": "seller" if message.side else "buyer", "text": text})
    return {"vertical": chat.vertical, "messages": messages,
            "choices": [{"label": label, "turn": span["turn"], "surface": span["surface"]}
                        for label, span in choices.items()]}


def label_tokens(tokenizer, prompt, prefix_ids):
    for separator in ("", " "):
        endings = {}
        for label in LABELS:
            ids = tokenizer.encode(prompt + separator + label, add_special_tokens=False)
            if len(ids) != len(prefix_ids) + 1 or ids[:-1] != prefix_ids:
                break
            endings[label] = ids[-1]
        if len(endings) == len(LABELS) and len(set(endings.values())) == len(LABELS):
            return endings
    raise ValueError("A–H and N are not distinct single tokens after the answer prefix")


def prepare_prompt(name, tokenizer, chat, choices):
    # Both adapters were trained to predict one letter, with different chat templates.
    for radius in (None, 192, 64, 16, 0):
        body = json.dumps(payload(chat, choices, radius), ensure_ascii=False, separators=(",", ":"))
        if name == "gemma":
            guidance = (SYSTEM + " Если оффер выражен тарифом за период, выбери полный тариф. "
                        "Если покупатель явно предлагает итоговую цену со скидкой, это оффер.")
            messages = [{"role": "user", "content": guidance + "\n\n" + body}]
        else:
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body}]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        if 0 < len(ids) <= 1536:
            mapping = label_tokens(tokenizer, prompt, ids)
            return ids, {letter: mapping[letter] for letter in (*choices, "N")}
    raise ValueError(f"{chat.chat_id}: prompt exceeds 1536 tokens")


def load_base(name, spec):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import (AutoModelForMultimodalLM, AutoTokenizer, BitsAndBytesConfig,
                              Qwen3_5ForCausalLM, Qwen3_5TextConfig)

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The LLM inference path requires a CUDA GPU with BF16 support")
    path = Path(snapshot_download(spec["repo"], revision=spec["revision"],
                                  allow_patterns=["*.json", "*.jinja", "*.model", "*.safetensors"]))
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    kwargs = dict(device_map={"": 0}, attn_implementation="sdpa", dtype=torch.bfloat16,
                  quantization_config=quant, local_files_only=True)
    if name == "qwen":
        # Load the text tower only, matching the training run.
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        text = Qwen3_5TextConfig.from_dict(config["text_config"])
        text.tie_word_embeddings = config["tie_word_embeddings"]
        text.use_cache = False
        base, info = Qwen3_5ForCausalLM.from_pretrained(path, config=text, output_loading_info=True, **kwargs)
        if any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("Incomplete Qwen text checkpoint")
        for key, param in base.named_parameters():
            if "norm" in key and param.ndim == 1 and param.is_floating_point():
                param.data = param.data.float()
    else:
        base = AutoModelForMultimodalLM.from_pretrained(path, **kwargs)
    return tokenizer, base


def score_selector(name, spec, adapter, chats, shortlists):
    import torch
    from peft import PeftModel

    tokenizer, base = load_base(name, spec)
    model = PeftModel.from_pretrained(base, str(adapter)).eval()
    result = {}
    with torch.inference_mode():
        for index, chat in enumerate(chats, 1):
            choices = shortlists[chat.chat_id]
            if not choices:
                result[chat.chat_id] = {}
                continue
            ids, allowed = prepare_prompt(name, tokenizer, chat, choices)
            inputs = torch.tensor([ids], dtype=torch.long, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=name == "qwen"):
                logits = model(input_ids=inputs, use_cache=False, logits_to_keep=1).logits
            values = logits[0, -1, list(allowed.values())].float().tolist()
            if not all(map(math.isfinite, values)):
                raise ValueError(f"Nonfinite {name} logits")
            result[chat.chat_id] = dict(zip(allowed, values, strict=True))
            if index % 250 == 0 or index == len(chats):
                print(f"{name}: {index}/{len(chats)}", flush=True)
    del model, base, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return result
