"""Produce answer.csv from the original Avito test.csv and the frozen ensemble."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

from src.ensemble import predict_prices
from src.llm import score_selector
from src.rubert import VERTICALS, build_shortlists

MODELS = Path(__file__).resolve().parent / "models"
NONE = "NONE"
ANSWER_FIELDS = ("chat_id", "target_price")
CHAT_FIELDS = ("chat_id", "vertical", "payload")


@dataclass(frozen=True)
class Message:
    side: bool
    text: str


@dataclass(frozen=True)
class Chat:
    chat_id: str
    vertical: str
    messages: tuple[Message, ...]


def _read_rows(path, fields, *, ordered=False):
    with open(path, encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if (tuple(header) != fields if ordered else sorted(header) != sorted(fields)):
            raise ValueError(f"{path}: invalid header {header!r}")
        for row in reader:
            if len(row) != len(fields):
                raise ValueError(f"{path}:{reader.line_num}: wrong column count")
            yield dict(zip(header, row, strict=True))


def validate_price(price):
    if not isinstance(price, str) or not price.strip() or price.strip().lower() in {"null", "nan"}:
        raise ValueError("invalid price")


def read_chats(path):
    chats = []
    seen = set()
    for row in _read_rows(path, CHAT_FIELDS):
        chat_id = row["chat_id"]
        try:
            if not chat_id or chat_id in seen:
                raise ValueError("empty or duplicate id")
            if row["vertical"] not in VERTICALS:
                raise ValueError("unknown vertical")
            payload = json.loads(row["payload"])
            if not isinstance(payload, list):
                raise ValueError("payload is not an array")
            messages = []
            for item in payload:
                if (not isinstance(item, dict) or type(item.get("side")) is not bool
                        or not isinstance(item.get("text"), str)):
                    raise ValueError("invalid message role or text")
                messages.append(Message(item["side"], item["text"]))
        except ValueError as exc:
            raise ValueError(f"{path}: chat {chat_id!r}: {exc}") from exc
        seen.add(chat_id)
        chats.append(Chat(chat_id, row["vertical"], tuple(messages)))
    return chats


def check_ids(expected, predictions):
    if set(expected) != set(predictions):
        raise ValueError("prediction ids do not match expected ids")


def read_answers(path, expected_ids):
    predictions = {}
    for row in _read_rows(path, ANSWER_FIELDS, ordered=True):
        chat_id, price = row["chat_id"], row["target_price"]
        if not chat_id or chat_id in predictions:
            raise ValueError("empty or duplicate prediction id")
        validate_price(price)
        predictions[chat_id] = price
    check_ids(expected_ids, predictions)
    return predictions


def write_answers(path, chats, predictions):
    path = Path(path)
    ids = [chat.chat_id for chat in chats]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate expected id")
    check_ids(ids, predictions)
    for chat in chats:
        price = predictions[chat.chat_id]
        validate_price(price)
        if price != NONE and not any(price in msg.text for msg in chat.messages if not msg.side):
            raise ValueError(f"chat {chat.chat_id!r}: price absent from buyer messages")
    # QUOTE_ALL would also quote the required literal header. A CRLF dialect
    # on the data rows quotes either newline character, even a lone CR.
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(",".join(ANSWER_FIELDS) + "\n")
            buffer = StringIO(newline="")
            writer = csv.writer(buffer)
            for chat_id in ids:
                buffer.seek(0)
                buffer.truncate()
                writer.writerow((chat_id, predictions[chat_id]))
                stream.write(buffer.getvalue()[:-2] + "\n")
        if read_answers(temp, ids) != predictions:
            raise ValueError("CSV round-trip failed")
        digest = hashlib.sha256(temp.read_bytes()).hexdigest()
        os.replace(temp, path)
        return digest
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def run(source, output):
    if source.resolve() == output.resolve():
        raise ValueError("The input and output paths must be different")
    chats = read_chats(source)
    if len(chats) != 3349:
        raise ValueError(f"Expected 3349 test chats, got {len(chats)}")
    config = json.loads((MODELS / "config.json").read_text(encoding="utf-8"))
    for name, expected in config["sha256"].items():
        with (MODELS / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Incorrect weights: {name}. Run git lfs pull.")
    print(f"RuBERT: ranking candidates in {len(chats)} chats", flush=True)
    shortlists = build_shortlists(chats, config["rubert"], MODELS / "final.safetensors")
    adapters = MODELS / "ensemble"
    gemma = score_selector("gemma", config["gemma"], adapters / "gemma", chats, shortlists)
    qwen = score_selector("qwen", config["qwen"], adapters / "qwen", chats, shortlists)
    answers = predict_prices(chats, shortlists, gemma, qwen, config, adapters / "catboost.cbm")
    output.parent.mkdir(parents=True, exist_ok=True)
    checksum = write_answers(output, chats, answers)
    print(f"{output}: {len(answers)} rows, {sum(x != NONE for x in answers.values())} prices")
    print(f"SHA-256: {checksum}")
    if checksum != config["answer_sha256"]:
        print("WARNING: CSV differs from the submission. Check row order, library versions and GPU kernels.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("test.csv"))
    parser.add_argument("--output", type=Path, default=Path("answer.csv"))
    args = parser.parse_args()
    run(args.input, args.output)
