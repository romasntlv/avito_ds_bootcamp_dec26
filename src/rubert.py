"""Extract buyer spans, rank them with RuBERT and assign a stable letter to each option."""

import hashlib
import re
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

VERTICALS = ("Goods", "Transport", "Realty", "Services")
LETTERS = "ABCDEFGH"
H = r"[ \t\u00a0\u202f]"
N = rf"(?:\d{{1,3}}(?:{H}+\d{{3}}(?!\d))+|\d+)(?:[.,]\d+)*"
R = r"руб(?:лей|ля|ль)?\.?|р\.?|₽"
U = (rf"тысяч(?:ами|ах|ам|ей|и|а|у)?|тыщ(?:и|а|у)?|тыс\.?|т\.?{H}*р\.?|тр|"
     rf"[кk]{{2}}|[кkт]|млн\.?|миллион(?:ов|а)?|лям(?:ов|а)?|сот(?:ен|ни|ня)|{R}")
PRICE = re.compile(rf"(?<!\d)({N})(?:{H}*({U})(?![а-яёa-z])"
                   rf"(?:{H}*({R})(?![а-яёa-z]))?)?", re.I)
MASK = re.compile(r"<[^<>\n]*>|\\u[0-9a-fA-F]{4}")
SPACES = re.compile(H)
PREFIX = re.compile(r"(?:за|до|максимум)(?=\s|\d)", re.IGNORECASE)
ABBREVIATION = re.compile(r"(?<=\d|\s)(?:р|руб|т\.?\s*р|млн|тыс)\.$", re.IGNORECASE)
RANGE_SEPARATOR = re.compile(r"\s*[-–—]\s*|\s+до\s+", re.IGNORECASE)
FROM = re.compile(r"\bот\s+$", re.IGNORECASE)
GROUPED_DOTS = re.compile(r"\d{1,3}(?:\.\d{3}){2,}")
AMBIGUOUS_DOT = re.compile(r"\d+\.\d{3}")


def masked_text(text):
    return MASK.sub(lambda match: " " * len(match[0]), text)


def multiplier(unit):
    unit = unit.lower()
    if unit.startswith(("млн", "миллион", "лям")) or re.fullmatch(r"[кk]{2}", unit):
        return 10**6
    if unit.startswith(("т", "к", "k")):
        return 10**3
    if unit.startswith("сот"):
        return 100
    return 1


def _range_value(number, unit):
    if SPACES.search(number) and ("." in number or "," in number):
        return None
    number = SPACES.sub("", number)
    if GROUPED_DOTS.fullmatch(number):
        number = number.replace(".", "")
    if (number.count(".") + number.count(",") > 1
            or multiplier(unit) == 1 and AMBIGUOUS_DOT.fullmatch(number)):
        return None
    return Decimal(number.replace(",", ".")) * multiplier(unit)


@dataclass(frozen=True, order=True)
class Span:
    turn: int
    start: int
    end: int

    def surface(self, chat):
        return chat.messages[self.turn].text[self.start:self.end]


@dataclass(frozen=True)
class Range:
    full: tuple[int, int]
    endpoints: tuple[tuple[int, int], tuple[int, int]]
    upper: tuple[int, int]


def point_variants(text, bounds):
    start, end = bounds
    if end > start and text[end - 1] == "." and ABBREVIATION.search(text[start:end]):
        return (bounds, (start, end - 1))
    return (bounds,)


class Turn:
    def __init__(self, text):
        self.text = text
        self.view = masked_text(text)
        # Prefix counts make a mask-intersection check constant time.
        self.mask = [0] * (len(text) + 1)
        covered = set(i for m in MASK.finditer(text) for i in range(*m.span()))
        if covered:
            for i in range(len(text)):
                self.mask[i + 1] = self.mask[i] + (i in covered)
        self.prices = tuple(PRICE.finditer(self.view))
        self.ranges = self._find_ranges()
        self.full_ranges = {}
        self.lower = set()
        for item in self.ranges:
            for _, end in point_variants(text, item.full):
                tail = (item.full[0], end)
                self.full_ranges[tail] = item.upper
                numeric_start = item.endpoints[0][0]
                self.full_ranges[numeric_start, end] = item.upper
            for endpoint in item.endpoints:
                if endpoint != item.upper:
                    self.lower.update(point_variants(text, endpoint))

    def _find_ranges(self):
        ranges = []
        for left, right in zip(self.prices, self.prices[1:]):
            separator = RANGE_SEPARATOR.fullmatch(self.view[left.end():right.start()])
            if separator is None or self.mask[right.end()] != self.mask[left.start()]:
                continue
            prefix = FROM.search(self.view, 0, left.start())
            uses_do = "до" in separator[0].lower()
            if uses_do and prefix is None:
                continue
            left_unit, right_unit = left[2] or right[2] or "", right[2] or left[2] or ""
            left_value, right_value = _range_value(left[1], left_unit), _range_value(right[1], right_unit)
            if left_value is None or right_value is None:
                continue
            upper = left if left_value > right_value else right
            start = prefix.start() if uses_do else left.start()
            ranges.append(Range((start, right.end()), (left.span(), right.span()), upper.span()))
        return ranges

    def rejection(self, start, end):
        text = self.text
        if not 0 <= start < end <= len(text):
            return "boundary"
        if self.mask[end] != self.mask[start]:
            return "masked"
        if ((start and text[start - 1].isdigit() and text[start].isdigit())
                or (end < len(text) and text[end - 1].isdigit() and text[end].isdigit())):
            return "rejected_inside_number"
        if (start, end) in self.full_ranges or (start, end) in self.lower:
            return "range"
        if self.trim(start, end) != (start, end):
            return "boundary"
        return None

    def trim(self, start, end):
        text = self.text
        while start < end:
            if text[start].isspace():
                start += 1
            elif (prefix := PREFIX.match(text, start, end)) is not None:
                start = prefix.end()
            else:
                break
        while start < end:
            last = text[end - 1]
            if last.isspace() or last in '?,:;!)]}»”"’\'':
                end -= 1
            elif last == "." and not ABBREVIATION.search(text, start, end):
                end -= 1
            else:
                break
        return start, end

    def normalize(self, start, end):
        bounds = self.trim(start, end)
        bounds = self.full_ranges.get(bounds, bounds)
        return bounds if self.rejection(*bounds) is None else None


BODY = 380
STEP = 252
ROLE = {False: "[B]", True: "[S]"}
VERTICAL_MARKERS = {vertical: f"[V_{vertical}]" for vertical in VERTICALS}


@dataclass(frozen=True)
class Token:
    id: int
    turn: int | None = None
    side: bool | None = None
    start: int | None = None
    end: int | None = None


@dataclass(frozen=True)
class WindowCandidate:
    span: Span
    first: int
    last: int
    start_shift: int
    end_shift: int


class WindowEncoder:
    def __init__(self, tokenizer):
        if not tokenizer.is_fast:
            raise ValueError("fast tokenizer required for character offsets")
        self.text_tokenizer = tokenizer
        self.tokenizer = deepcopy(tokenizer)
        markers = [*VERTICAL_MARKERS.values(), *ROLE.values()]
        # Transformers 4 and 5 expose different names for extra special tokens.
        key = ("extra_special_tokens" if hasattr(self.tokenizer, "extra_special_tokens")
               else "additional_special_tokens")
        self.tokenizer.add_special_tokens({key: markers})
        self.marker_ids = {marker: self.tokenizer.convert_tokens_to_ids(marker) for marker in markers}
        if (len(set(self.marker_ids.values())) != len(markers)
                or self.tokenizer.unk_token_id in self.marker_ids.values()):
            raise ValueError("special marker registration failed")

    @classmethod
    def load(cls, path):
        from transformers import AutoTokenizer

        return cls(AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True))

    def encode(self, chat):
        turns = {i: Turn(msg.text) for i, msg in enumerate(chat.messages)}
        if turns:
            encoded = self.text_tokenizer([turn.view for turn in turns.values()],
                                          add_special_tokens=False, return_offsets_mapping=True,
                                          verbose=False)
            encoded_turns = zip(encoded["input_ids"], encoded["offset_mapping"], strict=True)
        else:
            encoded_turns = ()
        tokens = []
        for i, (ids, offsets) in enumerate(encoded_turns):
            side = chat.messages[i].side
            tokens.append(Token(self.marker_ids[ROLE[side]], side=side))
            for token_id, (start, end) in zip(ids, offsets, strict=True):
                if not 0 <= start <= end <= len(chat.messages[i].text):
                    raise ValueError("tokenizer offset outside original text")
                tokens.append(Token(token_id, i, side, start, end))
        prefix = (Token(self.tokenizer.cls_token_id),
                  Token(self.marker_ids[VERTICAL_MARKERS[chat.vertical]]))
        suffix = (Token(self.tokenizer.sep_token_id),)
        windows = []
        for start in range(0, max(1, len(tokens)), STEP):
            body = tuple(tokens[start:start + BODY])
            role = ()
            if body and body[0].turn is not None:
                side = body[0].side
                role = (Token(self.marker_ids[ROLE[side]], side=side),)
            windows.append(prefix + role + body + suffix)
            if start + BODY >= len(tokens):
                break
        return turns, windows


def buyer_token_indices(window):
    indices = {}
    for i, token in enumerate(window):
        if token.turn is not None and not token.side and token.start < token.end:
            indices.setdefault(token.turn, []).append(i)
    return indices


class WindowTurn:
    def __init__(self, window, indices):
        self.window = window
        self.indices = indices
        self.starts = {}
        self.ends = {}
        for i in indices:
            token = window[i]
            for point in range(token.start, token.end):
                self.starts.setdefault(point, i)
                self.ends[point + 1] = i

    def candidate(self, span):
        first = self.starts.get(span.start)
        last = self.ends.get(span.end)
        if first is None or last is None or first > last:
            return None
        return WindowCandidate(span, first, last, span.start - self.window[first].start,
                               self.window[last].end - span.end)


def _bounds(window_turn, turn):
    for match in turn.prices:
        yield from point_variants(turn.text, match.span())
    for item in turn.ranges:
        yield from point_variants(turn.text, item.upper)
    indices = window_turn.indices
    tokens = window_turn.window
    for j, first in enumerate(indices):
        start = tokens[first].start
        for last in indices[j:j + 16]:
            end = tokens[last].end
            if end - start > 48:
                break
            yield start, end


def window_candidates(window, turns):
    for turn_id, indices in buyer_token_indices(window).items():
        turn = turns[turn_id]
        mapping = WindowTurn(window, indices)
        seen = set()
        for raw in _bounds(mapping, turn):
            bounds = turn.normalize(*raw)
            if bounds is None or bounds in seen:
                continue
            seen.add(bounds)
            candidate = mapping.candidate(Span(turn_id, *bounds))
            if candidate is not None:
                yield candidate


class SpanModel(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        width = encoder.config.hidden_size
        self.span_features = nn.Sequential(nn.Linear(3 * width + 3, 128),
                                           nn.GELU(), nn.Dropout(0.1))
        self.final_head = nn.Linear(128, 1)
        self.offer_head = nn.Linear(128, 1)
        self.null_head = nn.Linear(width, 1)

    def forward(self, input_ids, attention_mask, positions, boundaries):
        """Positions contain (window, first token, last token) for each span."""
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cls = hidden[:, 0]
        null = self.null_head(cls).squeeze(-1)
        final, offer = [], []
        for position_block, boundary_block in zip(positions.split(2048), boundaries.split(2048),
                                                   strict=True):
            window, first, last = position_block.unbind(dim=1)
            features = torch.cat((hidden[window, first], hidden[window, last],
                                  cls[window], boundary_block.to(hidden.dtype) / 48), dim=1)
            spans = self.span_features(features)
            final.append(self.final_head(spans).squeeze(-1) - null[window])
            offer.append(self.offer_head(spans).squeeze(-1))
        return torch.cat(final), torch.cat(offer)


@dataclass
class PackedChat:
    tokens: list
    features: list
    spans: tuple


def pack_chat(chat, encoder):
    turns, windows = encoder.encode(chat)
    candidates = [list(window_candidates(window, turns)) for window in windows]
    spans = tuple(sorted({c.span for cs in candidates for c in cs}))
    unique = {span: i for i, span in enumerate(spans)}
    tokens = [torch.tensor([token.id for token in window], dtype=torch.int32) for window in windows]
    features = [torch.tensor([
        (c.first, c.last, c.span.end - c.span.start, c.start_shift, c.end_shift, unique[c.span])
        for c in cs
    ], dtype=torch.int32).reshape(-1, 6) for cs in candidates]
    return PackedChat(tokens, features, spans)


def score_windows(model, chats, pad_id):
    # The reference pass used 16 chats and at most eight windows per model call.
    windows = [(i, ids, features)
               for i, chat in enumerate(chats)
               for ids, features in zip(chat.tokens, chat.features, strict=True)]
    parts = [[] for _ in chats]
    for start in range(0, len(windows), 8):
        chunk = windows[start:start + 8]
        ids = pad_sequence([ids for _, ids, _ in chunk], batch_first=True, padding_value=pad_id)
        lengths = torch.tensor([len(row) for _, row, _ in chunk])
        mask = torch.arange(ids.size(1))[None, :] < lengths[:, None]
        sizes = [len(features) for _, _, features in chunk]
        features = torch.cat([features for _, _, features in chunk])
        window_index = torch.repeat_interleave(torch.arange(len(chunk)), torch.tensor(sizes))
        positions = torch.cat((window_index[:, None], features[:, :2]), dim=1)
        final, offer = model(ids, mask, positions, features[:, 2:5])
        rows = torch.stack((final, offer), dim=1)
        for (chat_index, _, _), scores, keys in zip(
            chunk, rows.split(sizes), features[:, 5].long().split(sizes), strict=True
        ):
            parts[chat_index].append((scores, keys))
    return parts


def merge_logits(parts, unique_count):
    scores = torch.cat([scores for scores, _ in parts])
    keys = torch.cat([keys for _, keys in parts])
    final, offer = scores.unbind(dim=1)
    # For overlapping windows take both scores from the same occurrence.
    best = final.new_full((unique_count,), -torch.inf)
    best.scatter_reduce_(0, keys, final, reduce="amax", include_self=True)
    index = torch.arange(len(final), device=final.device)
    winners = index.new_full((unique_count,), len(final))
    eligible = torch.where(final == best[keys], index, len(final))
    winners.scatter_reduce_(0, keys, eligible, reduce="amin", include_self=True)
    return final[winners], offer[winners]


def top8(chat, spans, final, offer):
    seen = set()
    choices = []
    for i in sorted(range(len(spans)), key=lambda index: (-final[index], spans[index])):
        span = spans[i]
        message = chat.messages[span.turn]
        if message.side or not 0 <= span.start < span.end <= len(message.text):
            raise ValueError("invalid buyer span")
        surface = span.surface(chat)
        if surface in seen:
            continue
        seen.add(surface)
        choices.append({
            "rank": len(choices) + 1, "turn": span.turn, "start": span.start, "end": span.end,
            "surface": surface, "final": final[i], "offer": offer[i],
        })
        if len(choices) == 8:
            break
    return choices


def assign_letters(chat_id, candidates, seed=42):
    def key(candidate):
        rank = candidate["rank"]
        return hashlib.sha256(f"v2|{seed}|{chat_id}|{rank}".encode("utf-8")).digest(), rank

    return dict(zip(LETTERS[:len(candidates)], sorted(candidates, key=key), strict=True))


@torch.inference_mode()
def build_shortlists(chats, source, weights):
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel

    checkpoint = Path(snapshot_download(source["repository"], revision=source["revision"],
                                        allow_patterns=list(source["sha256"])))
    for filename, expected in source["sha256"].items():
        with (checkpoint / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected RuBERT file: {filename}")
    torch.set_num_threads(4)
    encoder = WindowEncoder.load(checkpoint)
    base = AutoModel.from_config(AutoConfig.from_pretrained(checkpoint, local_files_only=True))
    base.resize_token_embeddings(len(encoder.tokenizer), mean_resizing=False)
    model = SpanModel(base)
    model.load_state_dict(load_file(weights), strict=True)
    model.eval()
    result = {}
    for start in range(0, len(chats), 16):
        batch = chats[start:start + 16]
        packed = [pack_chat(chat, encoder) for chat in batch]
        parts = score_windows(model, packed, encoder.tokenizer.pad_token_id)
        for chat, item, windows in zip(batch, packed, parts, strict=True):
            scores = torch.stack(merge_logits(windows, len(item.spans)))
            if not torch.isfinite(scores).all():
                raise RuntimeError("Nonfinite RuBERT scores")
            candidates = top8(chat, item.spans, *scores.tolist())
            result[chat.chat_id] = assign_letters(chat.chat_id, candidates)
    return result
