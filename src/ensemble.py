"""Calibrate Gemma, combine three distributions and return a literal buyer span or NONE."""

import math
import re
from decimal import Decimal

from .rubert import H, N, U, _range_value

CURRENCY = re.compile(r"[₽$€]|руб|тенге|доллар|евро", re.IGNORECASE)
NEAR_DISCOUNT = re.compile(r"скидк|сброс|скин|дешев", re.IGNORECASE)
DELIVERY = re.compile(r"доставк|пересыл|курьер", re.IGNORECASE)
NEAR_PERIOD = re.compile(r"в\s+час|за\s+час|в\s+сутки|в\s+месяц|/\s*час", re.IGNORECASE)

UNIT = rf"тысячу|тыщу|сотню|т\.|{U}"
AMOUNT = re.compile(rf"([$€])?{H}*({N})(?:{H}*({UNIT}))?(?:{H}*(₽|€|\$|руб(?:лей|ля|ль)?\.?|р\.?))?",
                    re.I)
PERIOD_PATTERN = r"(?:\s*/\s*|\s+(?:в|за)\s+)(час|сутки|день|недел[юя]|мес(?:яц)?\.?)"
PERIOD = re.compile(PERIOD_PATTERN + "$", re.I)
TARIFF = re.compile(PERIOD_PATTERN + r"(?!\w)", re.I)
PAYER = re.compile(r"\b(?:(?:готов[аы]?|могу|буду)\s+платить|заплачу|дам)\s+(?:до\s+)?$", re.I)
DISCOUNT = re.compile(rf"\bскидк(?:а|и|у|е|ой)(?:{H}+в{H}+размере)?{H}+(?P<number>{N})", re.I)
WORDS = {
    word: value for words, values in (
        ("ноль один два три четыре пять шесть семь восемь девять десять одиннадцать "
         "двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать",
         range(20)),
        ("двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто", range(20, 100, 10)),
        ("сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот", range(100, 1000, 100)),
    ) for word, value in zip(words.split(), values, strict=True)
}
WORDS.update({"одна": 1, "одну": 1, "две": 2, "полтора": Decimal("1.5"), "полторы": Decimal("1.5")})
SCALES = {
    word: scale for words, scale in (
        ("сотня сотни сотен сотню", 100),
        ("тысяча тысячи тысяч тысячу тыща тыщи тыщ тыщу", 1000),
        ("миллион миллиона миллионов лям ляма лямов", 1_000_000),
    ) for word in words.split()
}
RUBLES = re.compile(r"(?:^|\s+)(?:₽|руб(?:лей|ля|ль)?\.?|р\.?)$", re.I)


def is_amount(surface):
    """Only attach a billing period to a bare numeric or written amount."""
    text = surface.lower()
    if PERIOD.search(text):
        return False
    if match := AMOUNT.fullmatch(text):
        prefix, number, unit, suffix = match.groups()
        if (prefix and (unit or suffix)) or (suffix in ("$", "€") and unit is not None):
            return False
        return _range_value(number, unit or "") is not None
    match = RUBLES.search(text)
    words = (text[:match.start()] if match else text).split()
    last_value = last_scale = math.inf
    for word in words:
        if word in WORDS and WORDS[word] < last_value:
            last_value = WORDS[word]
        elif word in SCALES and SCALES[word] < last_scale:
            last_scale = SCALES[word]
            last_value = math.inf
        else:
            return False
    return bool(words)


def tariff_extension(chat, span):
    text = chat.messages[span["turn"]].text
    start, end = span["start"], span["end"]
    if (tariff := TARIFF.match(text, end)) and PAYER.search(text, 0, start):
        if is_amount(span["surface"]):
            return text[start:tariff.end()]
    return span["surface"]


def discount_span(chat, span):
    text = chat.messages[span["turn"]].text
    return any(match.start("number") < span["end"] and span["start"] < match.end("number")
               for match in DISCOUNT.finditer(text))


def softmax(logits):
    peak = max(logits.values())
    values = {letter: math.exp(value - peak) for letter, value in logits.items()}
    total = sum(values.values())
    return {letter: value / total for letter, value in values.items()}


def gemma_features(chat, choices, logits):
    # The order of these 14 features must match the fitted CatBoost model.
    label = min(choices, key=lambda x: (-logits[x], choices[x]["rank"]))
    winner = choices[label]
    surface = winner["surface"]
    margin = logits[label] - logits["N"]
    others = [(key, choice) for key, choice in choices.items() if key != label]
    message = chat.messages[winner["turn"]]
    start, end = winner["start"], winner["end"]
    if message.side or message.text[start:end] != surface:
        raise ValueError(f"{chat.chat_id}: candidate differs from the original buyer span")
    nearby = message.text[max(0, start - 32):end + 32]
    surface_pattern = re.compile(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", re.IGNORECASE)
    runner_up = max((logits[key] for key, _ in others), default=logits[label])
    strongest_other = max((choice["final"] for _, choice in others), default=winner["final"])
    features = [
        chat.vertical, margin, logits[label] - runner_up, len(choices),
        winner["rank"], winner["final"], winner["offer"], winner["final"] - strongest_other,
        len(surface), int(bool(CURRENCY.search(surface))), int(bool(NEAR_DISCOUNT.search(nearby))),
        int(bool(DELIVERY.search(nearby))), int(bool(NEAR_PERIOD.search(nearby))),
        int(any(message.side and surface_pattern.search(message.text) for message in chat.messages)),
    ]
    return label, features


def choose_price(chat, choices, qwen, gemma_label, probability, config):
    allowed = [x for x in choices if not discount_span(chat, choices[x])]
    if not allowed:
        return "NONE"
    gemma = dict.fromkeys(qwen, 0.0)
    gemma[gemma_label], gemma["N"] = probability, 1 - probability
    qwen = softmax(qwen)
    rubert = softmax({"N": 0.0, **{x: span["final"] for x, span in choices.items()}})
    w = config["weights"]
    mixed = {x: w["gemma"] * gemma[x] + w["qwen"] * qwen[x] + w["rubert"] * rubert[x]
             for x in (*allowed, "N")}
    best = min(allowed, key=lambda x: (-mixed[x], choices[x]["rank"]))
    margin = math.log(max(mixed[best], 1e-12)) - math.log(max(mixed["N"], 1e-12))
    if margin < config["thresholds"][chat.vertical]:
        return "NONE"
    return tariff_extension(chat, choices[best])


def predict_prices(chats, shortlists, gemma, qwen, config, model_path):
    from catboost import CatBoostClassifier

    model = CatBoostClassifier()
    model.load_model(str(model_path))
    answers = {chat.chat_id: "NONE" for chat in chats}
    active = [chat for chat in chats if shortlists[chat.chat_id]]
    if active:
        labels, features = zip(*(gemma_features(chat, shortlists[chat.chat_id], gemma[chat.chat_id])
                                 for chat in active))
        probabilities = model.predict_proba(list(features))
        for chat, label, prob in zip(active, labels, probabilities, strict=True):
            key = chat.chat_id
            answers[key] = choose_price(chat, shortlists[key], qwen[key], label, float(prob[1]), config)
    return answers
