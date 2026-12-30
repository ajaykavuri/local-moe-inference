"""The long-context case (SPRINTS S3.9): one synthetic document of a chosen token length with facts hidden at
known depths, and a two-turn conversation that asks for two of them.

The document mixes the suite's `long_context` styles (inventory rows, meeting lines, service logs). Eight
warehouses each get one access code, spread evenly through the document, so the other seven are distractors: an
answer needs the right position, not just "a code". Deterministic for a given (seed, length, tokenizer).
"""

from __future__ import annotations

import random

CITIES = ["Avalon", "Brightwater", "Cedar Falls", "Dunmore", "Eastport", "Fairview", "Glenrock", "Harborview"]
ASK = (2, 6)      # which warehouse (in document order) turn 1 and turn 2 ask about: depths of about 31% and 81%


def _filler(rng: random.Random, i: int) -> str:
    kind = rng.randrange(3)
    if kind == 0:
        item = rng.choice(["bolts", "gears", "valves", "sensors", "cables", "pumps", "filters", "relays", "brackets", "fans"])
        return (f"2025-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}, {rng.choice(CITIES)}, {item}, {rng.randint(1, 500)} units, "
                f"unit price {rng.randint(2, 90)}.{rng.randint(0, 99):02d}")
    if kind == 1:
        who = rng.choice(["Avery", "Blake", "Casey", "Devon", "Emery", "Finley"])
        act = rng.choice(["raised a concern about", "proposed a change to", "asked for an update on", "agreed to own", "suggested postponing"])
        what = rng.choice(["the Q3 roadmap", "the build pipeline", "on-call rotation", "the database migration", "the hiring plan"])
        return f"[{i:04d}] {who} {act} {what}; revisit by day {rng.randint(1, 30)}."
    return (f"2025-11-{rng.randint(1, 30):02d}T{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}Z {rng.choice(['INFO', 'WARN', 'ERROR', 'DEBUG'])} "
            f"{rng.choice(['scheduler', 'cache', 'io-worker', 'router', 'http'])} req={rng.randint(1000, 9999)} latency_ms={rng.randint(1, 2500)}")


def _question(city: str) -> str:
    return f"What is the access code of the {city} warehouse? Answer with the code only."


def build_case(tok, target_tokens: int = 32_768, seed: int = 0) -> dict:
    """{"ids", "turn2_text", "answers": [a1, a2], "depths": [d1, d2], ...}; len(ids) is at most `target_tokens` and at
    least 99% of it."""
    rng = random.Random(seed)
    codes = rng.sample(range(10_000, 100_000), len(CITIES))
    cities = rng.sample(CITIES, len(CITIES))
    pool = [_filler(rng, i) for i in range(target_tokens // 8)]      # more lines than any target needs

    def render(n_lines: int):
        lines = pool[:n_lines]
        for j in reversed(range(len(cities))):
            lines.insert(int((j + 0.5) / len(cities) * n_lines), f"NOTE: the access code of the {cities[j]} warehouse is {codes[j]}.")
        doc = "Operations archive (synthetic):\n\n" + "\n".join(lines)
        text = tok.apply_chat_template([{"role": "user", "content": f"{doc}\n\n{_question(cities[ASK[0]])}"}],
                                       add_generation_prompt=True, tokenize=False)
        return text, tok.encode(text, add_special_tokens=False)

    lo, hi = 0, len(pool)                     # most lines that still fit (token count grows with the line count)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(render(mid)[1]) <= target_tokens:
            lo = mid
        else:
            hi = mid - 1
    text, ids = render(lo)
    if not 0.99 * target_tokens <= len(ids) <= target_tokens:
        raise ValueError(f"cannot build a prompt of ~{target_tokens} tokens (got {len(ids)})")
    depths = [len(tok.encode(text[: text.index(f"is {codes[j]}.")], add_special_tokens=False)) / len(ids) for j in ASK]
    return {"target_tokens": target_tokens, "seed": seed, "ids": ids, "lines": lo, "depths": depths,
            "answers": [str(codes[j]) for j in ASK], "cities": cities, "codes": [str(c) for c in codes],
            "distractors": [str(c) for j, c in enumerate(codes) if j not in ASK],
            "turn2_text": f"<|user|>{_question(cities[ASK[1]])}<|assistant|>"}


def follow_up(case: dict, j: int) -> dict:
    """The case seen as a later turn that asks for warehouse j (document order): usable with turn2_ids and answer_found(..., 0)."""
    return {"turn2_text": f"<|user|>{_question(case['cities'][j])}<|assistant|>", "answers": [case["codes"][j]],
            "distractors": [c for i, c in enumerate(case["codes"]) if i != j]}


def turn2_ids(tok, case: dict, last_token: int) -> list[int]:
    """New tokens of turn 2 for a conversation whose last generated token (never fed to the model yet) is `last_token`.
    If the model itself ended its turn with <|user|>, that token is already the start of the next one."""
    ids = tok.encode(case["turn2_text"], add_special_tokens=False)
    return ids if last_token == ids[0] else [last_token] + ids


def answer_found(text: str, case: dict, turn: int) -> bool:
    """The asked-for code is in the final answer (after the model's thinking), or anywhere if it never finished."""
    final = text.split("</think>")[-1]
    others = case["distractors"] + [a for i, a in enumerate(case["answers"]) if i != turn]
    return case["answers"][turn] in final and ("</think>" not in text or not any(o in final for o in others))
