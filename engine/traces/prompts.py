"""Deterministic prompt suite (SPRINTS S1 item 10): synthetic/public-style prompts in five
categories, split into train/val/test BY REQUEST (by SESSION for multi-turn), never by token.

    python -m engine.traces.prompts            # writes engine/traces/prompts/suite.jsonl
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from engine.common.sysinfo import REPO_ROOT

SUITE_PATH = REPO_ROOT / "engine/traces/prompts/suite.jsonl"
CATEGORIES = ("general_qa", "coding", "math", "long_context", "repeated_session")

GENERAL_QA = [
    "Explain why the sky appears blue during the day but red at sunset.",
    "What is the difference between weather and climate?",
    "How does a refrigerator move heat from inside to outside?",
    "Summarize the main causes of the French Revolution in a few sentences.",
    "Why do some metals rust while others do not?",
    "What is the role of mitochondria in a cell?",
    "Describe how vaccines train the immune system.",
    "What are the trade-offs between nuclear and solar power?",
    "How do tides work, and why are there usually two high tides per day?",
    "Explain what inflation is and one way central banks try to control it.",
    "What makes a good scientific hypothesis?",
    "How does GPS determine your location?",
    "Why is biodiversity important for ecosystems?",
    "What is the difference between a virus and a bacterium?",
    "Explain how a bill becomes a law in a parliamentary system, in general terms.",
    "Why does ice float on water?",
    "What are plate tectonics and how do they cause earthquakes?",
    "How do noise-cancelling headphones work?",
    "Give three tips for writing a clear technical email.",
    "What is the greenhouse effect?",
    "Why do we have leap years?",
    "Explain the difference between RAM and storage in a computer.",
]

CODING = [
    "Write a Python function that merges overlapping intervals.",
    "Implement an LRU cache class in Python with get and put in O(1).",
    "Write a function that checks whether a string of brackets is balanced.",
    "Explain the bug in this code and fix it:\n\ndef mean(xs):\n    return sum(xs) / len(xs) if xs else sum(xs) / 0\n",
    "Write a SQL query that returns the top 3 customers by total order value from tables customers(id, name) and orders(id, customer_id, amount).",
    "Implement binary search over a sorted list and return the insertion index if the item is absent.",
    "Write a Rust function that reverses the words in a sentence.",
    "Write a bash one-liner that counts lines of code in all .py files under the current directory.",
    "Implement Dijkstra's algorithm in Python using heapq.",
    "Write a TypeScript function that debounces another function.",
    "Convert this recursive Fibonacci into an iterative version and explain the complexity:\n\ndef fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
    "Write a Python generator that yields prime numbers indefinitely.",
    "Implement a trie with insert and starts_with in Python.",
    "Write a function to rotate an N x N matrix 90 degrees clockwise in place.",
    "Explain what a race condition is and show a Python example using threading.Lock to fix it.",
    "Write a Go function that reads a file line by line and counts word frequencies.",
    "Implement topological sort for a DAG given as an adjacency list.",
    "Write unit tests with pytest for a function slugify(title) that lowercases and replaces spaces with hyphens.",
    "Write a C function that computes the length of a null-terminated string without using strlen.",
    "Refactor this to use a dictionary dispatch instead of if/elif:\n\ndef op(a, b, k):\n    if k == 'add': return a + b\n    elif k == 'sub': return a - b\n    elif k == 'mul': return a * b\n    elif k == 'div': return a / b\n",
    "Implement run-length encoding and decoding in Python.",
    "Write a Python function that parses a simple arithmetic expression with +, -, *, / and parentheses.",
]

MATH = [
    "A train travels 180 km in 2.5 hours. What is its average speed in km/h?",
    "Solve for x: 3x + 7 = 2x - 5.",
    "What is the sum of the first 100 positive integers? Show the reasoning.",
    "Find the derivative of f(x) = x^3 * sin(x).",
    "A rectangle has a perimeter of 30 and an area of 54. What are its side lengths?",
    "How many ways can 5 people be seated in a row?",
    "Compute the integral of 2x * e^(x^2) dx.",
    "If a fair die is rolled twice, what is the probability the sum is 8?",
    "Prove that the square root of 2 is irrational.",
    "What is 17% of 340?",
    "Solve the system: x + y = 10, x - y = 4.",
    "A population doubles every 3 years. How many times larger is it after 12 years?",
    "Find the greatest common divisor of 252 and 198.",
    "What is the expected value of a single roll of a fair six-sided die?",
    "Simplify (x^2 - 9) / (x - 3).",
    "A circle has circumference 31.4. Approximately what is its area?",
    "How many diagonals does a convex decagon have?",
    "Find all real solutions of x^2 - 5x + 6 = 0.",
    "Convert 0.375 to a fraction in lowest terms.",
    "A store discounts an item by 20% and then by another 10%. What is the total discount?",
    "What is the remainder when 2^100 is divided by 7?",
    "Find the limit as x approaches 0 of sin(3x)/x.",
]


def _long_docs(rng: random.Random) -> list[str]:
    """Deterministic synthetic documents long enough to need >1 prefill chunk (512 tokens)."""
    docs = []
    cities = ["Avalon", "Brightwater", "Cedar Falls", "Dunmore", "Eastport", "Fairview", "Glenrock", "Harborview"]
    items = ["bolts", "gears", "valves", "sensors", "cables", "pumps", "filters", "relays", "brackets", "fans"]
    for d in range(22):
        kind = d % 4
        if kind == 0:
            rows = ["date,city,item,units,unit_price"]
            for i in range(rng.randint(60, 90)):
                rows.append(f"2025-{rng.randint(1,12):02d}-{rng.randint(1,28):02d},{rng.choice(cities)},"
                            f"{rng.choice(items)},{rng.randint(1,500)},{rng.randint(2,90)}.{rng.randint(0,99):02d}")
            q = rng.choice(["Which city had the most total units sold?", "What is the most frequently sold item?",
                            "Estimate total revenue for gears.", "List any rows with more than 450 units."])
            docs.append("Here is an inventory sales log in CSV format:\n\n" + "\n".join(rows) + f"\n\n{q}")
        elif kind == 1:
            funcs = []
            for i in range(rng.randint(14, 20)):
                name = f"{rng.choice(['load', 'parse', 'merge', 'score', 'emit', 'check'])}_{rng.choice(['batch', 'record', 'window', 'index', 'graph'])}_{i}"
                body = "\n".join(f"    {v} = {rng.choice(['x', 'y', 'acc'])} {rng.choice(['+', '*', '-'])} {rng.randint(1, 99)}"
                                 for v in rng.sample(["x", "y", "acc", "tmp", "n"], 3))
                funcs.append(f"def {name}(x, y=0, acc=1):\n    tmp = n = 0\n{body}\n    return acc if x > {rng.randint(0, 50)} else y\n")
            q = rng.choice(["Which functions can return y? Explain briefly.", "Suggest better names for three of these functions.",
                            "Is there any function whose return value ignores its loop-free body? Explain.", "Summarize what this module does."])
            docs.append("Review the following Python module:\n\n```python\n" + "\n".join(funcs) + f"```\n\n{q}")
        elif kind == 2:
            speakers = ["Avery", "Blake", "Casey", "Devon", "Emery", "Finley"]
            topics = ["the Q3 roadmap", "the build pipeline", "on-call rotation", "the database migration", "the hiring plan",
                      "customer escalations", "the release checklist", "test flakiness"]
            lines = []
            for i in range(rng.randint(45, 60)):
                s, t = rng.choice(speakers), rng.choice(topics)
                act = rng.choice(["raised a concern about", "proposed a change to", "asked for an update on", "agreed to own",
                                  "suggested postponing", "shared metrics on"])
                lines.append(f"[{i:02d}] {s}: I {act} {t}; let's revisit it by day {rng.randint(1, 30)}.")
            q = rng.choice(["Who agreed to own which topics?", "List the action items and their deadlines.",
                            "Which topic was discussed most often?", "Summarize the meeting in five bullet points."])
            docs.append("Meeting transcript (synthetic):\n\n" + "\n".join(lines) + f"\n\n{q}")
        else:
            levels = ["INFO", "WARN", "ERROR", "DEBUG"]
            comps = ["scheduler", "cache", "io-worker", "router", "allocator", "http"]
            lines = [f"2025-11-{rng.randint(1,30):02d}T{rng.randint(0,23):02d}:{rng.randint(0,59):02d}:{rng.randint(0,59):02d}Z "
                     f"{rng.choice(levels)} {rng.choice(comps)} req={rng.randint(1000,9999)} "
                     f"latency_ms={rng.randint(1,2500)} msg={rng.choice(['ok', 'retry', 'timeout', 'evicted', 'miss', 'queued'])}"
                     for _ in range(rng.randint(55, 75))]
            q = rng.choice(["Which component produced the most ERROR lines?", "What patterns do you see in the timeouts?",
                            "What is the highest latency and which request had it?", "Summarize the health of the system."])
            docs.append("Service log excerpt:\n\n" + "\n".join(lines) + f"\n\n{q}")
    return docs


SESSIONS = [
    ["I'm planning a vegetable garden in a small backyard. Where should I start?",
     "Which vegetables are easiest for beginners?", "How often should I water them in summer?",
     "How do I keep pests away without chemicals?"],
    ["Can you explain what a hash table is?", "How are collisions handled?",
     "What happens when the table gets too full?", "Show a tiny Python implementation."],
    ["I want to learn to run a 5k. I currently don't exercise.", "How many days a week should I train?",
     "What should I do if my knees hurt?", "How do I pace myself on race day?"],
    ["Help me understand compound interest.", "What if I add a fixed amount every month?",
     "How does the compounding frequency change the result?", "Give a worked example over 10 years."],
    ["What is a neural network, in plain language?", "How does training work?",
     "What is overfitting?", "How can I tell if my model is overfitting?"],
    ["I'm writing a short story about a lighthouse keeper. Can you suggest a premise?",
     "Give the keeper a name and a secret.", "Write the opening paragraph."],
]
_CANNED_REPLY = "Here is a concise answer covering the key points, with one example."


def build_suite(seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    reqs: list[dict] = []
    for cat, qs in (("general_qa", GENERAL_QA), ("coding", CODING), ("math", MATH)):
        for i, q in enumerate(qs):
            reqs.append({"id": f"{cat}-{i:03d}", "category": cat, "session": None, "messages": [{"role": "user", "content": q}]})
    for i, doc in enumerate(_long_docs(rng)):
        reqs.append({"id": f"long_context-{i:03d}", "category": "long_context", "session": None,
                     "messages": [{"role": "user", "content": doc}]})
    for s, turns in enumerate(SESSIONS):
        hist = []
        for t, q in enumerate(turns):
            hist = hist + [{"role": "user", "content": q}]
            reqs.append({"id": f"repeated_session-{s:02d}-t{t}", "category": "repeated_session", "session": f"session-{s:02d}",
                         "messages": list(hist)})
            hist = hist + [{"role": "assistant", "content": _CANNED_REPLY}]

    # Split by request (sessions stay whole). Per category: ~20% test, ~20% val, rest train.
    units: dict[str, list[list[dict]]] = {c: [] for c in CATEGORIES}
    by_session: dict[str, list[dict]] = {}
    for r in reqs:
        if r["session"]:
            by_session.setdefault(r["session"], []).append(r)
        else:
            units[r["category"]].append([r])
    units["repeated_session"] = list(by_session.values())
    for c, us in units.items():
        rng.shuffle(us)
        n = len(us)
        n_test = max(1, round(0.2 * n)) if c != "repeated_session" else 1
        n_val = max(1, round(0.2 * n)) if c != "repeated_session" else 1
        for i, u in enumerate(us):
            split = "test" if i < n_test else "val" if i < n_test + n_val else "train"
            for r in u:
                r["split"] = split
    return sorted(reqs, key=lambda r: r["id"])


def load_suite(path: Path = SUITE_PATH) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def render(tokenizer, req: dict) -> list[int]:
    text = tokenizer.apply_chat_template(req["messages"], add_generation_prompt=True, tokenize=False)
    return tokenizer.encode(text, add_special_tokens=False)


def main() -> None:
    suite = build_suite()
    SUITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUITE_PATH.write_text("\n".join(json.dumps(r) for r in suite) + "\n")
    from collections import Counter

    print(f"wrote {len(suite)} requests to {SUITE_PATH}")
    print(Counter((r["category"], r["split"]) for r in suite))


if __name__ == "__main__":
    main()
