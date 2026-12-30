# The chat in the terminal

Sprint 5, S5.1 and S5.2 · Apple M4 Pro, 24 GB, macOS 27.0.1, MLX 0.32.5, plugged in · code `chat/`, `runtime/mlx/profiles.py`, `benchmarks/chat.py` · data `reports/data/sprint5/`

**`python -m chat` answers at the engine's full speed: 31 ms per token with the 8.3 GB expert cache, 56 ms with the 3.3 GB one, and the first word after 0.4 or 0.6 s. The conversation layer costs nothing measurable, and memory does not grow.**

The user tried the chat on 2026-12-29 and confirmed that it works for them.

## Speed

One conversation of 20 invented messages, at most 200 tokens per answer, about 3,900 tokens in total. It ran through the chat and, fed the same tokens, through the engine alone; two rounds each in alternating order. Both gave the same tokens every time.

| cache | tokens chosen | chat, ms per token | engine alone | difference | first word (median) |
|---|---|---|---|---|---|
| 8.3 GB | most likely | **30.7** | 30.2 | +1.5% | 0.4 s |
| 8.3 GB | drawn (default) | **34.1** | 34.9 | −2.0% | 0.4 s |
| 3.3 GB | most likely | **55.9** | 56.2 | −0.5% | 0.6 s |
| 3.3 GB | drawn (default) | **56.3** | 56.8 | −1.0% | 0.6 s |

The limit was 5%. The differences go both ways, so they are noise.

## Drafting when tokens are drawn

All earlier speeds were measured with the most likely token. The chat draws tokens with the checkpoint's recommended settings (temperature 1.0, top-p 0.95, top-k 20), and then the draft model is right less often. The stopping rule was refitted on validation prompts. 20 held-out prompts, 4 repeats:

| cache | no drafting | drafting | difference (95% interval) |
|---|---|---|---|
| 8.3 GB | 38.5 ms | **35.4 ms** | −8% (−13 to −3%) |
| 3.3 GB | 60.0 ms | 60.5 ms | +1% (−2 to +4%) |

So with drawn tokens the chat drafts at 8.3 GB and not at 3.3 GB. The random number belongs to a position in the text, not to a pass, so the text is the same with and without drafting: 0 differences in 320 runs.

## Memory

| cache | whole process, peak | after the 1st message | after the 20th | new conversation, 1st message |
|---|---|---|---|---|
| 8.3 GB | 11.6 GB | 11.0–11.2 GB | 11.4 GB | 11.0 GB |
| 3.3 GB | 6.6 GB with the draft model, 6.9 without | 6.0–6.7 GB | 6.4–6.9 GB | 6.0–6.3 GB |

- Swap did not grow in any of the 20 runs.
- Four conversations of 20 messages in a row: the memory MLX holds after each first message was 5,484 MB all four times.
- Right after `/new` the process still shows about 300 MB more. macOS takes freed pages back with the next work.
- Closing the engine leaves 145 MB. Before a fix, 3 GB stayed behind, which an application that closes and reopens the chat would have noticed.
- `--memory auto` takes the large cache only if about 14.5 GB are free, because macOS starts to swap with 2 to 4 GB left. With a browser open, this Mac usually has about 12 GB free, so `auto` picks the small one.

## Exactness

`tests/test_chat.py` compares conversations of five messages on `flint-tiny` with the fully loaded model: same tokens, same logits and same attention caches, with and without drafting, GPU gates and drawn tokens. The next message is also exact after an answer was stopped, a prompt was stopped halfway through the layers, a read failed, or the cache shrank in the middle of an answer. With the real tokenizer, the tokens fed equal the chat template's text of the whole conversation. Ten deliberate mistakes were put into the code; nine were caught, and a check for the tenth was added.

All suites were run on 2026-12-29 on the final chat code (commit `8785835`); every test passed:

| Suite | Passed | Time |
|---|---|---|
| Synthetic (`flint-tiny`) | 397 | about 7 min, one group after another |
| Layer slices (real weights) | 13 | 1 min 7 s |
| Golden (full model against the saved reference outputs) | 324 | 88 min |

## Limits

- On battery the GPU gates are off, and with drawn tokens drafting is off too. Neither was measured there.
- An answer has no length limit of its own (the first version stopped at 8,192 tokens, thinking included): Flint can think until the conversation is full.
- Conversations end at 32,768 tokens, the longest length tested. Speed at that length was not measured in the chat.
- Between large and small there is nothing, because the stopping rules and look-ahead cut-offs exist only for these two sizes.
