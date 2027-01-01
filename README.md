# moe-local-inference

Runs a Mixture-of-Experts model that is almost as large as the memory of the Mac it runs on. The model is Recursive Flint
([`mlx-community/flint-mixed-3-4bit`](https://huggingface.co/mlx-community/flint-mixed-3-4bit), 17.8 GB) on a 24 GB Apple Silicon Mac: everything
except the routed experts stays in memory, and the experts are read from the SSD when a token needs them. Outputs are bit-for-bit those of the
fully loaded model.

| expert cache | whole process | time per token |
|---|---|---|
| 8.3 GB | about 11.5 GB | 22.5 ms (44 tokens per second) |
| 3.3 GB | about 6.5 GB | 44 ms |

Measured on an M4 Pro, plugged in, with greedy decoding ([report](docs/reports/sprint6_speed.md)).

Time until the first token of the answer, by length of the prompt:

| prompt | 8.3 GB cache | 3.3 GB cache |
|---|---|---|
| 24 tokens | 0.7 s | 1.2 s |
| 1,016 tokens | 1.7 s (591 tokens per second) | 2.6 s (385) |
| 4,088 tokens | 6.2 s (656) | 6.1 s (667) |
| 32,749 tokens | 72 s (457) | 71 s (461) |

In a conversation only the new message counts; what came before is already processed.

## Setup

```bash
uv sync                                          # Python 3.13, MLX
hf download mlx-community/flint-mixed-3-4bit --revision b1c305855ae7c3464813815be4dbd544b22c36aa
python -m engine.storage.packer.compact          # copies the experts into one read each, without loss, 15.4 GB
```

For full speed, also download the draft model and train the look-ahead tables once. Without them the chat still works, only slower.

```bash
hf download incoai/Flint-DFlash2 --revision 39b0a7f7a12a14461b9eac8d90a9fcec24168889
python -m engine.traces.collect --mode offload --max-new 128   # which experts the example prompts use; slow
python -m engine.traces.router_inputs            # about 20 min, 3.4 GB on disk
python -m engine.prefetch.activation_eval        # about 2 min
python -m engine.prefetch.lookahead_eval         # about 15 min
```

## Chat

```bash
uv run python -m chat
```

Works like a shell: type a message, read the answer, ask on. Ctrl-C stops an answer, `/new` starts over, `/exit` leaves, `/help` lists the rest.
Nothing is saved. The model may think as long as it wants; a conversation ends at 32,768 tokens.

`--memory auto` (default) takes the 8.3 GB expert cache if about 14.5 GB are free and the 3.3 GB one otherwise, and gives memory back while it
runs if the Mac gets short of it. `--memory large` or `small` decides it yourself.

For another interface, use `chat/session.py`: `ChatSession.send(text)` yields events (pieces of text, then the statistics) and knows nothing
about the terminal.

## Folders

| folder | what is in it |
|---|---|
| `chat/` | the chat: conversation (`session.py`) and terminal (`cli.py`) |
| `engine/` | the inference engine |
| `engine/runtime/` | generation, expert cache in the GPU's memory, prompt processing, drafting, memory budget; `profiles.py` holds the fast setups |
| `engine/cache/`, `engine/prefetch/` | which experts to keep, which to read early; the tools that tune both |
| `engine/storage/` | reading experts from the SSD, the packed copy, the index of the checkpoint |
| `engine/adapters/flint/`, `engine/traces/`, `engine/common/` | reading Flint's checkpoint; example prompts and recorded expert choices; system probes |
| `benchmarks/` | speed (`run.py`, `spec_ab.py`, `chat.py`), long prompts, reference outputs, your own prompts (`usage/`) |
| `configs/` | the model's settings and all tuned values |
| `tests/` | tests; `tests/golden/` holds the reference outputs of the fully loaded model |
| `docs/` | [plan](docs/SPRINTS.md), [reports](docs/README.md), [notes for the blog](docs/blog_notes.md) |
| `runs/` | not in git: everything the tools write |

## Tests

| command | needs | time |
|---|---|---|
| `uv run pytest -m synthetic` | nothing; builds a tiny model | about 7 min |
| `uv run pytest -m layer_slice` | the checkpoint, up to 6 GB of memory | about 1 min |
| `uv run pytest -m golden` | the checkpoint, the compact experts and the older packed ones (`python -m engine.storage.packer.pack`, 16.6 GB); close other apps | about 105 min |

`uv run pytest` runs the first two.
