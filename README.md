# moe-local-inference

SSD-offloaded Mixture-of-Experts inference for Recursive Flint on a 24 GB Apple Silicon Mac.
Plan and postconditions: [SPRINTS.md](SPRINTS.md). Spec: `02_moe_local_inference_system.md`.

## Setup

```bash
uv sync                                   # Python 3.13, mlx, mlx-vlm >= 0.7.10 (Flint support)
python -m adapters.flint.inspect          # layer map, derived from the checkpoint in the HF cache
python -m storage.manifest.build          # expert manifest over the original shards (no copy)
```

Checkpoint: `mlx-community/flint-mixed-3-4bit` @ `b1c3058` (pinned in `configs/flint.yaml`).

## Chat

```bash
uv run python -m chat
```

Loads Flint once and then works like a shell: type a message, read the answer, ask on. Ctrl-C stops an answer, `/new` starts over, `/exit` leaves,
`/help` lists the rest. Nothing is saved. It uses the fastest setup described below; `--memory auto` (default) takes the 8.3 GB expert cache
if about 14.5 GB are free and the 3.3 GB one otherwise, and gives memory back while it runs if the Mac gets short of it.

Needed once: the packed experts (`python -m storage.packer.pack`, 16.6 GB). Without the draft model and the look-ahead tables (see "Fastest
configuration") the chat still works, only slower, and says how to get them.

For another interface, use `chat/session.py`: `ChatSession.send(text)` yields events (pieces of text, then the statistics) and knows nothing about the terminal.

## Execution modes (`runtime/mlx/engine.py`)

| mode | experiment | what is resident | memory |
|---|---|---|---|
| `resident` | E0 | everything (upstream mlx-vlm) | ~19 GiB, needs `sudo sysctl iogpu.wired_limit_mb=20480` |
| `offload` | E1 | non-routed weights only; experts `pread` from the shards per MoE call | ~2.5 GiB |
| `cached` | E2–E15 | as E1 plus a fixed or adaptive expert cache, layer-major prefill and optional prefetch | cache + ~3 GiB |
| `offload-fill` | E0-max | as E1 plus experts admitted until a byte budget | budget + ~2.5 GiB |
| layer streaming | E0-ref | one layer at a time (`runtime/mlx/layerstream.py`) | ~2 GiB |

## Fast configuration without extra models (Sprint 3)

TinyLFU cache with separate phases, packed store, layer-major prefill, GPU kept warm, and prefetch from the activation predictor
(`reports/sprint3_predictors.md`). The predictor's maps are not in git; train them once:

```bash
python -m traces.router_inputs            # heavy, ~20 min, 3.4 GB on disk
python -m prefetch.activation_eval        # ~2 min, writes runs/activation_maps.npz
python -m benchmarks.run --mode cached --budget-gb 3.3 --policy tinylfu --policy-kw tuned \
    --phase-mode separate --packed --prefetch activation --prefetch-m 6 --out runs/fast.jsonl
```

## Fastest configuration

31 ms per token at an 8.3 GB expert cache and 57 ms at 3.3 GB: reads for the next two layers, three cheaper waits, a small draft model
(`reports/sprint4_drafting.md`), and a GPU that waits for the experts inside a kernel instead of stopping at every layer
(`reports/gpu_handoff.md`). Outputs stay bit-exact. All of it is off by default and is switched on from Python or from the benchmark:

```bash
python -m prefetch.lookahead_eval         # after traces.router_inputs; writes runs/lookahead_maps.npz
hf download incoai/Flint-DFlash2 --revision 39b0a7f7a12a14461b9eac8d90a9fcec24168889
python -m benchmarks.latency.spec_ab --split test --prompts 20 --max-new 64 --out runs/fastest.jsonl \
    --arms plain:pf=look,w=1 dflash:k=7,stop=1,pf=look,w=1,g=3      # add --budget-gb 8.3 for the larger cache
```

What was tried and rejected in Sprint 4: `reports/sprint4_eviction.md`, `reports/sprint4_draft_experts.md`, `reports/sprint4_ane_draft.md`.

## Tests

| tier | command | needs | time |
|---|---|---|---|
| T1 synthetic | `uv run pytest -m synthetic` | nothing (builds `flint-tiny`) | ~2 min |
| T2 layer slice | `uv run pytest -m layer_slice` | checkpoint, <= 6 GB | ~1 min |
| T3 golden | `uv run pytest -m golden` | golden files from H1.1; **heavy session** | ~90 min |

`uv run pytest` runs T1 + T2 (golden is excluded by default).

## Heavy sessions (G5)

`scripts/h1_1.sh` (raised wired limit) and `scripts/h1_2.sh` (default limit) run Sprint 1's golden
generation, trace collection, cross-checks and benchmarks with a footprint/swap watchdog on every
step. Results land in `runs/h1/`, reports in `reports/`.
