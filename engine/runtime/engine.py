"""Build a Flint model in one of the Sprint 1 execution modes and run greedy generation.

Modes:
  resident  E0      upstream mlx-vlm model, every weight resident (needs the raised wired limit
                    for the real checkpoint).
  offload   E1      dense/shared/router/attention resident; routed experts demand-read from the
                    in-place store on every MoE call (NoCache).
  offload-fill E0-max  as E1 but experts are admitted to memory until a byte budget is full.
"""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace

import mlx.core as mx
import numpy as np

from engine.adapters.flint.spec import FlintSpec
from engine.runtime.offload import FillUntilBudget, NoCache, OffloadedSwitchGLU, OffloadStats
from engine.runtime.routing import RouteRecorder
from engine.storage.io.store import ExpertStore

MODES = ("resident", "offload", "offload-fill", "cached")


@dataclass
class Engine:
    spec: FlintSpec
    lm: object
    mode: str
    store: ExpertStore | None = None
    residency: object | None = None
    stats: OffloadStats = field(default_factory=OffloadStats)
    phase: dict = field(default_factory=dict)
    load_s: float = 0.0
    prev_wired_limit: int | None = None
    runtime: object | None = None      # CacheRuntime in "cached" mode
    kv: object | None = None           # KVConfig: how attention keys/values are stored (None = BF16, exact)
    budget: object | None = None       # BudgetManager (engine/runtime/budget.py): adaptive expert-cache size
    prefiller: object | None = None    # LayerMajorPrefill when prefill_order == "layer"
    rolling: object | None = None      # RollingDecode (engine/runtime/branch.py): decode steps guess that experts are resident
    gates: object | None = None        # GatedDecode (engine/runtime/gated.py): the GPU waits for the host inside a kernel
    rows_once: bool | None = None      # does kernels.rows_once give MLX's bits for the output layer? (asked once)
    decode_switch_us: float | None = None  # Python thread switch interval while decoding (None: Python's own, 5000 us)
    decode_buffer_mb: int | None = None  # MLX command-buffer size limit while decoding (None: MLX's own, 50 MB on an M4 Pro)


DEFAULT_MLX_CACHE_LIMIT = 512 * 2**20


def build_engine(spec: FlintSpec, mode: str = "offload", manifest: dict | None = None, *,
                 nocache: bool = True, budget_bytes: int = 0, verify: str = "auto",
                 mlx_cache_limit: int | None = DEFAULT_MLX_CACHE_LIMIT, cache_cfg=None, predictor=None,
                 prefetch_m: int = 8, io_workers: int = 16, store=None, record_events: bool = False,
                 overlap: bool = True, prefetch_min_score: float = 0.0, wait_mode: str = "auto",
                 prefill_order: str | None = None, prefill_hot=None, prefill_ahead_min_tokens: int | None = None,
                 kv=None, prefetch_early: bool | None = None, lookahead=None, lookahead_readers: int = 2,
                 speculate: str | None = None, warm_queue: bool = False, decode_buffer_mb: int | None = None,
                 decode_switch_us: float | None = None, gates: int = 0, lean: bool = False, word_vectors: int = 0) -> Engine:
    """mlx_cache_limit: cap on MLX's freed-buffer cache in offload modes. Slot tensors have a
    different size on nearly every call, so uncapped the allocator cache grows ~0.25 GB per MoE
    layer during prefill (measured: 8 GiB by layer 28 of one 512-token chunk); 512 MiB keeps a
    512-token prefill at ~2.3 GiB footprint.
    prefill_order: "layer" (default in "cached" mode) = all chunks through each layer, with two whole-layer
    staging buffers (engine/runtime/prefill.py), and prompts never change the decode cache, whatever
    cache_cfg.phase_mode says; "chunk" = each chunk through all layers. Same outputs.
    kv: KVConfig or preset name (engine/runtime/kv.py). Anything but None / "bf16" is lossy.
    speculate: "predicted" or "always": run decode steps through engine/runtime/branch.py. Cached mode only; same outputs.
    gates: how many layers to queue on the GPU behind gates while decoding (3 is best; 0: off), see engine/runtime/gated.py. Same outputs.
    lean: the gates are served by a thread of their own, and it and the readers get priority (gated.py). Queue about 8 layers then.
    warm_queue: see CacheRuntime.wait.
    word_vectors: keep only this many rows of the input embedding in RAM and read the others from the SSD (4,096 is a good number; 0: all in
    RAM), see engine/runtime/word_vectors.py. Same outputs. The caller gives the freed memory to the cache.
    decode_buffer_mb: MLX commits a command buffer once the tensors it uses exceed 50 MB. It counts whole tensors, so every kernel that
    reads the multi-GB expert pool forces a commit of its own. A large value lets decode steps batch them. Applies to decode only.
    decode_switch_us: the read threads are Python threads: a queued read starts only when the main thread lets go of the GIL, which it
    does at its next blocking call or after this interval."""
    from mlx_vlm.utils import load_model

    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode != "cached" and (speculate is not None or warm_queue or gates):
        raise ValueError("speculate, warm_queue and gates need cached mode")
    if speculate is not None and gates:
        raise ValueError("speculate and gates exclude each other")
    if prefill_order is None:
        prefill_order = "layer" if mode == "cached" else "chunk"
    if prefill_order not in ("chunk", "layer") or (prefill_order == "layer" and mode != "cached"):
        raise ValueError("prefill_order must be 'chunk', or 'layer' in cached mode")
    if mlx_cache_limit is not None:
        mx.set_cache_limit(mlx_cache_limit)
    # Pin MLX allocations in RAM. Without this, loading the 16.6 GB resident model on a 24 GB Mac made
    # macOS page the fresh weight buffers out (+3.4 GB swap) and decode ran at 5.75 s/token while
    # experts were faulted back in; with it: +0.4 GB one-time swap (other apps), 15 ms/token.
    prev_wired = mx.set_wired_limit(int(mx.device_info()["max_recommended_working_set_size"]))
    t0 = time.perf_counter()
    model = load_model(spec.path, lazy=True)
    lm = model.language_model
    from engine.runtime.kv import resolve

    eng = Engine(spec=spec, lm=lm, mode=mode, kv=resolve(kv), decode_buffer_mb=decode_buffer_mb,
                 decode_switch_us=decode_switch_us)
    eng.prev_wired_limit = prev_wired
    if mode != "resident":
        if manifest is None:
            raise ValueError("offload modes need the expert manifest")
        eng.store = store if store is not None else ExpertStore(manifest, spec.path, nocache=nocache, verify=verify)
        cfg = spec.config
        if mode == "cached":
            from engine.runtime.cached import CachedSwitchGLU, CacheRuntime

            if cache_cfg is None:
                raise ValueError("cached mode needs cache_cfg (engine.cache.manager.CacheConfig)")
            if prefill_order == "layer":
                # The ring staged whole prefill calls (up to 256 experts) in chunk order. Layer-major prefill has its own buffers, so
                # the ring only holds experts of single decode calls that the cache did not admit: 48 slots, not 256, saves 0.29 GB.
                cache_cfg = replace(cache_cfg, ring_slots=min(cache_cfg.ring_slots, 8 * spec.top_k))
            eng.runtime = CacheRuntime(spec, eng.store, cache_cfg, eng.phase, predictor=predictor,
                                       prefetch_m=prefetch_m, io_workers=io_workers, record_events=record_events,
                                       overlap=overlap, min_score=prefetch_min_score, wait_mode=wait_mode,
                                       prefetch_early=prefetch_early, lookahead=lookahead, lookahead_readers=lookahead_readers,
                                       warm_queue=warm_queue, urgent=lean)
            if speculate is not None:
                from engine.runtime.branch import RollingDecode

                eng.rolling = RollingDecode(eng.runtime, gate=speculate)
            if gates:
                from engine.runtime.gated import GatedDecode

                eng.gates = GatedDecode(eng.runtime, lead=gates, threaded=lean)
            if prefill_order == "layer":
                from engine.runtime.prefill import LayerMajorPrefill

                kw = {} if prefill_ahead_min_tokens is None else {"ahead_min_tokens": prefill_ahead_min_tokens}
                eng.prefiller = LayerMajorPrefill(eng.runtime, hot=prefill_hot, **kw)
            quant = {p: spec.proj_quant(spec.moe_layers[0], p) for p in ("gate_proj", "up_proj", "down_proj")}
            for l in spec.moe_layers:
                lm.model.layers[l].mlp.switch_mlp = CachedSwitchGLU(l, eng.runtime, spec.num_experts, cfg["hidden_size"],
                                                                    cfg["moe_intermediate_size"], quant)
        else:
            eng.residency = (NoCache(eng.store, eng.stats) if mode == "offload"
                             else FillUntilBudget(eng.store, eng.stats, budget_bytes))
            for l in spec.moe_layers:
                block = lm.model.layers[l].mlp
                quant = {p: spec.proj_quant(l, p) for p in ("gate_proj", "up_proj", "down_proj")}
                # Replacing the module drops the lazily-loaded stacked expert arrays unread.
                block.switch_mlp = OffloadedSwitchGLU(l, eng.residency, spec.num_experts, cfg["hidden_size"],
                                                      cfg["moe_intermediate_size"], quant, eng.phase)
    if word_vectors:
        from engine.runtime.word_vectors import install

        install(lm, spec, rows=word_vectors)
    _materialize_by_shard(lm, spec)
    eng.load_s = time.perf_counter() - t0
    return eng


_EVICT_WINDOW = 1 << 30


def _materialize_by_shard(lm, spec: FlintSpec) -> None:
    """Evaluate parameters one checkpoint shard at a time, evicting each shard from the page cache
    after its tensors are copied into MLX buffers. A plain mx.eval(lm.parameters()) leaves the whole
    17 GB checkpoint in the file cache next to the 17 GB of MLX copies; on a 24 GB machine macOS
    answered by swapping (H1.1 attempt 1 tripped the 1 GB swap-growth guard during load)."""
    from mlx.utils import tree_flatten

    from engine.common.pagecache import evict_range

    by_shard: dict[str, list] = {}
    for name, arr in tree_flatten(lm.parameters()):
        t = spec.tensors.get(name) or spec.tensors.get(f"language_model.{name}")
        by_shard.setdefault(t.shard if t else "", []).append((t, arr))
    for shard in sorted(k for k in by_shard if k):
        items = sorted(by_shard.pop(shard), key=lambda ta: ta[0].start)
        group, lo, hi = [], None, 0
        for t, arr in items + [(None, None)]:
            if t is None or (group and t.start + t.nbytes - lo > _EVICT_WINDOW):
                mx.eval([a for a in group])  # ~1 GiB of tensors, contiguous in the file
                evict_range(spec.path / shard, lo, hi - lo)
                group, lo = [], None
            if t is not None:
                lo = t.start if lo is None else lo
                hi = t.start + t.nbytes
                group.append(arr)
    if "" in by_shard:  # parameters not found in the checkpoint index (e.g. renamed by sanitize)
        mx.eval([a for _, a in by_shard.pop("")])


def close_engine(eng: Engine) -> None:
    """Release file descriptors and MLX buffers held by an engine."""
    if eng.prefiller is not None:
        mx.synchronize()
        eng.prefiller.close()
        eng.prefiller = None
    if eng.gates is not None:
        eng.gates.close()
    if eng.runtime is not None:
        eng.runtime.close()
        eng.runtime = None
    if eng.store is not None:
        eng.store.close()
    eng.lm = eng.rolling = eng.gates = None
    eng.residency = None
    mx.clear_cache()
    if eng.prev_wired_limit is not None:
        mx.set_wired_limit(eng.prev_wired_limit)
        eng.prev_wired_limit = None


@dataclass
class GenResult:
    prompt_ids: list[int]
    tokens: list[int]
    topk_ids: np.ndarray            # [T, k] for each generated token
    topk_logits: np.ndarray         # [T, k] float32
    routes: dict                    # phase -> (positions, experts, weights)
    ttft_s: float
    decode_step_s: list[float]
    prefill_chunks: int
    hit_eos: bool
    kv_bytes: int = 0               # attention KV cache bytes at the end of generation
    decode_t_ns: list = field(default_factory=list)  # perf_counter_ns at the end of each decode step
    kv: list | None = None          # with keep_kv: the attention caches, to continue the conversation

    @property
    def tpot_s(self) -> float:
        return float(np.mean(self.decode_step_s)) if self.decode_step_s else float("nan")


@contextmanager
def _decode_settings(eng: Engine):
    """The options that change a process- or thread-wide setting, for the duration of one decode step."""
    old = sys.getswitchinterval()
    try:
        if eng.decode_switch_us is not None:
            sys.setswitchinterval(eng.decode_switch_us * 1e-6)
        limits = {} if eng.decode_buffer_mb is None else {"MLX_MAX_MB_PER_BUFFER": eng.decode_buffer_mb}
        if eng.gates is not None and eng.gates.threaded:         # what follows a pass is queued while its last gates are closed: no splitting (gated.py)
            limits = {"MLX_MAX_MB_PER_BUFFER": 1 << 20, "MLX_MAX_OPS_PER_BUFFER": 1 << 20}
        with mx.config.scoped_update(**limits) if limits else nullcontext():
            yield
    finally:
        sys.setswitchinterval(old)


def eos_ids(eng: Engine) -> set[int]:
    eos = eng.spec.config.get("eos_token_id")
    return set(eos) if isinstance(eos, (list, tuple)) else set() if eos is None else {eos}


class BestLogits:
    """The k best logits of every generated token. Worked out at the end, or for 128 tokens at once: sorting the vocabulary is not part of
    generating a token, and must not be measured as if it were."""

    def __init__(self, k: int):
        self.k, self.held, self.n, self.ids, self.values = k, [], 0, [], []

    def add(self, logits) -> None:
        """logits [n, vocabulary] float32, evaluated."""
        if self.k:
            self.held.append(logits)
            self.n += len(logits)
            if self.n >= 128:
                self._sort()

    def _sort(self) -> None:
        for lg in self.held:
            part = mx.argpartition(-lg, kth=self.k - 1, axis=-1)[:, : self.k]
            vals = mx.take_along_axis(lg, part, axis=-1)
            order = mx.argsort(-vals, axis=-1)
            self.ids.append(np.array(mx.take_along_axis(part, order, axis=-1)))
            self.values.append(np.array(mx.take_along_axis(vals, order, axis=-1)))
        self.held, self.n = [], 0

    def rows(self) -> tuple[np.ndarray, np.ndarray]:
        self._sort()
        return tuple(np.concatenate(a) if a else np.zeros((0, 0)) for a in (self.ids, self.values))


def _logits_last(lm, h) -> mx.array:
    # LanguageModel.__call__ casts hidden to fp32 before lm_head; we do the same on the last row.
    return lm.lm_head(h[:, -1:, :].astype(mx.float32))[0, -1]


def run_to_end(steps) -> GenResult:
    """Everything a generator of `generate_steps` or `speculative_steps` does, without looking at the tokens on the way."""
    while True:
        try:
            next(steps)
        except StopIteration as e:
            return e.value


def generate(eng: Engine, prompt_ids: list[int], max_new_tokens: int, **kw) -> GenResult:
    """`generate_steps` from beginning to end."""
    return run_to_end(generate_steps(eng, prompt_ids, max_new_tokens, **kw))


def generate_steps(eng: Engine, prompt_ids: list[int], max_new_tokens: int, *, prefill_chunk: int = 512,
                   topk: int = 8, stop_on_eos: bool = False, record_routes: bool = True, kv: list | None = None,
                   keep_kv: bool = False, sampling=None):
    """Generator: yields the list of new tokens after every pass and returns the GenResult. To end early, stop asking and `close()` it:
    between two passes `kv` holds every yielded token but the last, and nothing is running.
    Picks the most likely token, or what `sampling` (engine/runtime/sampling.py) draws. topk=0: do not record the best logits.
    To continue a conversation, pass the previous result's `kv` (from keep_kv=True) and only
    the NEW tokens; the last generated token was never fed to the model, so it is the first of them. `kv` is
    updated in place. The route hook (if any) is always removed again, even on exceptions or a
    MemWatch interrupt, so engines can be reused across requests without accumulating wrappers."""
    rec = RouteRecorder(eng.spec.moe_layers).install(eng.lm) if record_routes else None
    if eng.runtime is not None:
        eng.runtime.on_request_start()
    if eng.budget is not None:
        eng.budget.tick(where="request")       # before a new prompt: nothing running
    try:
        return (yield from _generate(eng, rec, prompt_ids, max_new_tokens, prefill_chunk, topk, stop_on_eos, kv, keep_kv, sampling))
    finally:
        if eng.gates is not None:
            eng.gates.settle()
        if eng.runtime is not None:
            mx.synchronize()            # no kernel may still read a slot before pins are dropped
            if eng.prefiller is not None:
                eng.prefiller.reset()   # no-op unless prefill was interrupted
            eng.runtime.on_request_end()
        if rec is not None:
            rec.uninstall()


def _generate(eng: Engine, rec, prompt_ids, max_new_tokens, prefill_chunk, topk, stop_on_eos, kv=None, keep_kv=False, sampling=None):
    lm = eng.lm
    from engine.runtime.kv import kv_nbytes, make_kv

    cache = make_kv(lm, eng.kv) if kv is None else kv
    start = int(cache[0].offset)        # tokens already in the conversation
    eos = eos_ids(eng)

    toks, best, steps, t_ns = [], BestLogits(topk), [], []

    def emit(logits, position):
        """The token at `position`, counted from the start of the conversation."""
        toks.append(int(mx.argmax(logits).item()) if sampling is None else sampling.pick(logits, position))
        return toks[-1]

    t0 = time.perf_counter()
    n_chunks = 0
    h = None
    if eng.prefiller is not None:
        eng.phase["phase"] = "prefill"
        h = eng.prefiller.run(lm, list(prompt_ids), cache, prefill_chunk, rec, start=start)
        logits = _logits_last(lm, h).astype(mx.float32)
        mx.eval(logits)
        n_chunks = -(-len(prompt_ids) // prefill_chunk)
    for s in range(0, len(prompt_ids) if eng.prefiller is None else 0, prefill_chunk):
        chunk = prompt_ids[s : s + prefill_chunk]
        eng.phase["phase"] = "prefill"
        h = lm.model(mx.array([chunk]), cache=cache)
        last = s + prefill_chunk >= len(prompt_ids)
        logits = _logits_last(lm, h).astype(mx.float32) if last else None
        mx.eval([c.state for c in cache] + ([logits] if last else [h]))
        if rec:
            rec.flush("prefill", start + s)
        n_chunks += 1
    pos = start + len(prompt_ids)
    tok = emit(logits, pos)
    ttft = time.perf_counter() - t0
    best.add(logits[None])
    hit_eos = tok in eos
    yield [tok]

    for _ in range(max_new_tokens - 1):
        if stop_on_eos and hit_eos:
            break
        ts = time.perf_counter()
        eng.phase["phase"] = "decode"
        with _decode_settings(eng):
            step = eng.gates or eng.rolling
            h = lm.model(mx.array([[tok]]), cache=cache) if step is None else step.step(lm, tok, cache)
            logits = _logits_last(lm, h).astype(mx.float32)
            mx.eval(logits)
            if eng.gates is not None and eng.gates.failed():
                eng.gates.undo(cache)
                logits = _logits_last(lm, lm.model(mx.array([[tok]]), cache=cache)).astype(mx.float32)
                mx.eval(logits)
        if rec:
            rec.flush("decode", pos)
        tok = emit(logits, pos + 1)
        if eng.budget is not None:
            eng.budget.tick(cache, where="decode")     # the token is evaluated: a safe point for a resize
        steps.append(time.perf_counter() - ts)
        t_ns.append(time.perf_counter_ns())
        best.add(logits[None])
        hit_eos = hit_eos or tok in eos
        pos += 1
        yield [tok]

    routes = {ph: rec.stacked(ph) for ph in ("prefill", "decode")} if rec else {}
    kv_bytes = kv_nbytes(cache)
    topk_ids, topk_logits = best.rows()
    return GenResult(prompt_ids=list(prompt_ids), tokens=toks, topk_ids=topk_ids, topk_logits=topk_logits,
                     routes=routes, ttft_s=ttft, decode_step_s=steps, prefill_chunks=n_chunks, hit_eos=hit_eos,
                     kv_bytes=kv_bytes, decode_t_ns=t_ns, kv=cache if keep_kv else None)


def score(eng: Engine, ids: list[int], *, prefill_chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Teacher-forced pass over `ids`: (negative log-likelihood of ids[1:], most likely next token at the same positions)."""
    from engine.runtime.kv import make_kv

    lm, kv = eng.lm, make_kv(eng.lm, eng.kv)
    if eng.runtime is not None:
        eng.runtime.on_request_start()
    try:
        eng.phase["phase"] = "prefill"
        starts = range(0, len(ids), prefill_chunk)
        if eng.prefiller is not None:
            hs = eng.prefiller.run(lm, list(ids), kv, prefill_chunk, all_hidden=True)
        else:
            hs = []
            for s in starts:
                hs.append(lm.model(mx.array([ids[s : s + prefill_chunk]]), cache=kv))
                mx.eval(hs[-1], [c.state for c in kv])
        nll, top = [], []
        for s, h in zip(starts, hs):
            target = mx.array(ids[s + 1 : s + 1 + h.shape[1]])
            if target.size == 0:
                continue
            logits = lm.lm_head(h[0, : target.size].astype(mx.float32))
            n = mx.logsumexp(logits, axis=-1) - mx.take_along_axis(logits, target[:, None], axis=-1)[:, 0]
            t = mx.argmax(logits, axis=-1)
            mx.eval(n, t)                  # one chunk at a time: [512, vocabulary] float32 is 0.3 GB
            nll.append(np.array(n))
            top.append(np.array(t))
        return np.concatenate(nll), np.concatenate(top)
    finally:
        if eng.runtime is not None:
            mx.synchronize()
            if eng.prefiller is not None:
                eng.prefiller.reset()
            eng.runtime.on_request_end()
