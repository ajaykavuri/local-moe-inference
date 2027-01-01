"""The engine setups that were measured (benchmarks/spec_ab.py) and the one the chat uses: the fastest that fits.

`Arms` builds an engine once and switches it between setups. `FastEngine` picks the setup and the cache size for a conversation, and gives
memory back while it runs when the Mac needs it. Neither changes the output: every setup produces the same tokens."""

from __future__ import annotations

import json
import time

from engine.common.sysinfo import REPO_ROOT, on_ac_power

ACTIVATION_MAPS = REPO_ROOT / "runs/activation_maps.npz"        # written by engine.prefetch.activation_eval
LOOKAHEAD_MAPS = REPO_ROOT / "runs/lookahead_maps.npz"          # written by engine.prefetch.lookahead_eval
WORDS = 4096                                            # word vectors kept in RAM by arms with v=1
LOOK_CUTS = {3.3: (0.4, 0.6), 8.3: (0.3, 0.4)}          # chosen on validation
STOPPER = REPO_ROOT / "configs/spec_stopper.json"
DFLASH = ("incoai/Flint-DFlash2", "39b0a7f7a12a14461b9eac8d90a9fcec24168889")


def dflash_path() -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(DFLASH[0], revision=DFLASH[1], allow_patterns=["*.json", "*.safetensors", "README.md"], local_files_only=True)


def parse(arm: str) -> dict:
    kind, _, rest = {"none": "plain", "early-6": "plain:pf=early"}.get(arm, arm).partition(":")
    given = {k: v if k == "pf" else float(v) if "." in v else int(v) for k, v in (x.split("=") for x in rest.split(",") if x)}
    pf = given.get("pf", "none")
    o = {"kind": kind, "pf": pf, "k": 0 if kind == "plain" else 7, "m": 0 if pf == "none" else 6, "r": 2 if pf == "look" else 16, "w": 0, "h": 0, "g": 0, "f": 0, "v": 0, "b": 0, "stop": 0, "t": 0}
    if kind not in ("plain", "dflash", "copy", "self", "stall") or pf not in ("none", "early", "look") or set(given) - set(o) - {"s", "us"} or (pf == "none" and "m" in given):
        raise ValueError(f"bad arm {arm!r}")
    o |= given
    return {"s": min(64, 2 * o["m"] * (o["k"] + 1))} | o


def stop_key(a: dict, budget_gb: float, sampled: bool = False) -> str:
    """The cost of a pass depends on the engine around the drafter, so each combination has its own rule; drawn tokens match drafts less often."""
    return f"{a['kind']}|{budget_gb} GB|pf={a['pf']},w={a['w']}" + (",g" if a["g"] else "") + (",f" if a["f"] else "") + (",sampled" if sampled or a["t"] else "")


def rule_for(rules: dict, a: dict, budget_gb: float, sampled: bool = False) -> dict | None:
    """The drafting rule measured for this setup; without one for f=1, that of the same setup before it."""
    return rules.get(stop_key(a, budget_gb, sampled)) or rules.get(stop_key(a | {"f": 0}, budget_gb, sampled))


def tuned_policy_kw(policy: str, budget_gb: float) -> dict:
    """Policy parameters chosen on the VAL split by `python -m engine.cache.tune` for this budget."""
    t = json.loads((REPO_ROOT / "configs/cache_tuned.json").read_text())["budgets"]
    key = min(t, key=lambda k: abs(float(k) - budget_gb))
    if abs(float(key) - budget_gb) > 1e-6:
        raise SystemExit(f"no tuned parameters for {budget_gb} GB (tuned: {sorted(t)}); run engine.cache.tune")
    return t[key][policy]["policy_kw"]


class Arms:
    """Builds the engine once and switches it between arms. An arm is a drafter and its options, see benchmarks/spec_ab.py.
    wait_mode: "warm" keeps the GPU awake during reads (all benchmarks); "auto" does so on AC power only.
    form: how the experts are stored, see storage.packer.compact.open_experts."""

    def __init__(self, config, arms, budget_gb, *, timeline=False, bits=8, wait_mode="warm", form="auto"):
        from engine.adapters.flint.spec import load_model_config, spec_from_config
        from engine.cache.manager import CacheConfig
        from engine.prefetch.activation import EnginePredictor, LookaheadPredictor
        from engine.runtime.engine import build_engine
        from engine.storage.io.aio import IOPool, PriorityIOPool
        from engine.runtime.lean import LeanDrafter
        from engine.runtime.speculative import CopyDrafter, DFlashDrafter, SelfDrafter, StallDrafter
        from engine.storage.manifest.build import manifest_path_from_config
        from engine.storage.packer.compact import open_experts
        from engine.traces.popularity import prefill_popularity

        self.cfg, self.spec, self.config = load_model_config(config), spec_from_config(config), config
        self.arms, self.budget = {a: parse(a) for a in arms}, budget_gb * 1e9
        store = open_experts(config, self.spec.path, form)
        self.nb = store.nbytes
        smax, near = max(a["s"] for a in self.arms.values()), any(a["pf"] == "early" for a in self.arms.values())
        self.eng = build_engine(self.spec, "cached", json.loads(manifest_path_from_config(config).read_text()), wait_mode=wait_mode, record_events=timeline,
                                word_vectors=WORDS if any(a["v"] for a in self.arms.values()) else 0,
                                store=store, prefill_hot=prefill_popularity(),
                                predictor=EnginePredictor.load(ACTIVATION_MAPS) if near and ACTIVATION_MAPS.exists() else None, prefetch_m=6,
                                cache_cfg=CacheConfig(int(self.budget // self.nb), 256, policy="tinylfu", phase_mode="separate", prefetch_slots=max(smax, 6),
                                                      policy_kw=tuned_policy_kw("tinylfu", budget_gb)))
        rt = self.eng.runtime
        rt.from_x = True                                # both predictors look at the router's input; `near` may be missing
        self.near, self.look, self.ios = rt.predictor, None, {("fifo", 16, False): rt.io}
        if any(a["pf"] == "look" for a in self.arms.values()):
            self.look = LookaheadPredictor.load(LOOKAHEAD_MAPS, cuts=LOOK_CUTS[budget_gb], m=6, top_k=self.spec.top_k)
        for a in self.arms.values():
            key = self._readers(a)
            if key not in self.ios:
                self.ios[key] = (PriorityIOPool(rt.store, rt.pool.host, workers=a["r"], urgent=bool(a["f"])) if a["pf"] == "look"
                                 else IOPool(rt.store, rt.pool.host, workers=a["r"]))
        self.drafters, self.gates = {}, {}
        for a in self.arms.values():
            if a["kind"] == "dflash" and "dflash" not in self.drafters:
                self.drafters["dflash"] = DFlashDrafter(self.eng.lm, dflash_path(), bits=bits or None)
                self.drafters["lean"] = LeanDrafter(self.drafters["dflash"])
                if hasattr(self.eng.lm.model.embed_tokens, "pin"):
                    self.eng.lm.model.embed_tokens.pin([self.drafters["dflash"].cfg.mask_token_id])
            elif a["kind"] == "copy":
                self.drafters["copy"] = CopyDrafter()
            elif a["kind"] == "self":
                self.drafters["self"] = SelfDrafter(self.eng)
            elif a["kind"] == "stall":
                self.drafters["stall"] = StallDrafter(self.eng)
        self.stoppers = json.loads(STOPPER.read_text()) if STOPPER.exists() else {}

    def set(self, arm: str, budget_gb: float | None = None) -> int:
        """Prepare a pass of `arm`, with another cache size if given; returns the size in slots. Also between two passes of an answer."""
        a, rt = self.arms[arm], self.eng.runtime
        if budget_gb is not None:
            self.budget = budget_gb * 1e9
            if self.look is not None:
                self.look.cuts = LOOK_CUTS[budget_gb]
        rt._drain()
        rt.cache.release()
        rt.M, rt.early, rt.min_score, rt.look = a["m"], True, -float("inf"), a["pf"] == "look"
        rt.predictor, rt.io = self.look if rt.look else self.near, self.ios[self._readers(a)]
        if rt.look:
            rt.predictor.m = a["m"]
        rt.cache.prefetch_limit = a["s"]
        rt.warm_queue, self.eng.decode_buffer_mb, self.eng.decode_switch_us = (True, 1 << 20, 20) if a["w"] else (False, None, None)
        self.eng.gates = self._gates(a["g"], bool(a["f"]))
        if a["kind"] == "stall":
            self.drafters["stall"].piece_s = a.get("us", 160) * 1e-6
        extra = self.drafters[a["kind"]].nbytes if a["kind"] in self.drafters else 0
        if rt.look:
            extra += self.look.nbytes // 2                    # one layer ahead is in every arm; the second is paid for
            if a["b"] and self.near is None:
                extra -= self.look.nbytes // 2                # the maps for one layer ahead alone, which used to be in RAM as well
        if a["v"]:
            extra -= self.eng.lm.model.embed_tokens.saved     # the memory of the word vectors that stay on the SSD
        slots = int((self.budget - extra) // self.nb) - a["s"] + (2 * rt.E if a["b"] else 0)
        self.eng.prefiller.borrow(bool(a["b"]))               # before the pool grows into the memory of the prompt buffers
        if slots != rt.cfg.capacity_slots:
            rt.resize(slots)
        return slots

    @staticmethod
    def _readers(a: dict) -> tuple:
        look = a["pf"] == "look"
        return "sorted" if look else "fifo", a["r"], look and bool(a["f"])

    def _gates(self, lead: int, threaded: bool):
        if not lead:
            return None
        if (lead, threaded) not in self.gates:
            from engine.runtime.gated import GatedDecode

            self.gates[lead, threaded] = GatedDecode(self.eng.runtime, lead=lead, threaded=threaded)
        return self.gates[lead, threaded]

    def drafter(self, a: dict):
        return self.drafters.get("lean" if a["kind"] == "dflash" and a["f"] else a["kind"])

    def sampling(self, seed: tuple[int, ...]):
        """Drawing with the settings the checkpoint recommends."""
        from pathlib import Path

        from engine.runtime.sampling import Sampling

        g = json.loads((Path(self.spec.path) / "generation_config.json").read_text())
        return Sampling(g["temperature"], g["top_p"], g["top_k"], seed)

    def generate(self, arm: str, ids, max_new: int, seed: tuple[int, ...] = (0,)):
        from engine.runtime.engine import generate
        from engine.runtime.speculative import generate_speculative

        a, chunk = self.arms[arm], self.cfg["runtime"]["prefill_chunk"]
        if a["kind"] == "plain":
            return generate(self.eng, ids, max_new, prefill_chunk=chunk, sampling=self.sampling(seed) if a["t"] else None)
        return generate_speculative(self.eng, ids, max_new, self.drafter(a), k=a["k"], stopper=self.stopper(arm), prefill_chunk=chunk, head_start=bool(a["h"]), lean=bool(a["f"]),
                                    sampling=self.sampling(seed) if a["t"] else None)

    def stopper(self, arm: str, sampled: bool = False):
        """The rule for how many drafted tokens to verify, fitted for this arm and cache size (and for drawn tokens), or None."""
        from engine.runtime.speculative import Stopper

        a = self.arms[arm]
        if not a["stop"]:
            return None
        s = rule_for(self.stoppers, a, self.budget / 1e9, sampled)
        if s is None:
            raise KeyError(f"no drafting rule for {arm} at {self.budget / 1e9} GB (benchmarks/spec_calibrate.py)")
        return Stopper(s["cost_ms"], tuple(s["calib"]), a["k"], s["draft_ms"])

    def close(self):
        from engine.runtime.engine import close_engine

        rt = self.eng.runtime
        rt._drain()
        for g in self.gates.values():
            g.close()
        self.gates.clear()
        self.eng.gates = None
        rt.io, rt.look = self.ios.pop(("fifo", 16, False)), False
        for io in self.ios.values():
            io.close()
        for d in reversed(self.drafters.values()):
            d.close()
        self.drafters.clear()
        self.ios.clear()                                # they hold views of the expert pool
        close_engine(self.eng)
        self.near = self.look = None


# ---------------------------------------------------------------------------------- the engine for a conversation
class Runner:
    """An engine as the chat sees it. This one keeps whatever setup it was given; `FastEngine` chooses."""

    def __init__(self, eng, drafter=None, *, stopper=None, k: int = 7, chunk: int = 512):
        from engine.runtime.engine import eos_ids

        self.eng, self.drafter, self.stopper, self.k, self.chunk = eng, drafter, stopper, k, chunk
        self.stop_ids, self.notes, self.lean = eos_ids(eng), [], False

    def new_kv(self) -> list:
        from engine.runtime.kv import make_kv

        if self.drafter is not None:
            self.drafter.forget()
        return make_kv(self.eng.lm, self.eng.kv)

    def before_turn(self, sampled: bool) -> None: ...
    """Nothing is running and a message is about to be fed."""

    def check_memory(self) -> str | None: ...
    """Called between passes. May shrink the engine, and then says what it did."""

    def steps(self, ids: list[int], kv: list, max_new: int, sampling=None, cancel=None):
        """Generator of token lists; see engine.generate_steps. `cancel`: asked while the prompt is processed, True raises prefill.Cancelled."""
        from engine.runtime.engine import generate_steps
        from engine.runtime.speculative import speculative_steps

        kw = dict(prefill_chunk=self.chunk, topk=0, stop_on_eos=True, record_routes=False, kv=kv, sampling=sampling)
        prefiller = self.eng.prefiller
        prefiller.cancel = cancel
        try:
            if self.drafter is None:
                return (yield from generate_steps(self.eng, ids, max_new, **kw))
            return (yield from speculative_steps(self.eng, ids, max_new, self.drafter, stopper=self.stopper, k=self.k, lean=self.lean, **kw))
        finally:
            prefiller.cancel = None

    def close(self) -> None:
        from engine.runtime.engine import close_engine

        if self.eng is not None:
            close_engine(self.eng)
            self.eng = self.drafter = None


BEST = "dflash:k=7,stop=1,pf=look,w=1,g=8,f=1,v=1,b=1"    # the fastest setup, on AC power (docs/reports/sprint6_speed.md)
GB = 10**9
SIZES = {"large": 8.3, "small": 3.3}                    # GB for experts: the two sizes the cut-offs and the drafting costs were measured for
FOOTPRINT = {"large": 11.5 * GB, "small": 6.5 * GB}     # the whole process while answering (docs/reports/gpu_handoff.md)
LOW = 3.0 * GB                                          # macOS starts to swap with 1.9-3.7 GB still available (engine/runtime/budget.py)


def choose_size(available: float) -> str:
    return "large" if available - FOOTPRINT["large"] >= LOW else "small"


class FastEngine(Runner):
    """memory: "large", "small" or "auto" (large if enough memory is free). With "auto" the engine goes from large to small when memory runs
    short; with "large" only when macOS swaps because of it. It never grows again by itself.
    sampled: every answer will use drawn tokens. Then the small size does not load the draft model, because it would not be used."""

    def __init__(self, config="configs/flint.yaml", *, memory: str = "auto", drafting: bool = True, sampled: bool = False, probe=None, clock=time.monotonic):
        from engine.runtime.budget import SystemProbe

        self.probe, self.clock, self.auto = probe or SystemProbe(), clock, memory == "auto"
        self.size = choose_size(self.probe()["available"]) if self.auto else memory
        self.rules = json.loads(STOPPER.read_text())
        drafting = drafting and not (sampled and self.size == "small" and not self._pays(parse(BEST), SIZES["small"], True))
        notes, kind, pf = [], "dflash:k=7,stop=1" if drafting else "plain", "pf=look,w=1"
        if drafting:
            try:
                dflash_path()
            except Exception:                           # not downloaded
                kind = "plain"
                notes.append(f"No draft model, so answers are slower. To get it (0.8 GB): hf download {DFLASH[0]} --revision {DFLASH[1]}")
        if not (LOOKAHEAD_MAPS.exists() and ACTIVATION_MAPS.exists()):
            kind, pf = "plain", "w=1"
            notes.append("No tables for reading ahead, so answers are slower. To make them: python -m engine.traces.router_inputs, then "
                         "python -m engine.prefetch.activation_eval and python -m engine.prefetch.lookahead_eval")
        # (drafting?, on AC power?) -> setup
        self.names = {(d, ac): f"{k}{',' if ':' in k else ':'}{pf}{',g=8,f=1' if ac else ''},v=1,b=1" for d, k in ((True, kind), (False, "plain")) for ac in (True, False)}
        self.x = Arms(config, sorted(set(self.names.values())), SIZES[self.size], wait_mode="auto")
        super().__init__(self.x.eng, chunk=self.x.cfg["runtime"]["prefill_chunk"])
        self.notes, self.arm, self._swap, self._checked = notes, None, None, -1e18
        self.before_turn(False)

    def before_turn(self, sampled: bool) -> None:
        """On battery the GPU gates stay off: what they cost there was never measured."""
        ac = on_ac_power()
        arm = self.names[True, ac]
        a = self.x.arms[arm]
        if a["stop"] and not (self._pays(a, SIZES[self.size], sampled) and all(rule_for(self.rules, a, gb, sampled) for gb in SIZES.values())):
            arm = self.names[False, ac]
        self._use(arm, sampled)

    def _pays(self, a: dict, gb: float, sampled: bool) -> bool:
        """Was drafting measured in this setup, and was it faster on held-out prompts?"""
        rule = rule_for(self.rules, a, gb, sampled)
        return rule is not None and rule.get("pays", True)

    def _use(self, arm: str, sampled: bool) -> None:
        self.x.set(arm, SIZES[self.size])
        self.arm, self.sampled = arm, sampled
        a = self.x.arms[arm]
        self.drafter, self.k, self.lean = self.x.drafter(a), a["k"], bool(a["f"])
        new = self.x.stopper(arm, sampled)
        if self.stopper is not None and new is not None:
            vars(self.stopper).update(vars(new))        # an answer that is under way holds on to the object
        else:
            self.stopper = new

    def check_memory(self) -> str | None:
        """At most once per second. First the two buffers for reading prompts go (0.7 GB, back with the next message), then the cache shrinks."""
        now = self.clock()
        if now - self._checked < 1.0:
            return None
        self._checked, s = now, self.probe()
        grew = self._swap is not None and s["swap_used"] - self._swap > 64 * 2**20
        self._swap = s["swap_used"]
        if not (grew or (self.auto and s["available"] < LOW)):
            return None
        stage = self.eng.prefiller.stage
        if stage.pool.nbytes:
            stage.unload()
            return None
        if self.size == "small":
            return None
        self.size = "small"
        self._use(self.arm, self.sampled)
        return "Memory is short: the expert cache went from 8.3 to 3.3 GB. Answers stay the same but get slower."

    def describe(self) -> str:
        a = self.x.arms[self.arm]
        return (f"{SIZES[self.size]} GB for experts, {'with' if a['kind'] == 'dflash' else 'without'} draft model" + ("" if a["g"] else ", power-saving on battery"))

    def close(self) -> None:
        if self.eng is not None:
            self.x.close()
            self.x = self.eng = self.drafter = self.stopper = None
