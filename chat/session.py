"""A conversation with the model, without any interface: text in, events out.

    session = ChatSession(engine, tokenizer)               # engine: engine.runtime.profiles.FastEngine, or a Runner around any engine
    for event in session.send("Hello"):                    # Text(kind, text) ..., Notice(text) perhaps, one Done(reason, stats) at the end
        ...
    session.stop()                                         # from any thread: ends the answer after the current pass
    session.reset()                                        # a new conversation on the same engine
    session.close()

Everything else has to be called from the thread that built the engine, because MLX ties its work to a thread.

The token ids are the conversation, not the text: turning text back into tokens can give other tokens. Each message feeds only what is new.
Flint can end its turn by generating `<|user|>` itself, so the token that ends an answer is never fed: the next message brings its own."""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field, replace

from engine.runtime.kv import checkpoint, restore
from engine.runtime.prefill import Cancelled
from engine.runtime.sampling import Sampling


@dataclass(frozen=True)
class Text:
    kind: str           # "thinking" or "answer"
    text: str

    def to_dict(self) -> dict:
        return {"event": "text", **asdict(self)}


@dataclass(frozen=True)
class Notice:
    """Something the user should know, not part of the answer."""

    text: str

    def to_dict(self) -> dict:
        return {"event": "notice", **asdict(self)}


@dataclass(frozen=True)
class Done:
    """reason: "end" (the model finished), "stopped" (by `stop`; what was said stays in the conversation), "cancelled" (stopped before the
    first word; the message was taken back), "length" (`max_new` reached; there is no such limit by default) or "context" (the conversation is full)."""

    reason: str
    stats: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"event": "done", **asdict(self)}


class ContextFull(ValueError):
    pass


class ChatSession:
    def __init__(self, engine, tokenizer, *, system: str | None = None, sampling: Sampling = Sampling(), max_context: int = 32_768):
        self.engine, self.tokenizer, self.system, self.max_context = engine, tokenizer, system, max_context
        self._base, self._conversation = sampling, 0
        self._think, self._end_think = (tokenizer.convert_tokens_to_ids(t) for t in ("<think>", "</think>"))
        self._stop = threading.Event()
        self._begin()

    # ------------------------------------------------------------------ the conversation
    def _begin(self) -> None:
        self.kv = self.engine.new_kv()
        self.ids: list[int] = []            # every token the model was fed
        self._carry: list[int] = []         # said by the model, but not fed yet
        self.sampling = replace(self._base, seed=(*self._base.seed, self._conversation))

    def reset(self, system: str | None = None) -> None:
        """Forget the conversation. `system`: new instructions for the next one; None keeps the present ones, "" removes them."""
        import mlx.core as mx

        if system is not None:
            self.system = system or None
        self._conversation += 1
        self.kv = None
        self._begin()
        mx.clear_cache()

    def render(self, text: str) -> list[int]:
        """The tokens a message adds, by the checkpoint's own chat template."""
        first = [{"role": "system", "content": self.system}] if self.system and not self.ids else []
        s = self.tokenizer.apply_chat_template([*first, {"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
        return list(self.tokenizer.encode(s, add_special_tokens=False))

    @property
    def context(self) -> int:
        """Tokens of the conversation so far."""
        return len(self.ids) + len(self._carry)

    # ------------------------------------------------------------------ one message
    def stop(self) -> None:
        self._stop.set()

    def send(self, text: str, *, max_new: int | None = None):
        """Generator of events. The model may think and answer until the conversation is full, unless `max_new` sets a limit in tokens.
        If the generator is closed early, the answer counts as stopped. On an error the message is taken back, and the conversation can
        go on from before it."""
        self._stop.clear()
        ids = self._carry + self.render(text)
        room = self.max_context - len(self.ids) - len(ids)
        if room < 1:
            raise ContextFull(f"The conversation has {self.context} tokens and this message {len(ids) - len(self._carry)}, but the limit is "
                              f"{self.max_context}. Start a new conversation.")
        self.engine.before_turn(self.sampling.temperature > 0)
        saved, out, words, notice = checkpoint(self.kv), [], _Words(self), self.engine.check_memory()
        t0, first = time.perf_counter(), None
        steps = self.engine.steps(ids, self.kv, room if max_new is None else min(max_new, room), None if self.sampling.temperature == 0 else self.sampling, self._stop.is_set)
        reason = None
        try:
            if notice:
                yield Notice(notice)
            for new in steps:
                out += new
                first = first or time.perf_counter() - t0
                for kind, piece in words.add(new):
                    yield Text(kind, piece)
                notice = self.engine.check_memory()
                if notice:
                    yield Notice(notice)
                if self._stop.is_set() and out[-1] not in self.engine.stop_ids:
                    reason = "stopped"
                    break
            steps.close()
        except GeneratorExit:                                   # nobody listens any more: raised at a yield, so between two passes
            steps.close()
            self._keep(ids, out, words) if out else restore(self.kv, saved)
            raise
        except Cancelled:
            steps.close()
            restore(self.kv, saved)
            yield Done("cancelled", {"context": self.context, "max_context": self.max_context})
            return
        except BaseException:
            steps.close()
            restore(self.kv, saved)
            raise
        del saved
        seconds = time.perf_counter() - t0
        if reason is None:
            reason = "end" if out[-1] in self.engine.stop_ids else "context" if len(out) == room else "length"
        self._keep(ids, out, words)
        yield Done(reason, {"prompt_tokens": len(ids), "tokens": len(out), "thinking_tokens": words.thought, "first_token_s": first, "seconds": seconds,
                            "tokens_per_s": (len(out) - 1) / (seconds - first) if len(out) > 1 else None, "context": self.context, "max_context": self.max_context})

    def _keep(self, ids: list[int], out: list[int], words: "_Words") -> None:
        ended = out[-1] in self.engine.stop_ids
        self.ids += ids + out[:-1]
        self._carry = [] if ended else out[-1:]
        if words.thinking and out[-1] != self._end_think:       # broken off in the middle of a thought: close it, or the next answer would be read as one
            self._carry.append(self._end_think)

    def close(self) -> None:
        self.kv = None
        self.engine.close()


class _Words:
    """Tokens to pieces of text. An incomplete character is held back until the rest of it arrives."""

    def __init__(self, session: ChatSession):
        self.s, self.tok = session, session.tokenizer.backend_tokenizer
        self.thought = 0
        self._switch(False)

    def _switch(self, thinking: bool) -> None:
        from tokenizers.decoders import DecodeStream

        self.thinking, self.blank, self.stream = thinking, True, DecodeStream(skip_special_tokens=True)

    def add(self, tokens: list[int]) -> list[tuple[str, str]]:
        out = []
        for t in tokens:
            if t in (self.s._think, self.s._end_think):
                self.thought += 1
                self._switch(t == self.s._think)
                continue
            if t in self.s.engine.stop_ids:
                continue
            self.thought += self.thinking
            piece = self.stream.step(self.tok, t) or ""
            if self.blank:                                      # empty lines before the first word
                piece = piece.lstrip()
                self.blank = not piece
            kind = "thinking" if self.thinking else "answer"
            if piece and out and out[-1][0] == kind:
                out[-1] = (kind, out[-1][1] + piece)
            elif piece:
                out.append((kind, piece))
        return out
