"""The chat in the terminal: `python -m chat`. Only input and output; the conversation is in chat/session.py."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import sys
import termios
from contextlib import contextmanager
from pathlib import Path

from chat.session import ContextFull, Done, Notice, Text

LOCK = Path.home() / ".cache/moe_inference/engine.lock"
HELP = """Type a message and press Enter. Pasted text may have several lines; Option-Enter adds a line by hand.
  /new           forget the conversation and start another
  /system TEXT   give instructions for a new conversation (without TEXT: remove them)
  /stats         size of the conversation and how the engine runs
  /exit          leave (or Ctrl-D)
Ctrl-C stops an answer. Nothing is saved."""


class Screen:
    """Writes events. Thinking is dimmed on a terminal with colours; elsewhere it is marked with a line."""

    def __init__(self, write, *, colour: bool, hide_thinking: bool):
        self.write, self.colour, self.hide = write, colour, hide_thinking
        self.kind, self.fresh = None, True              # fresh: the cursor is at the start of a line

    def _out(self, s: str, dim: bool = False) -> None:
        if s:
            self.write(f"\x1b[2m{s}\x1b[0m" if dim and self.colour else s)
            self.fresh = s.endswith("\n")

    def line(self, s: str = "") -> None:
        self._out(("" if self.fresh else "\n") + s + "\n", dim=True)

    def show(self, e) -> None:
        if isinstance(e, Text):
            if e.kind != self.kind:
                if self.kind is not None:
                    self._out("\n" if self.fresh else "\n\n")
                self.kind = e.kind
                if e.kind == "thinking" and (self.hide or not self.colour):
                    self._out("thinking…\n", dim=True)
                elif e.kind == "answer" and not self.colour and not self.hide:
                    self._out("answer:\n")
            if e.kind == "answer" or not self.hide:
                self._out(printable(e.text), dim=e.kind == "thinking")
        elif isinstance(e, Notice):
            self.line(e.text)
        elif isinstance(e, Done):
            self.kind = None
            self.line(summary(e))
            self._out("\n")


def printable(s: str) -> str:
    """The model's text must not be able to control the terminal."""
    return "".join(c for c in s if c in "\n\t" or (ord(c) >= 32 and not 127 <= ord(c) < 160))


def summary(e: Done) -> str:
    s = e.stats
    if e.reason == "cancelled":
        return "[stopped before the answer began; the message was taken back]"
    end = {"stopped": "stopped · ", "length": "cut off at the length limit · ", "context": "the conversation is full, use /new · "}.get(e.reason, "")
    speed = f" · {s['tokens_per_s']:.0f} tokens/s" if s["tokens_per_s"] else ""
    return f"[{end}{s['tokens']} tokens{speed} · first word after {s['first_token_s']:.1f} s · conversation {s['context']:,} of {s['max_context']:,}]"


@contextmanager
def quiet_keys():
    """Keys pressed while the model talks do not show up inside the answer; they wait for the next prompt."""
    try:
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
    except (termios.error, ValueError, OSError):        # not a terminal
        yield
        return
    new = [*old[:3], old[3] & ~termios.ECHO, *old[4:]]
    termios.tcsetattr(fd, termios.TCSADRAIN, new)
    try:
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def answer(session, text: str, screen: Screen, max_new: int | None) -> None:
    """One message. Ctrl-C asks the session to stop instead of breaking into the engine's work."""
    old = signal.signal(signal.SIGINT, lambda *_: session.stop())
    try:
        with quiet_keys():
            for e in session.send(text, max_new=max_new):
                screen.show(e)
    except ContextFull as e:
        screen.line(f"{e} Type /new for that.")
    except Exception as e:                              # e.g. a failed read; the session has taken the message back
        screen.kind = None
        screen.line(f"That did not work ({type(e).__name__}: {e}). Your message was taken back; you can try again.")
    finally:
        signal.signal(signal.SIGINT, old)


def talk(session, read, screen: Screen, *, max_new: int | None = None, status=lambda: "") -> None:
    """Reads messages and commands until /exit or the end of the input. `read` returns a line, or raises EOFError or KeyboardInterrupt."""
    while True:
        try:
            text = read().strip()
        except KeyboardInterrupt:
            screen.line("Type /exit to leave.")
            continue
        except EOFError:
            return
        if not text:
            continue
        command, _, rest = text.partition(" ")
        if not text.startswith("/") or "\n" in command or "/" in command[1:]:       # a path such as /usr/bin is a message
            answer(session, text, screen, max_new)
        elif command == "/exit":
            return
        elif command == "/help":
            screen.line(HELP)
        elif command == "/new":
            session.reset()
            screen.line("New conversation.")
        elif command == "/system":
            session.reset(system=rest.strip())
            screen.line("New conversation with these instructions." if rest.strip() else "New conversation without instructions.")
        elif command == "/stats":
            screen.line(f"conversation: {session.context:,} of {session.max_context:,} tokens" + (f"\n{status()}" if status() else ""))
        else:
            screen.line(f"Unknown command {command}. /help shows all of them.")


def reader():
    """Input line with arrow keys, earlier messages (in memory only) and several lines when pasted."""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.history import InMemoryHistory
    from prompt_toolkit.key_binding import KeyBindings

    keys = KeyBindings()
    keys.add("escape", "enter")(lambda event: event.current_buffer.insert_text("\n"))
    p = PromptSession("> ", history=InMemoryHistory(), key_bindings=keys, prompt_continuation="  ", reserve_space_for_menu=0)
    return p.prompt


def only_one(path: Path = LOCK):
    """The model fills most of the memory, so there may be one chat at a time. Returns the open lock file, or None if another one runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m chat", description="Chat with Flint in the terminal.")
    ap.add_argument("--memory", choices=("auto", "large", "small"), default="auto",
                    help="large: about 11.5 GB, fastest; small: about 6.5 GB; auto (default): large if enough memory is free")
    ap.add_argument("--hide-thinking", action="store_true", help="show only that the model is thinking")
    ap.add_argument("--greedy", action="store_true", help="always the most likely word: same answer every time")
    ap.add_argument("--seed", type=int, help="repeat an earlier run's random choices")
    ap.add_argument("--no-drafting", action="store_true", help="do not use the small draft model")
    ap.add_argument("--max-new", type=int, help="longest answer in tokens, thinking included (default: no limit, until the conversation is full)")
    a = ap.parse_args(argv)
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        print("The chat needs a terminal.", file=sys.stderr)
        return 2
    lock = only_one()
    if lock is None:
        print("Flint is already loaded by another chat or by a benchmark. Only one fits into memory: leave the other one with /exit, or wait for it.", file=sys.stderr)
        return 1
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    for s in (signal.SIGTERM, signal.SIGHUP):           # closing the window has to free the memory like /exit does
        signal.signal(s, lambda n, _: sys.exit(128 + n))
    engine = None
    try:
        print("Loading Flint…", end=" ", flush=True)
        read = reader()
        from transformers import AutoTokenizer

        from chat.session import ChatSession
        from engine.runtime.profiles import FastEngine
        from engine.runtime.sampling import Sampling

        engine = FastEngine(memory=a.memory, drafting=not a.no_drafting, sampled=not a.greedy)
        path = Path(engine.eng.spec.path)
        g = json.loads((path / "generation_config.json").read_text())
        seed = int.from_bytes(os.urandom(4)) if a.seed is None else a.seed
        session = ChatSession(engine, AutoTokenizer.from_pretrained(str(path)), sampling=Sampling(0.0 if a.greedy else g["temperature"], g["top_p"], g["top_k"], (seed,)))
        colour = "NO_COLOR" not in os.environ and os.environ.get("TERM") != "dumb"
        screen = Screen(lambda s: (sys.stdout.write(s), sys.stdout.flush()), colour=colour, hide_thinking=a.hide_thinking)
        print(f"ready ({engine.describe()}). /help shows the commands.")
        for n in engine.notes:
            screen.line(n)
        print()
        talk(session, read, screen, max_new=a.max_new, status=lambda: f"engine: {engine.describe()}\nseed: {seed}")
        return 0
    except KeyboardInterrupt:
        print()
        return 130
    finally:
        if engine is not None:
            engine.close()
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
