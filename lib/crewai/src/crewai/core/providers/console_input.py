"""Console reads of crewAI's own prompts, for crewAI's packages only.

Every prompt crewAI shows on the console and reads there (the human-input
request, a hook's ``request_human_input``, a flow's question or review, a chat
loop, the trace question and the install question of a shipped tool) reads
through ``routed_input`` (or, for the install question, ``confirm``), so that
work abandoned at its call's ``max_execution_time`` cannot take a line meant
for another prompt:

- At most one routed read calls the physical read (``builtins.input``, looked
  up at call time) at a time; the others wait, in the order they came.
- A line read by a read whose work is abandoned goes to the first waiting read
  whose work is not, or is dropped when none waits; the abandoned read ends
  with ``ConsoleReadWithdrawnError``.
- When a call is flagged as timed out, every read of its work that is only
  waiting is ended at once, and each of its prompts still shown is marked
  withdrawn with one line on the console.

Reads made while no work has timed out are served as before: the first to
wait gets the first line. Nothing here reads stdin while no routed read
waits. Not part of the public API.
"""

from __future__ import annotations

import asyncio
import builtins
from collections.abc import Callable, Iterator
from contextlib import contextmanager
import sys
import threading
import time
from typing import Any

from crewai.core.abandoned_work import (
    ExecutionHolder,
    current_execution,
    flag_execution,
    is_abandoned,
    on_flag,
)


ABANDONED_REASON = "the agent call this work belongs to has timed out"


class ConsoleReadWithdrawnError(EOFError):
    """A console read of abandoned work ended without a line of its own."""


class _Read:
    __slots__ = ("cancelled", "done", "exc", "holder", "is_async", "line")

    def __init__(self, holder: ExecutionHolder | None, is_async: bool) -> None:
        self.holder = holder
        self.is_async = is_async
        self.done = False
        self.line: str | None = None
        self.exc: BaseException | None = None
        self.cancelled = False

    def gone(self) -> bool:
        return self.cancelled or (self.holder is not None and self.holder.abandoned())


class _Router:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._readers: list[_Read] = []
        self._waiters: list[_Read] = []
        # Set once a line that a sync read took from sys.stdin's text buffer
        # has been handed to an async request: from then on async requests
        # read through the router, so whatever that buffer still holds is
        # served instead of being invisible to the event loop's pipe reader.
        self.async_through_router = False

    def busy(self) -> bool:
        with self._cond:
            return bool(self._readers)

    def cancel(self, rec: _Read) -> None:
        with self._cond:
            rec.cancelled = True
            self._cond.notify_all()

    def end_abandoned_waiters(self) -> None:
        with self._cond:
            for rec in self._waiters:
                if rec not in self._readers and not rec.done and rec.gone():
                    rec.done = True
                    rec.exc = ConsoleReadWithdrawnError()
            self._cond.notify_all()

    def _may_read(self, rec: _Read) -> bool:
        # A read made outside any agent call can never be abandoned, and nor
        # can one beside it that is also outside: those read side by side, as
        # they would without the router. Any other read reads alone.
        if not self._readers:
            return True
        return rec.holder is None and all(r.holder is None for r in self._readers)

    def read(
        self, physical: Callable[..., Any], rec: _Read, prompt: str | None = None
    ) -> Any:
        """Read with ``physical`` once it is ``rec``'s turn.

        ``prompt`` is what ``physical`` shows before it reads; a read that has
        to wait for its turn shows it at once instead, so it can be answered.
        """
        with self._cond:
            if rec.gone():
                raise ConsoleReadWithdrawnError()
            self._waiters.append(rec)
            reading = False
            try:
                if prompt and not self._may_read(rec):
                    _show(prompt)
                    prompt = None
                while True:
                    if rec.done:
                        if rec.exc is not None:
                            raise rec.exc
                        return rec.line
                    if rec.gone():
                        raise ConsoleReadWithdrawnError()
                    if self._may_read(rec):
                        self._readers.append(rec)
                        reading = True
                        break
                    self._cond.wait()
            finally:
                if not reading:
                    self._waiters.remove(rec)

        line: Any = None
        exc: BaseException | None = None
        try:
            line = physical(prompt) if prompt else physical()
        except BaseException as e:
            exc = e

        with self._cond:
            self._readers.remove(rec)
            self._waiters.remove(rec)
            self._cond.notify_all()
            if exc is None and rec.gone():
                # Only a line can be passed on: a read that interprets what
                # it read (``click.confirm``) has consumed it.
                for other in self._waiters if isinstance(line, str) else ():
                    if not other.done and not other.gone():
                        other.done = True
                        other.line = line
                        if other.is_async and not rec.is_async:
                            self.async_through_router = True
                        break
                raise ConsoleReadWithdrawnError()
        if exc is not None:
            raise exc
        return line


def _show(prompt: str) -> None:
    try:
        sys.stdout.write(prompt)
        sys.stdout.flush()
    except Exception:  # noqa: S110
        pass


_ROUTER = _Router()


def _physical_input(*args: Any) -> str:
    return builtins.input(*args)


def routed_input(prompt: str = "") -> str:
    """Read one line from the console for a prompt of crewAI's.

    Raises:
        ConsoleReadWithdrawnError: The read belongs to abandoned work and ended
            without a line of its own.
        EOFError: End of input.
    """
    rec = _Read(current_execution(), is_async=False)
    return str(_ROUTER.read(_physical_input, rec, prompt))


async def routed_input_async() -> str:
    """Read one line for an async request, without blocking the event loop.

    The request reads stdin through the event loop as before, unless another
    routed read is in progress, the stream has no descriptor, or a line has
    already been handed from a sync read to an async one; then it waits its
    turn in the router from a worker thread.
    """
    if not (_ROUTER.busy() or _ROUTER.async_through_router):
        loop = asyncio.get_running_loop()
        try:
            reader = asyncio.StreamReader()
            protocol = asyncio.StreamReaderProtocol(reader)
            await loop.connect_read_pipe(lambda: protocol, sys.stdin)
        except (OSError, NotImplementedError, ValueError):
            pass
        else:
            raw = await reader.readline()
            return raw.decode().rstrip("\n")
    rec = _Read(current_execution(), is_async=True)
    try:
        line = await asyncio.to_thread(_ROUTER.read, _physical_input, rec)
    except asyncio.CancelledError:
        _ROUTER.cancel(rec)
        raise
    return str(line).rstrip("\n")


def flag_if_deadline_passed() -> None:
    """Called by an async request whose wait is being cancelled.

    When the cancellation comes from its call's ``max_execution_time`` (the
    deadline recorded on its holder, or on one above it, has passed), the
    holder is flagged here, before the request leaves, so that what it showed
    is marked withdrawn. A caller's own cancellation before the deadline
    flags nothing.
    """
    holder = current_execution()
    if holder is None or holder.abandoned():
        return
    try:
        now = asyncio.get_running_loop().time()
    except RuntimeError:
        return
    # asyncio runs a timer up to one clock resolution before its due time.
    tick = time.get_clock_info("monotonic").resolution
    reached = holder.deadline_passed(now + tick)
    if reached is not None:
        flag_execution(reached)


# ------------------------------------------------- prompts shown, withdrawn
class _Shown:
    __slots__ = ("announced", "holder")

    def __init__(self, holder: ExecutionHolder) -> None:
        self.holder = holder
        self.announced = False


_shown: list[_Shown] = []
_shown_lock = threading.Lock()


@contextmanager
def console_prompt() -> Iterator[None]:
    """Mark a prompt of crewAI's as shown and not answered while in the block."""
    holder = current_execution()
    if holder is None:
        yield
        return
    entry = _Shown(holder)
    with _shown_lock:
        _shown.append(entry)
    try:
        yield
    finally:
        with _shown_lock:
            _shown.remove(entry)


def _short(label: str) -> str:
    text = " ".join(label.split())
    return text if len(text) <= 80 else text[:77] + "..."


def _withdrawal_line(entry: _Shown) -> str:
    own = entry.holder
    outer = own.flagged_ancestor()
    if outer is None or outer is own:
        return (
            f"The request shown above for '{_short(own.label)}' has been withdrawn: "
            "its call has timed out."
        )
    return (
        f"The request shown above for '{_short(own.label)}', which runs inside "
        f"'{_short(outer.label)}', has been withdrawn: the call it runs inside "
        "has timed out."
    )


def _on_flag(_: ExecutionHolder) -> None:
    lines: list[str] = []
    with _shown_lock:
        for entry in _shown:
            if not entry.announced and entry.holder.abandoned():
                entry.announced = True
                lines.append(_withdrawal_line(entry))
    if lines:
        _show("".join(line + "\n" for line in lines))
    _ROUTER.end_abandoned_waiters()


on_flag(_on_flag)


# ------------------------------------------------------ the install question
def _answer(value: str, default: bool) -> bool | None:
    value = value.lower().strip()
    if value in ("y", "yes"):
        return True
    if value in ("n", "no"):
        return False
    if value == "":
        return default
    return None


def confirm(text: str, default: bool = False) -> bool:
    """Ask a yes/no question on the console, as ``click.confirm`` asks it.

    For crewAI's own packages (the install questions of the tools it ships).
    In work whose agent call has timed out nothing is shown and the answer is
    no. Asked outside any agent call while none of crewAI's console reads is
    in progress, it is ``click.confirm`` itself. Otherwise each answer is read
    as one routed line, so a line that comes after the call has timed out is
    passed on like any other line of that work, and the question is neither
    asked again nor answered by it.

    Raises:
        click.Abort: End of input or an interrupt, as with ``click.confirm``.
    """
    import click

    if is_abandoned():
        return False
    suffix = "[Y/n]" if default else "[y/N]"
    with console_prompt():
        while True:
            rec = _Read(current_execution(), is_async=False)
            try:
                if rec.holder is None and not _ROUTER.busy():
                    return bool(
                        _ROUTER.read(lambda: click.confirm(text, default=default), rec)
                    )
                value = _ROUTER.read(_physical_input, rec, f"{text} {suffix}: ")
            except ConsoleReadWithdrawnError:
                return False
            except (KeyboardInterrupt, EOFError):
                click.echo()
                raise click.Abort() from None
            answer = _answer(str(value), default)
            if answer is not None:
                return answer
            click.echo("Error: invalid input", err=True)
