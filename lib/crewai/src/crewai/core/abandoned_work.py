"""Tracking of agent work whose call has stopped waiting for it.

Every ``Agent.execute_task`` / ``Agent.aexecute_task`` call opens an
``ExecutionHolder`` in a ContextVar. The holder reaches the call's work by
reference through the contexts crewAI copies into the threads and tasks it
starts, so code running in that work can ask whether the call it belongs to
has timed out. When ``max_execution_time`` is reached the holder is flagged;
work is *abandoned* when its own holder or any holder above it is flagged
(a call that a tool of the work makes on another agent is part of it).

The holder is private to crewAI: nothing here is serialized, and code that
runs with no holder (``LiteAgent``, or ``Agent.kickoff`` outside any
execution) is never abandoned. A kickoff inside an execution runs under the
enclosing holder.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar, Token
import threading
from typing import Any


class AbandonedWorkError(RuntimeError):
    """Raised where work whose agent call has timed out would ask the console
    for an answer that approves or routes something (a flow's review)."""


class ExecutionHolder:
    """One agent call's marker, shared by reference with the call's work."""

    __slots__ = (
        "_flagged",
        "_tool_uses",
        "deadline",
        "executor",
        "label",
        "limited",
        "parent",
    )

    def __init__(
        self, label: str, parent: ExecutionHolder | None, limited: bool = False
    ) -> None:
        self.label = label
        self.parent = parent
        # Whether this call runs under a time limit.
        self.limited = limited
        self.deadline: float | None = None
        self._flagged = False
        # Uses of each tool object made by this call, keyed by id().
        self._tool_uses: dict[int, int] = {}
        # The executor this call runs on, set when the call builds it.
        self.executor: Any = None

    @property
    def flagged(self) -> bool:
        return self._flagged

    def abandoned(self) -> bool:
        holder: ExecutionHolder | None = self
        while holder is not None:
            if holder._flagged:
                return True
            holder = holder.parent
        return False

    def may_time_out(self) -> bool:
        """Whether this work has timed out or still can: a holder at or above
        this one is flagged or runs under a time limit."""
        holder: ExecutionHolder | None = self
        while holder is not None:
            if holder._flagged or holder.limited:
                return True
            holder = holder.parent
        return False

    def flagged_ancestor(self) -> ExecutionHolder | None:
        """The nearest holder at or above this one that is flagged."""
        holder: ExecutionHolder | None = self
        while holder is not None:
            if holder._flagged:
                return holder
            holder = holder.parent
        return None

    def deadline_passed(self, now: float) -> ExecutionHolder | None:
        """The nearest holder at or above this one whose recorded deadline
        (a loop time) is at or before ``now``."""
        holder: ExecutionHolder | None = self
        while holder is not None:
            if holder.deadline is not None and now >= holder.deadline:
                return holder
            holder = holder.parent
        return None


_current: ContextVar[ExecutionHolder | None] = ContextVar(
    "crewai_execution_holder", default=None
)
_listeners: list[Callable[[ExecutionHolder], None]] = []
_flag_lock = threading.Lock()


def open_execution(
    label: str, limited: bool = False
) -> tuple[ExecutionHolder, Token[ExecutionHolder | None]]:
    """Open a fresh holder below the current one and make it current.

    ``limited`` marks a call that runs under a time limit.
    """
    holder = ExecutionHolder(label, _current.get(), limited)
    return holder, _current.set(holder)


def close_execution(token: Token[ExecutionHolder | None]) -> None:
    _current.reset(token)


def current_execution() -> ExecutionHolder | None:
    return _current.get()


def is_abandoned(holder: ExecutionHolder | None = None) -> bool:
    """Whether the given holder (the current one by default) is abandoned."""
    holder = _current.get() if holder is None else holder
    return holder is not None and holder.abandoned()


def record_tool_use(tool: object) -> None:
    """Count one use of ``tool`` for the current call."""
    holder = _current.get()
    if holder is not None:
        with _flag_lock:
            key = id(tool)
            holder._tool_uses[key] = holder._tool_uses.get(key, 0) + 1


def own_tool_uses(tool: object) -> int | None:
    """The current call's own uses of ``tool`` when its work is abandoned.

    Abandoned work does not count its uses on the tool object later calls
    share; its uses stay limited by this count instead. ``None`` when the
    work is not abandoned, and the shared count applies.
    """
    holder = _current.get()
    if holder is None or not holder.abandoned():
        return None
    with _flag_lock:
        return holder._tool_uses.get(id(tool), 0)


def flag_execution(holder: ExecutionHolder | None) -> None:
    """Mark the holder's call as timed out and tell the listeners, once."""
    if holder is None:
        return
    with _flag_lock:
        if holder._flagged:
            return
        holder._flagged = True
    for listener in _listeners:
        listener(holder)


def on_flag(listener: Callable[[ExecutionHolder], None]) -> None:
    """Register a function called whenever a holder is flagged."""
    if listener not in _listeners:
        _listeners.append(listener)
