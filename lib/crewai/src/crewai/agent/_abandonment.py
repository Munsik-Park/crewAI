"""Work whose caller stopped waiting for it.

A run with ``max_execution_time`` runs its work on a pool thread. When the caller
stops waiting before the work is done (the limit passed, or an exception such as
``KeyboardInterrupt`` was raised into the wait), the work goes on in the
background but is *abandoned*: nothing it does from then on may take over state
that a later run uses.

- A **region** marks the work. It is opened in the work's context and follows
  the work into every thread the work hands a step to. A run is abandoned when
  its region, or any region above it, is flagged.
- Every region of a tree shares one lock. A check of "abandoned?" that chooses a
  write to an agent's in-memory state is made together with that write under the
  lock, and the flag is set under it too. Nothing done under the lock calls out,
  waits for another thread or does I/O.
- The flag is set, and the executors the work holds are dropped from their
  agents, by the **sweep**. Sweeps run on one daemon thread the process keeps,
  so an exception raised into the caller cannot cut a sweep short.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
import contextvars
from dataclasses import dataclass, field
import os
import queue
import threading
from typing import Any


_SLICE = 0.1


class Region:
    """The work of one timed run, and the runs it made on agents."""

    __slots__ = ("_flagged", "lock", "members", "parent")

    def __init__(self, parent: Region | None) -> None:
        self.parent = parent
        self.lock: threading.Lock = (
            parent.lock if parent is not None else threading.Lock()
        )
        self._flagged = False
        self.members: list[tuple[Any, Any]] = []

    def abandoned(self) -> bool:
        region: Region | None = self
        while region is not None:
            if region._flagged:
                return True
            region = region.parent
        return False

    def register(self, agent: Any, executor: Any) -> None:
        """Record an executor installed on ``agent`` with this region and those above."""
        region: Region | None = self
        while region is not None:
            region.members.append((agent, executor))
            region = region.parent


_region: contextvars.ContextVar[Region | None] = contextvars.ContextVar(
    "crewai_abandonment_region", default=None
)


def current_region() -> Region | None:
    return _region.get()


def run_abandoned() -> bool:
    """Whether the work running in this context was abandoned."""
    region = _region.get()
    return region is not None and region.abandoned()


def section(region: Region | None) -> Any:
    """The tree lock of ``region``; no lock outside any region."""
    return region.lock if region is not None else nullcontext()


def run_in_region(region: Region, fn: Callable[..., Any], /, **kwargs: Any) -> Any:
    """Run ``fn`` with ``region`` current; called inside the work's copied context."""
    _region.set(region)
    return fn(**kwargs)


@dataclass(eq=False)
class Run:
    """One ``execute_task`` call on an agent, kept while it runs.

    ``executor`` is the executor the run installed or built for itself; the work
    invokes it and never reads the agent's executor again. ``record`` holds the
    tool results of the run and of its retries until the run ends.
    """

    agent: Any
    record: list[dict[str, Any]] = field(default_factory=list)
    executor: Any = None
    retry_pending: bool = False


_run: contextvars.ContextVar[Run | None] = contextvars.ContextVar(
    "crewai_abandonment_run", default=None
)


@contextmanager
def opened_run(agent: Any) -> Iterator[Run]:
    """Open a run of ``agent``; a retry of the current run shares its record."""
    current = _run.get()
    if current is not None and current.agent is agent and current.retry_pending:
        current.retry_pending = False
        run = Run(agent=agent, record=current.record)
    else:
        run = Run(agent=agent)
    token = _run.set(run)
    try:
        yield run
    finally:
        _run.reset(token)


def current_run(agent: Any) -> Run | None:
    """The run of ``agent`` in this context, if any."""
    run = _run.get()
    return run if run is not None and run.agent is agent else None


def record_tool_result(agent: Any, data: dict[str, Any]) -> None:
    """Keep a tool result with the current run of ``agent``, else on the agent."""
    run = current_run(agent)
    if run is not None:
        run.record.append(data)
    else:
        agent.tools_results.append(data)


def merge_record(agent: Any, run: Run | None) -> None:
    """Add a live run's tool results to the agent's list; an abandoned run's never join it."""
    if run is None or not run.record:
        return
    region = _region.get()
    with section(region):
        if region is None or not region.abandoned():
            agent.tools_results.extend(run.record)
            run.record.clear()


# --------------------------------------------------------------------------- the sweep


def _tools_handler_class() -> type:
    from crewai.agents.tools_handler import ToolsHandler

    return ToolsHandler


def _drop(agent: Any, handler_class: type) -> None:
    handler = agent.tools_handler
    agent.agent_executor = None
    agent.tools_handler = handler_class(
        cache=handler.cache if handler is not None else None
    )


def _sweep(region: Region, agent: Any, captured: Any, done: threading.Event) -> None:
    """Flag ``region`` and drop every executor it still holds on an agent."""
    try:
        handler_class = _tools_handler_class()
        with region.lock:
            region._flagged = True
            if captured is not None and agent.agent_executor is captured:
                _drop(agent, handler_class)
            for member, executor in region.members:
                if executor is not None and member.agent_executor is executor:
                    _drop(member, handler_class)
    finally:
        done.set()


_sweeps: queue.SimpleQueue[tuple[Region, Any, Any, threading.Event]] = (
    queue.SimpleQueue()
)
_sweeper: threading.Thread | None = None


def _serve(sweeps: queue.SimpleQueue[tuple[Region, Any, Any, threading.Event]]) -> None:
    """The sweeper: makes each sweep handed to the queue it was started with."""
    me = threading.current_thread()
    while True:
        item = sweeps.get()
        recorded = _sweeper
        if (
            recorded is not me
            and recorded is not None
            and recorded.is_alive()
            and sweeps is _sweeps
        ):
            # Another sweeper is the process's and serves this queue: leave it the sweep.
            sweeps.put(item)
            return
        try:
            _sweep(*item)
        except Exception:  # noqa: S112 - the sweep has set its done; the next one goes on
            continue


def _sweeper_running() -> bool:
    sweeper = _sweeper
    return sweeper is not None and sweeper.is_alive()


def _start_sweeper() -> None:
    global _sweeper
    sweeper = threading.Thread(
        target=_serve,
        args=(_sweeps,),
        name="crewai-abandonment-sweeper",
        daemon=True,
    )
    sweeper.start()
    _sweeper = sweeper


def _reset_after_fork() -> None:
    """In a child after ``fork``: a new, empty queue, and no sweeper yet.

    The sweeps queued in the parent belong to callers and to a sweeper the child
    does not have. An agent of the child whose sweep is dropped this way keeps its
    executor installed.
    """
    global _sweeps, _sweeper
    _sweeps = queue.SimpleQueue()
    _sweeper = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


def abandon_unless_done(
    future: Any, region: Region, agent: Any, captured: Any
) -> BaseException | None:
    """Abandon the work behind ``future`` unless it is already done.

    Called first thing in the handler of the caller's wait. Every exception raised
    into this call is held until the sweep is done, and the latest one is
    returned; the caller then raises it, or the exception it was handling.
    """
    later: BaseException | None = None
    done: threading.Event | None = None
    finished: bool | None = None
    handed = False
    inline = False
    while True:
        try:
            if done is None:
                # Made inside the holding: constructing it runs Python code, where
                # an interruption could otherwise escape before any sweep.
                done = threading.Event()
            if finished is None:
                finished = bool(future.done())
            if finished:
                break
            if not handed:
                if not _sweeper_running():
                    try:
                        _start_sweeper()
                    except Exception:
                        # No thread can be started: the caller sweeps itself, once.
                        inline = True
                        break
                _sweeps.put((region, agent, captured, done))
                handed = True
            if done.wait(_SLICE):
                break
        except BaseException as error:
            later = error
    if inline and done is not None:
        _sweep(region, agent, captured, done)
    return later
