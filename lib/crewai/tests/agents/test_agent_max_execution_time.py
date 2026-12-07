"""Regression tests for ``Agent.max_execution_time`` (Munsik-Park/crewAI#6).

A synchronous run on an agent with ``max_execution_time`` raises ``TimeoutError``
to whoever waits on it once the limit has passed, while the timed-out work goes on
in the background. Nothing that work does afterwards may reach a later run, and
runs that end inside the limit keep their outcomes.

How the tests are built:

- No network and no cassette. The LLM is a scripted stub that records every call,
  and memory, where a test needs it, is a stub that records every save.
- The timed-out work is held at ``threading.Event`` points, never by long sleeps.
  Every oracle is an ordering against those points, with no margin.
- A watchdog releases every held point well before ``--timeout``. At the end each
  test releases everything and waits, with a bound, for every run to end.
"""

from __future__ import annotations

import asyncio
import builtins
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
import importlib
import itertools
import json
import os
import signal
import threading
import time
from types import ModuleType
from typing import Any

from crewai import Agent, Crew, Task
from crewai.core.providers.human_input import (
    SyncHumanInputProvider,
    _provider,
    set_provider,
)
from crewai.events.event_listener import event_listener
from crewai.hooks.dispatch import HookAborted
from crewai.hooks.tool_hooks import (
    ToolCallHookContext,
    register_before_tool_call_hook,
    unregister_before_tool_call_hook,
)
from crewai.llms.base_llm import BaseLLM
from crewai.tools import BaseTool
from crewai.tools.agent_tools.agent_tools import AgentTools
from crewai.utilities.constants import TRAINING_DATA_FILE
from crewai.utilities.training_handler import CrewTrainingHandler
from crewai_core.lock_store import set_lock_backend
from crewai_core.printer import PRINTER
from pydantic import BaseModel, Field
import pytest


LIMIT = 1  # seconds: the smallest max_execution_time there is
WATCHDOG_S = 8.0  # every held point is released by then, well before --timeout=60
BOUND_S = 10.0  # bound on every wait for an event or a thread
HOLD_S = 30.0  # the longest a held point waits by itself; the watchdog ends it first
WORK_END_S = 5.0  # bound on a timed-out work ending by itself, before the watchdog would end it
CONFIRM_S = 2.0  # the time a message printed at once is given to appear

# The private module-level values that keep the process's abandonment sweeper. The
# tests that stand in for a fork, or refuse the sweeper's start, set or read them;
# they are named here and nowhere else.
ABANDONMENT_MODULE = "crewai.agent._abandonment"
SWEEPER = "_sweeper"  # the record: the sweeper's threading.Thread, or None
SWEEP_QUEUE = "_sweeps"  # the queue.SimpleQueue the current sweeper serves
SWEEP = "_sweep"  # the sweep the sweeper makes for each hand-off, looked up per call
AFTER_FORK = "_reset_after_fork"  # registered with os.register_at_fork

_order = itertools.count()


def tick() -> int:
    """The position of an observation in the order the tests see things happen."""
    return next(_order)


# --------------------------------------------------------------------------- held points


class Gate:
    """A point at which a run is held until the test releases it."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.reached = threading.Event()
        self.release = threading.Event()

    def hold(self) -> None:
        self.reached.set()
        self.release.wait(HOLD_S)

    @property
    def holding(self) -> bool:
        """The run has reached this point and is still held there."""
        return self.reached.is_set() and not self.release.is_set()


class Feeder:
    """Stands in for ``builtins.input``.

    Each call blocks until the test gives it a line, or an exception to raise. It
    records the calling thread and the largest number of calls pending at once.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._lines: list[Any] = []
        self._closed = False
        self.calls: list[tuple[int, str]] = []
        self.answered: list[tuple[int, Any]] = []
        self.given: list[tuple[int, Any]] = []
        self.pending = 0
        self.max_pending = 0

    def __call__(self, *_: Any) -> str:
        with self._cond:
            self.calls.append((tick(), threading.current_thread().name))
            self.pending += 1
            self.max_pending = max(self.max_pending, self.pending)
            self._cond.notify_all()
            try:
                self._cond.wait_for(lambda: bool(self._lines) or self._closed, HOLD_S)
                line = self._lines.pop(0) if self._lines else ""
                self.answered.append((tick(), line))
            finally:
                self.pending -= 1
                self._cond.notify_all()
        if isinstance(line, BaseException):
            raise line
        return line

    def give(self, line: Any) -> None:
        with self._cond:
            self.given.append((tick(), line))
            self._lines.append(line)
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def wait_calls(self, count: int, timeout: float = BOUND_S) -> bool:
        with self._cond:
            return self._cond.wait_for(lambda: len(self.calls) >= count, timeout)

    def wait_answered(self, count: int, timeout: float = BOUND_S) -> bool:
        with self._cond:
            return self._cond.wait_for(lambda: len(self.answered) >= count, timeout)


class PanelLog:
    """The feedback panels crewAI's console prompt printed, in order."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self.printed: list[tuple[int, str, str]] = []

    def add(self, title: str) -> None:
        with self._cond:
            self.printed.append((tick(), threading.current_thread().name, title))
            self._cond.notify_all()

    def feedback(self) -> list[tuple[int, str, str]]:
        return [p for p in self.printed if "Feedback" in p[2]]

    def wait_feedback(self, count: int, timeout: float = BOUND_S) -> bool:
        with self._cond:
            return self._cond.wait_for(lambda: len(self.feedback()) >= count, timeout)


def record_panels(monkeypatch: pytest.MonkeyPatch) -> PanelLog:
    from rich.panel import Panel

    log = PanelLog()
    console = event_listener.formatter.console
    real_print = console.print

    def recording_print(*objects: Any, **kwargs: Any) -> Any:
        for obj in objects:
            if isinstance(obj, Panel):
                log.add(str(obj.title))
        return real_print(*objects, **kwargs)

    monkeypatch.setattr(console, "print", recording_print)
    return log


def _plain(value: Any) -> str:
    """The text a printed object shows, without markup, on one line."""
    from rich.text import Text

    if isinstance(value, Text):
        text = value.plain
    elif isinstance(value, str):
        try:
            text = Text.from_markup(value).plain
        except Exception:  # noqa: BLE001 - not markup: the string as it is
            text = value
    elif isinstance(value, (list, tuple)):
        text = " ".join(_plain(getattr(item, "text", item)) for item in value)
    else:
        text = str(value)
    return " ".join(text.split())


class Screen:
    """What crewAI printed, in order: its feedback panels ("panel"), and every other
    thing it printed to the formatter's console or through ``PRINTER`` ("text")."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from rich.panel import Panel

        self._cond = threading.Condition()
        self.items: list[tuple[int, str, str]] = []
        console = event_listener.formatter.console
        real_console_print = console.print
        real_printer_print = PRINTER.print

        def console_print(*objects: Any, **kwargs: Any) -> Any:
            for obj in objects:
                if isinstance(obj, Panel) and "Feedback" in str(obj.title):
                    self._add("panel", _plain(obj.title))
                elif isinstance(obj, Panel):
                    self._add("text", f"{_plain(obj.title or '')} {_plain(obj.renderable)}")
                else:
                    self._add("text", _plain(obj))
            return real_console_print(*objects, **kwargs)

        def printer_print(*args: Any, **kwargs: Any) -> Any:
            self._add("text", _plain(kwargs.get("content", args[0] if args else "")))
            return real_printer_print(*args, **kwargs)

        monkeypatch.setattr(console, "print", console_print)
        monkeypatch.setattr(PRINTER, "print", printer_print)

    def _add(self, kind: str, text: str) -> None:
        with self._cond:
            self.items.append((tick(), kind, text))
            self._cond.notify_all()

    def panels(self) -> list[int]:
        return [t for t, k, _ in self.items if k == "panel"]

    def texts(self, words: str, after: int = -1) -> list[tuple[int, str]]:
        """The texts printed after ``after`` that hold ``words``, in any case."""
        return [(t, x) for t, k, x in self.items if k == "text" and words in x.lower() and t > after]

    def wait_panels(self, count: int, timeout: float) -> bool:
        with self._cond:
            return self._cond.wait_for(lambda: len(self.panels()) >= count, timeout)

    def wait_text(self, words: str, after: int, timeout: float) -> bool:
        with self._cond:
            return self._cond.wait_for(lambda: bool(self.texts(words, after)), timeout)


class Runner:
    """Makes a call on a daemon thread of its own and keeps its outcome."""

    def __init__(self, fn: Callable[[], Any], name: str) -> None:
        self.result: Any = None
        self.error: BaseException | None = None
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(fn,), name=name, daemon=True)

    def _run(self, fn: Callable[[], Any]) -> None:
        try:
            self.result = fn()
        except BaseException as error:  # noqa: BLE001 - kept for the test to read
            self.error = error
        finally:
            self.done.set()

    def wait(self, timeout: float = BOUND_S) -> bool:
        return self.done.wait(timeout)


class Harness:
    """What a test holds, and what its end releases and waits for."""

    def __init__(self) -> None:
        self.gates: list[Gate] = []
        self.events: list[threading.Event] = []
        self.feeders: list[Feeder] = []
        self.threads: list[threading.Thread] = []
        self.cleanups: list[Callable[[], None]] = []
        self._cond = threading.Condition()
        self.active = 0

    def gate(self, name: str) -> Gate:
        gate = Gate(name)
        self.gates.append(gate)
        return gate

    def event(self) -> threading.Event:
        event = threading.Event()
        self.events.append(event)
        return event

    def feeder(self, monkeypatch: pytest.MonkeyPatch) -> Feeder:
        feeder = Feeder()
        self.feeders.append(feeder)
        monkeypatch.setattr(builtins, "input", feeder)
        return feeder

    def start(self, fn: Callable[[], Any], name: str) -> Runner:
        runner = Runner(fn, name)
        self.threads.append(runner.thread)
        runner.thread.start()
        return runner

    def release_all(self) -> None:
        for gate in self.gates:
            gate.release.set()
        for event in self.events:
            event.set()
        for feeder in self.feeders:
            feeder.close()

    def run_started(self) -> None:
        with self._cond:
            self.active += 1

    def run_ended(self) -> None:
        with self._cond:
            self.active -= 1
            self._cond.notify_all()

    def wait_idle(self, timeout: float = BOUND_S) -> bool:
        """Waits until no agent's executor is running, in any thread."""
        with self._cond:
            return self._cond.wait_for(lambda: self.active == 0, timeout)


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> Iterator[Harness]:
    h = Harness()
    real = Agent._execute_without_timeout

    def tracked(self: Agent, task_prompt: str, task: Task) -> Any:
        h.run_started()
        try:
            return real(self, task_prompt, task)
        finally:
            h.run_ended()

    monkeypatch.setattr(Agent, "_execute_without_timeout", tracked)
    watchdog = threading.Timer(WATCHDOG_S, h.release_all)
    watchdog.daemon = True
    watchdog.start()
    try:
        yield h
    finally:
        watchdog.cancel()
        h.release_all()
        idle = h.wait_idle(2 * BOUND_S)
        for thread in h.threads:
            thread.join(BOUND_S)
        for cleanup in reversed(h.cleanups):
            cleanup()
        assert idle, "a run the test started was still running when the test ended"


# --------------------------------------------------------------------------- stubs


@dataclass
class LLMCall:
    task: str  # first word of the task the conversation is about
    from_task: str | None  # first word of the task the executor named in the call
    text: str
    index: int  # earlier calls of the same LLM about the same task
    order: int


def _conversation(messages: Any) -> str:
    if isinstance(messages, str):
        return messages
    parts = []
    for message in messages or []:
        content = message.get("content") if isinstance(message, dict) else message
        parts.append(content if isinstance(content, str) else str(content))
    return "\n".join(parts)


def _first_word(text: str | None) -> str | None:
    words = (text or "").split()
    return words[0] if words else None


def _task_of(text: str) -> str:
    marker = "Current Task: "
    at = text.find(marker)
    return (_first_word(text[at + len(marker) :]) or "?") if at >= 0 else "?"


class StubLLM(BaseLLM):
    """An LLM that answers from the test's script and records every call."""

    who: str = "stub"
    script: Any = Field(default=None, exclude=True)
    calls: list[Any] = Field(default_factory=list, exclude=True)
    guard: Any = Field(default_factory=threading.Lock, exclude=True)

    def call(  # type: ignore[override]
        self,
        messages: Any,
        tools: Any = None,
        callbacks: Any = None,
        available_functions: Any = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
        **kwargs: Any,
    ) -> Any:
        text = _conversation(messages)
        task = _task_of(text)
        with self.guard:
            record = LLMCall(
                task=task,
                from_task=_first_word(getattr(from_task, "description", None)),
                text=text,
                index=sum(1 for c in self.calls if c.task == task),
                order=tick(),
            )
            self.calls.append(record)
        return self.script(record)

    def calls_for(self, task: str) -> list[LLMCall]:
        return [c for c in self.calls if c.task == task]

    def supports_function_calling(self) -> bool:
        return False

    def supports_stop_words(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 100_000


def final(answer: str) -> str:
    return f"Thought: I know the answer\nFinal Answer: {answer}"


def act(tool: str, **arguments: Any) -> str:
    return f"Thought: I use a tool\nAction: {tool}\nAction Input: {json.dumps(arguments)}"


class _Args(BaseModel):
    n: int = 0


def _never_cache(_args: Any = None, _result: Any = None) -> bool:
    return False


class FnTool(BaseTool):
    """A tool whose body is a function of the test. Its output is never cached."""

    name: str = "probe_tool"
    description: str = "Runs the test's function with n."
    args_schema: type[BaseModel] = _Args
    fn: Any = Field(default=None, exclude=True)

    def _run(self, n: int = 0, **_: Any) -> Any:
        return self.fn(n)


def fn_tool(name: str, fn: Callable[[int], Any], *, result_as_answer: bool = False) -> FnTool:
    return FnTool(
        name=name,
        description=f"{name}: runs with the number n.",
        fn=fn,
        cache_function=_never_cache,
        result_as_answer=result_as_answer,
    )


def hold_tool(gate: Gate, name: str = "hold_tool") -> FnTool:
    def body(n: int) -> str:
        gate.hold()
        return f"hold-out-{n}"

    return fn_tool(name, body)


def plain_tool() -> FnTool:
    return fn_tool("plain_tool", lambda n: f"plain-out-{n}")


def answer_tool() -> FnTool:
    return fn_tool("answer_tool", lambda n: f"ANSWER-TOOL-OUTPUT-{n}", result_as_answer=True)


class MemoryStub:
    """Agent memory that recalls nothing and records the first line of each save."""

    read_only = False
    root_scope = None

    def __init__(
        self,
        on_recall: Callable[[str], None] | None = None,
        on_save: Callable[[str], None] | None = None,
    ) -> None:
        self.saves: list[str] = []
        self._on_recall = on_recall
        self._on_save = on_save

    def recall(self, query: str, limit: int = 5) -> list[Any]:
        if self._on_recall is not None:
            self._on_recall(query)
        return []

    def extract_memories(self, raw: str) -> list[str]:
        return [raw]

    def remember_many(self, items: list[str], **_: Any) -> None:
        for item in items:
            line = str(item).split("\n")[0]
            self.saves.append(line)
            if self._on_save is not None:
                self._on_save(line)


class RecordingProvider:
    """A custom human-input provider that records each time it is asked."""

    def __init__(self, answer: Callable[[Any, Any], Any] | None = None) -> None:
        self.asked: list[str | None] = []
        self._answer = answer

    def setup_messages(self, context: Any) -> bool:
        return False

    def post_setup_messages(self, context: Any) -> None:
        return None

    def handle_feedback(self, formatted_answer: Any, context: Any) -> Any:
        self.asked.append(getattr(context.task, "description", None))
        if self._answer is not None:
            return self._answer(formatted_answer, context)
        return formatted_answer

    async def handle_feedback_async(self, formatted_answer: Any, context: Any) -> Any:
        return self.handle_feedback(formatted_answer, context)


class HoldingLockBackend:
    """A store-lock backend with one real in-process lock per name.

    An acquisition of ``held_name`` made on any thread other than the test's waits
    for ``release`` before it acquires; the first one sets ``reached``.
    """

    def __init__(self, held_name: str, test_thread: threading.Thread) -> None:
        self.held_name = held_name
        self.test_thread = test_thread
        self.reached = threading.Event()
        self.release = threading.Event()
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    @property
    def holding(self) -> bool:
        return self.reached.is_set() and not self.release.is_set()

    @contextmanager
    def __call__(self, name: str, timeout: float = 120.0) -> Iterator[None]:
        if name == self.held_name and threading.current_thread() is not self.test_thread:
            self.reached.set()
            self.release.wait(HOLD_S)
        with self._guard:
            lock = self._locks.setdefault(name, threading.Lock())
        if not lock.acquire(timeout=timeout):
            raise RuntimeError(f"store lock {name!r} not acquired")
        try:
            yield
        finally:
            lock.release()


def hold_training_writes(harness: Harness, directory: Any) -> HoldingLockBackend:
    """Holds every training-file store-lock acquisition made off the test's thread."""
    name = f"file:{os.path.realpath(os.path.join(directory, TRAINING_DATA_FILE))}"
    backend = HoldingLockBackend(name, threading.current_thread())
    set_lock_backend(backend)
    harness.events.append(backend.release)
    harness.cleanups.append(lambda: set_lock_backend(None))
    return backend


# --------------------------------------------------------------------------- builders


def make_agent(
    role: str,
    script: Callable[[LLMCall], str],
    limit: int | None,
    *,
    tools: list[BaseTool] | None = None,
    memory: MemoryStub | None = None,
) -> Agent:
    agent = Agent(
        role=role,
        goal=f"Do the {role}'s work.",
        backstory="A test agent.",
        llm=StubLLM(model="stub-model", who=role, script=script),
        max_execution_time=limit,
        max_retry_limit=2,
        allow_delegation=False,
        tools=list(tools or []),
    )
    if memory is not None:
        object.__setattr__(agent, "memory", memory)
    return agent


def make_task(description: str, agent: Agent, **kwargs: Any) -> Task:
    return Task(description=description, expected_output="An answer.", agent=agent, **kwargs)


def delegation_tool(*coworkers: Agent) -> BaseTool:
    return next(t for t in AgentTools(agents=list(coworkers)).tools() if "elegate" in t.name)


def delegate(tool: BaseTool, task_text: str, coworker: str = "worker") -> str:
    return act(tool.name, task=task_text, context="Context from the delegating run.", coworker=coworker)


def llm_of(agent: Agent) -> StubLLM:
    assert isinstance(agent.llm, StubLLM)
    return agent.llm


def expect_timeout(call: Callable[[], Any], still_held: Callable[[], bool]) -> tuple[Exception | None, bool]:
    """Makes the call, which must raise, and says whether ``still_held`` held when it did."""
    try:
        call()
    except Exception as error:  # noqa: BLE001 - the caller asserts on it
        return error, still_held()
    return None, still_held()


def assert_timed_out_while_held(error: Exception | None, held: bool, what: str) -> None:
    assert isinstance(error, TimeoutError), f"expected TimeoutError, got {error!r}"
    assert held, f"TimeoutError reached the caller only after {what} was released"


def assert_attributed(llm: StubLLM, task: str) -> None:
    """Every call about ``task`` named ``task`` as its own."""
    calls = llm.calls_for(task)
    assert calls, f"no LLM call about {task}"
    assert all(c.from_task == task for c in calls), [(c.index, c.from_task) for c in calls]


def finished_thread() -> threading.Thread:
    thread = threading.Thread(target=lambda: None, name="finished-sweeper", daemon=True)
    thread.start()
    thread.join()
    return thread


def abandonment_module() -> ModuleType | None:
    try:
        return importlib.import_module(ABANDONMENT_MODULE)
    except ModuleNotFoundError:
        return None


def agent_roles_in(*values: Any) -> set[str]:
    """Roles of the agents reachable from ``values``, three levels deep."""
    roles: set[str] = set()
    seen: set[int] = set()

    def visit(value: Any, depth: int) -> None:
        if depth > 3 or id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, Agent):
            roles.add(value.role)
            return
        if isinstance(value, (str, bytes, int, float, bool)) or value is None:
            return
        if isinstance(value, dict):
            items = list(value.values())
        elif isinstance(value, (list, tuple, set, frozenset)):
            items = list(value)
        elif hasattr(value, "__dict__"):
            items = list(vars(value).values())
        else:
            return
        for item in items:
            visit(item, depth + 1)

    for value in values:
        visit(value, 0)
    return roles


# =========================================================================== criterion 1


ROUTES = ["execute_task", "task_execute_async", "crew_kickoff", "crew_kickoff_async"]


@pytest.mark.parametrize("route", ROUTES)
def test_timeout_reaches_caller_while_work_is_still_blocked(harness: Harness, route: str) -> None:
    """V1.1: the waiter on each synchronous route gets TimeoutError at the limit."""
    blocked = harness.gate("the first LLM call")

    def script(call: LLMCall) -> str:
        if call.index == 0:
            blocked.hold()
        return final("done")

    agent = make_agent("solo", script, LIMIT)
    task = make_task("FIRST-TASK", agent)

    def run() -> Any:
        if route == "execute_task":
            return agent.execute_task(task)
        if route == "task_execute_async":
            return task.execute_async(agent=agent).result()
        crew = Crew(agents=[agent], tasks=[task])
        if route == "crew_kickoff":
            return crew.kickoff()
        return asyncio.run(crew.kickoff_async())

    error, held = expect_timeout(run, lambda: blocked.holding)
    assert_timed_out_while_held(error, held, "the running work")


def test_delegation_timeout_reaches_delegating_run_while_coworker_work_is_blocked(
    harness: Harness,
) -> None:
    """V1.2: the delegation tool's error result arrives at the coworker's limit."""
    blocked = harness.gate("the coworker's first LLM call")
    seen: dict[str, Any] = {}

    def worker_script(call: LLMCall) -> str:
        if call.index == 0:
            blocked.hold()
        return final(f"result-of-{call.task}")

    worker = make_agent("worker", worker_script, LIMIT)
    tool = delegation_tool(worker)

    def manager_script(call: LLMCall) -> str:
        if call.index == 0:
            return delegate(tool, "SUB-TASK delegated")
        seen.setdefault("text", call.text)
        seen.setdefault("held", blocked.holding)
        return final("answer-of-MANAGER-TASK")

    manager = make_agent("manager", manager_script, None)
    assert manager.execute_task(make_task("MANAGER-TASK", manager), tools=[tool]) == (
        "answer-of-MANAGER-TASK"
    )
    assert "Error executing task with agent 'worker'" in seen["text"]
    assert "timed out" in seen["text"]
    assert seen["held"], "the error result reached the delegating run only after the coworker's work was released"


def test_timeout_not_held_by_training_store_lock(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """V1.3: the caller's timeout does not wait on the training file's store lock."""
    monkeypatch.chdir(tmp_path)
    backend = hold_training_writes(harness, tmp_path)
    feeder = harness.feeder(monkeypatch)
    feeder.give("train-feedback")  # the training prompt is answered at once
    agent = make_agent("trainee", lambda call: final(f"answer-{call.index}"), LIMIT)
    crew = Crew(agents=[agent], tasks=[make_task("TRAIN-TASK", agent)])

    error, held = expect_timeout(lambda: crew.train(1, "trained.pkl"), lambda: backend.holding)
    assert_timed_out_while_held(error, held, "the training write's store lock")


# =========================================================================== criterion 4


def test_later_run_on_same_agent_runs_while_timed_out_work_continues(harness: Harness) -> None:
    """V4.1: a later run on the same agent runs, uncharged, with its own messages."""
    blocked = harness.gate("the timed-out work's tool")

    def script(call: LLMCall) -> str:
        if call.task == "FIRST-TASK":
            return act("hold_tool", n=1) if call.index == 0 else final("first-done")
        return final(f"result-of-{call.task}")

    agent = make_agent("solo", script, LIMIT, tools=[hold_tool(blocked)])
    error, held = expect_timeout(
        lambda: agent.execute_task(make_task("FIRST-TASK", agent)), lambda: blocked.holding
    )
    assert_timed_out_while_held(error, held, "the work's tool")

    output = make_task("LATER-TASK", agent).execute_sync(agent=agent)
    assert blocked.holding, "the timed-out work ended before the later run returned"
    assert output.raw == "result-of-LATER-TASK"
    assert agent._times_executed == 0
    contents = [str(m.get("content")) for m in output.messages]
    assert contents, "the later run's TaskOutput.messages are empty"
    assert any("LATER-TASK" in c for c in contents)
    assert not any("FIRST-TASK" in c for c in contents)


def test_later_identical_tool_call_is_not_a_repeat_of_timed_out_work(harness: Harness) -> None:
    """V4.2: the work's tool call does not make the later run's same call a repeat."""
    first_call = harness.gate("the timed-out work's first LLM call")
    after_tool = harness.gate("the timed-out work's LLM call after its tool")
    work_used_tool = threading.Event()
    bodies: list[int] = []

    def body(n: int) -> str:
        bodies.append(n)
        return f"probe-out-{n}"

    def script(call: LLMCall) -> str:
        if call.task == "FIRST-TASK":
            if call.index == 0:
                first_call.hold()
                return act("probe_tool", n=7)
            work_used_tool.set()  # its probe_tool(7) ran and was recorded as used
            after_tool.hold()
            return final("first-done")
        if call.index == 0:
            first_call.release.set()  # the work goes on and calls probe_tool(7)
            work_used_tool.wait(BOUND_S)
            return act("probe_tool", n=7)
        flagged = "reusing the same input" in call.text
        return final("REPEAT-FLAGGED" if flagged else "later-done")

    agent = make_agent("solo", script, LIMIT, tools=[fn_tool("probe_tool", body)])
    error, held = expect_timeout(
        lambda: agent.execute_task(make_task("FIRST-TASK", agent)), lambda: first_call.holding
    )
    assert_timed_out_while_held(error, held, "the work's first LLM call")

    agent.max_execution_time = 30
    result = agent.execute_task(make_task("LATER-TASK", agent))
    assert after_tool.holding, "the timed-out work ended before the later run returned"
    assert work_used_tool.is_set()
    assert result == "later-done"
    assert bodies == [7, 7], "the later run's probe_tool(7) did not run"


def test_timed_out_work_result_as_answer_does_not_become_later_result(harness: Harness) -> None:
    """V4.3: the work's result_as_answer output does not become the later run's result."""
    first_call = harness.gate("the timed-out work's first LLM call")
    saving = harness.gate("the timed-out work's memory save")

    def on_save(line: str) -> None:
        if line.startswith("Task: FIRST-TASK"):
            saving.hold()

    def script(call: LLMCall) -> str:
        if call.task == "FIRST-TASK":
            first_call.hold()
            return act("answer_tool", n=1)
        first_call.release.set()  # the work goes on: its answer_tool ends it
        saving.reached.wait(BOUND_S)
        return final("own-answer-of-LATER")

    agent = make_agent("solo", script, LIMIT, tools=[answer_tool()], memory=MemoryStub(on_save=on_save))
    error, held = expect_timeout(
        lambda: agent.execute_task(make_task("FIRST-TASK", agent)), lambda: first_call.holding
    )
    assert_timed_out_while_held(error, held, "the work's first LLM call")

    agent.max_execution_time = 30
    result = agent.execute_task(make_task("LATER-TASK", agent), tools=[plain_tool()])
    assert saving.holding, "the timed-out work had not used answer_tool, or had ended"
    assert result == "own-answer-of-LATER"


WITHDRAWN_LINE = "LINE-FOR-WITHDRAWN-PANEL"


def test_line_typed_for_withdrawn_prompt_does_not_answer_later_feedback_prompt(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """V4.4: the line typed for a withdrawn prompt is discarded, not given to the later run."""
    feeder = harness.feeder(monkeypatch)
    screen = Screen(monkeypatch)
    later_answered = threading.Event()

    def script(call: LLMCall) -> str:
        if call.task == "LATER-TASK" and call.index == 0:
            later_answered.set()
        return final(f"{call.task}-answer-{call.index}")

    agent = make_agent("solo", script, LIMIT)
    error, held = expect_timeout(
        lambda: agent.execute_task(make_task("FIRST-TASK", agent, human_input=True)),
        lambda: feeder.pending == 1,
    )
    assert_timed_out_while_held(error, held, "the work's console prompt")
    # The withdrawn prompt does not wait for its line: the timed-out work ends while
    # the read it left is still pending, before any line is given.
    ended = harness.wait_idle(WORK_END_S)
    assert ended and feeder.pending == 1 and not feeder.answered, (
        "the timed-out work had not ended while the withdrawn read was pending "
        f"(ended={ended}, pending={feeder.pending}, answered={len(feeder.answered)})"
    )

    agent.max_execution_time = 30
    later = harness.start(
        lambda: agent.execute_task(make_task("LATER-TASK", agent, human_input=True)), "later-run"
    )
    assert later_answered.wait(BOUND_S), "the later run never reached its feedback step"
    # Not an oracle: the time a prompt that shows at once is given to show it.
    screen.wait_panels(2, timeout=1.0)
    feeder.give(WITHDRAWN_LINE)
    assert feeder.wait_calls(2), "the later run never read the console"
    feeder.give("FEEDBACK-1")
    assert feeder.wait_calls(3), "the later run did not prompt again after its feedback round"
    feeder.give("")
    assert later.wait()
    assert later.error is None, later.error

    later_calls = llm_of(agent).calls_for("LATER-TASK")
    assert all(WITHDRAWN_LINE not in c.text for c in later_calls), "the withdrawn prompt's line reached the later run"
    assert len(later_calls) == 2 and "FEEDBACK-1" in later_calls[1].text
    assert len(llm_of(agent).calls_for("FIRST-TASK")) == 1, "the timed-out work called the LLM again"
    panels = screen.panels()
    withdrawn_given = feeder.given[0][0]
    notices = [(t, x) for t, x in screen.texts("withdrawn") if t < withdrawn_given]
    assert len(panels) >= 2 and panels[1] > withdrawn_given, "the later panel was shown while the withdrawn read was pending"
    assert notices and panels[0] < notices[0][0] < panels[1], "no withdrawal notice between the two panels"
    assert all("press enter" not in x.lower() for _, x in notices), f"the notice asks for Enter: {notices[0][1]!r}"
    assert len(feeder.calls) == len(feeder.given) == 3, "input() was not called once per line"
    assert feeder.max_pending == 1, "two console reads were pending at once"


def test_line_typed_while_no_prompt_waits_is_not_given_to_a_later_prompt(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """V4.5: a line typed after the withdrawal, with no prompt waiting, reaches no run,
    and crewAI shows that it was discarded before any later prompt is started."""
    feeder = harness.feeder(monkeypatch)
    screen = Screen(monkeypatch)
    agent = make_agent("solo", lambda call: final(f"{call.task}-answer-{call.index}"), LIMIT)

    error, held = expect_timeout(
        lambda: agent.execute_task(make_task("FIRST-TASK", agent, human_input=True)),
        lambda: feeder.pending == 1,
    )
    assert_timed_out_while_held(error, held, "the work's console prompt")
    # Precondition: the prompt was withdrawn while its read was pending, so the line
    # given next is that withdrawn read's line.
    assert screen.wait_text("withdrawn", -1, BOUND_S), "no withdrawal notice"

    feeder.give("LINE-1")
    line_given = feeder.given[0][0]
    assert feeder.wait_answered(1)
    screen.wait_text("discarded", line_given, CONFIRM_S)
    later_started = tick()
    agent.max_execution_time = 30
    later = harness.start(
        lambda: agent.execute_task(make_task("LATER-TASK", agent, human_input=True)), "later-run"
    )
    assert feeder.wait_calls(2), "the later run never read the console"
    feeder.give("")
    assert later.wait()
    assert later.error is None, later.error
    assert later.result == "LATER-TASK-answer-0"
    assert all("LINE-1" not in c.text for c in llm_of(agent).calls_for("LATER-TASK"))
    confirmations = screen.texts("discarded", line_given)
    assert confirmations and confirmations[0][0] < later_started, (
        f"no confirmation of the discard before any later prompt was started ({confirmations!r})"
    )


def test_timed_out_work_does_not_prompt_after_timeout(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """V4.6: work that reaches its feedback step after the timeout does not prompt."""
    feeder = harness.feeder(monkeypatch)
    blocked = harness.gate("the timed-out work's LLM call")

    def script(call: LLMCall) -> str:
        blocked.hold()
        return final("first-answer")

    agent = make_agent("solo", script, LIMIT)
    error, held = expect_timeout(
        lambda: agent.execute_task(make_task("FIRST-TASK", agent, human_input=True)),
        lambda: blocked.holding,
    )
    assert_timed_out_while_held(error, held, "the work's LLM call")

    blocked.release.set()
    assert harness.wait_idle(), "the timed-out work did not end"
    assert feeder.calls == [], "the timed-out work read the console"
    assert len(llm_of(agent).calls) == 1, "the timed-out work called the LLM again"


def test_custom_provider_not_asked_by_timed_out_work(harness: Harness) -> None:
    """V4.7: a custom human-input provider is not asked by the timed-out work."""
    blocked = harness.gate("the timed-out work's LLM call")

    def script(call: LLMCall) -> str:
        blocked.hold()
        return final("first-answer")

    provider = RecordingProvider()
    token = set_provider(provider)
    try:
        agent = make_agent("solo", script, LIMIT)
        error, held = expect_timeout(
            lambda: agent.execute_task(make_task("FIRST-TASK", agent, human_input=True)),
            lambda: blocked.holding,
        )
        assert_timed_out_while_held(error, held, "the work's LLM call")
        blocked.release.set()
        assert harness.wait_idle(), "the timed-out work did not end"
        assert provider.asked == [], "the timed-out work asked the custom provider"
    finally:
        harness.release_all()
        harness.wait_idle()
        _provider.reset(token)


@pytest.mark.parametrize("started", ["direct", "via_later_delegation"])
def test_later_run_on_coworker_runs_while_delegated_work_continues(
    harness: Harness, started: str
) -> None:
    """V4.8: a later run on the coworker, direct or delegated, runs uncharged."""
    blocked = harness.gate("the delegated SUB's tool")

    def worker_script(call: LLMCall) -> str:
        if call.task == "SUB-TASK":
            return act("hold_tool", n=1) if call.index == 0 else final("result-of-SUB-TASK")
        return final(f"result-of-{call.task}")

    worker = make_agent("worker", worker_script, None, tools=[hold_tool(blocked)])
    tool = delegation_tool(worker)

    def manager_script(call: LLMCall) -> str:
        if call.index == 0:
            sub = "SUB-TASK" if call.task == "MANAGER-TASK" else "SUB2-TASK"
            return delegate(tool, f"{sub} delegated")
        return final(f"answer-of-{call.task}")

    manager = make_agent("manager", manager_script, LIMIT)
    error, held = expect_timeout(
        lambda: manager.execute_task(make_task("MANAGER-TASK", manager), tools=[tool]),
        lambda: blocked.holding,
    )
    assert_timed_out_while_held(error, held, "the delegated work's tool")

    if started == "direct":
        result = worker.execute_task(make_task("WORKER-OWN-TASK", worker), tools=[plain_tool()])
        assert result == "result-of-WORKER-OWN-TASK"
    else:
        result = manager.execute_task(make_task("MANAGER2-TASK", manager), tools=[tool])
        assert result == "answer-of-MANAGER2-TASK"
        observed = llm_of(manager).calls_for("MANAGER2-TASK")[1].text
        assert "result-of-SUB2-TASK" in observed, "the later delegation did not return the coworker's result"
    assert blocked.holding, "the delegated work ended before the later run returned"
    assert worker._times_executed == 0


def test_delegated_run_preparing_at_timeout_does_not_take_coworker_executor(
    harness: Harness,
) -> None:
    """V4.9: a delegated run still preparing at the timeout does not take over the coworker."""
    recalling = harness.gate("the worker's memory recall for SUB")
    sub_tool = harness.gate("SUB's tool")
    sub_called = threading.Event()

    def on_recall(query: str) -> None:
        if query.startswith("SUB-TASK"):
            recalling.hold()

    memory = MemoryStub(on_recall=on_recall)

    def worker_script(call: LLMCall) -> str:
        if call.task == "SUB-TASK":
            if call.index == 0:
                sub_called.set()
                return act("hold_tool", n=1)
            return final("result-of-SUB")
        if call.index == 0:  # WAIT-TASK, the later run
            recalling.release.set()  # SUB finishes preparing and reaches its executor
            sub_called.wait(BOUND_S)
            return act("plain_tool", n=0)
        return final("result-of-WAIT")

    worker = make_agent(
        "worker", worker_script, None, tools=[hold_tool(sub_tool), plain_tool()], memory=memory
    )
    tool = delegation_tool(worker)
    manager = make_agent(
        "manager",
        lambda call: delegate(tool, "SUB-TASK delegated") if call.index == 0 else final("done"),
        LIMIT,
    )
    error, held = expect_timeout(
        lambda: manager.execute_task(make_task("MANAGER-TASK", manager), tools=[tool]),
        lambda: recalling.holding,
    )
    assert_timed_out_while_held(error, held, "the delegated run's preparation")

    result = worker.execute_task(make_task("WAIT-TASK", worker), tools=[plain_tool()])
    assert sub_tool.holding, "the delegated run ended before the later run returned"
    assert sub_called.is_set()
    assert result == "result-of-WAIT"
    sub_tool.release.set()
    assert harness.wait_idle()
    assert_attributed(llm_of(worker), "WAIT-TASK")
    assert_attributed(llm_of(worker), "SUB-TASK")
    assert sorted(memory.saves) == ["Task: SUB-TASK delegated", "Task: WAIT-TASK"]


def test_detached_run_preparation_keeps_later_runs_repeat_detection(harness: Harness) -> None:
    """V4.10: a detached run's preparation does not reset the later run's tool record."""
    manager_call = harness.gate("the manager's first LLM call")
    sub_tool = harness.gate("SUB's tool")
    sub_prepared = threading.Event()

    def worker_script(call: LLMCall) -> str:
        if call.task == "SUB-TASK":
            if call.index == 0:
                sub_prepared.set()
                return act("hold_tool", n=1)
            return final("result-of-SUB")
        if call.index == 0:  # REPEAT-TASK, the later run
            return act("probe_tool", n=3)
        if call.index == 1:
            manager_call.release.set()  # the work delegates SUB now, after its timeout
            sub_prepared.wait(BOUND_S)
            return act("probe_tool", n=3)
        flagged = "reusing the same input" in call.text
        return final("REPEAT-FLAGGED" if flagged else "REPEAT-NOT-FLAGGED")

    probe = fn_tool("probe_tool", lambda n: f"probe-out-{n}")
    worker = make_agent("worker", worker_script, None, tools=[hold_tool(sub_tool), probe])
    tool = delegation_tool(worker)

    def manager_script(call: LLMCall) -> str:
        if call.index == 0:
            manager_call.hold()
            return delegate(tool, "SUB-TASK delegated")
        return final("done")

    manager = make_agent("manager", manager_script, LIMIT)
    error, held = expect_timeout(
        lambda: manager.execute_task(make_task("MANAGER-TASK", manager), tools=[tool]),
        lambda: manager_call.holding,
    )
    assert_timed_out_while_held(error, held, "the manager's first LLM call")

    result = worker.execute_task(make_task("REPEAT-TASK", worker), tools=[probe])
    assert sub_tool.holding, "the detached run ended before the later run returned"
    assert sub_prepared.is_set()
    assert result == "REPEAT-FLAGGED"


def test_abandoned_failures_do_not_use_coworker_retry_allowance(harness: Harness) -> None:
    """V4.11: failures of the abandoned delegated run do not use the coworker's allowance."""
    first_tool = harness.gate("SUB's tool on its first attempt")
    third_tool = harness.gate("SUB's tool on its third attempt")

    def body(n: int) -> str:
        (first_tool if n == 1 else third_tool).hold()
        return f"hold-out-{n}"

    def worker_script(call: LLMCall) -> str:
        if call.task == "SUB-TASK":
            steps = [act("hold_tool", n=1), "boom", "boom", act("hold_tool", n=3)]
            if call.index < len(steps):
                if steps[call.index] == "boom":
                    raise ValueError(f"SUB-boom-{call.index}")
                return steps[call.index]
            return final("result-of-SUB")
        if call.index < 2:  # LIVE-TASK fails twice, then answers
            raise ValueError(f"live-boom-{call.index}")
        return final("result-of-LIVE")

    worker = make_agent("worker", worker_script, None, tools=[fn_tool("hold_tool", body)])
    tool = delegation_tool(worker)
    manager = make_agent(
        "manager",
        lambda call: delegate(tool, "SUB-TASK delegated") if call.index == 0 else final("done"),
        LIMIT,
    )
    error, held = expect_timeout(
        lambda: manager.execute_task(make_task("MANAGER-TASK", manager), tools=[tool]),
        lambda: first_tool.holding,
    )
    assert_timed_out_while_held(error, held, "the delegated work's tool")

    first_tool.release.set()  # SUB fails twice after the timeout, then holds again
    assert third_tool.reached.wait(BOUND_S), "SUB was not retried twice"
    result = worker.execute_task(make_task("LIVE-TASK", worker), tools=[plain_tool()])
    assert third_tool.holding, "the abandoned run ended before the later run returned"
    assert result == "result-of-LIVE"
    assert worker._times_executed == 2


def test_detached_finalize_does_not_reach_later_coworker_run(harness: Harness) -> None:
    """V4.12: a detached run's finalize leaves the later run's raw and messages alone."""
    manager_call = harness.gate("the manager's first LLM call")
    manager_after = harness.gate("the manager's LLM call after SUB returned")

    def worker_script(call: LLMCall) -> str:
        if call.task == "SUB-TASK":
            return act("answer_tool", n=2)
        manager_call.release.set()  # the work delegates SUB now, after its timeout
        manager_after.reached.wait(BOUND_S)  # SUB has run, finalized and returned
        return final("own-answer-of-LATER")

    worker = make_agent("worker", worker_script, None, tools=[answer_tool()])
    tool = delegation_tool(worker)

    def manager_script(call: LLMCall) -> str:
        if call.index == 0:
            manager_call.hold()
            return delegate(tool, "SUB-TASK delegated")
        manager_after.hold()
        return final("done")

    manager = make_agent("manager", manager_script, LIMIT)
    error, held = expect_timeout(
        lambda: manager.execute_task(make_task("MANAGER-TASK", manager), tools=[tool]),
        lambda: manager_call.holding,
    )
    assert_timed_out_while_held(error, held, "the manager's first LLM call")

    output = make_task("LATER-TASK", worker).execute_sync(agent=worker)
    assert manager_after.holding, "SUB had not returned, or the work ended before the later run did"
    assert output.raw == "own-answer-of-LATER"
    contents = [str(m.get("content")) for m in output.messages]
    assert contents, "the later run's TaskOutput.messages are empty"
    assert any("LATER-TASK" in c for c in contents)
    assert not any("SUB-TASK" in c for c in contents)


@pytest.mark.parametrize("delegated", ["delegated_before", "delegated_after"])
def test_coworker_own_timeout_inside_abandoned_work_keeps_later_run_executor(
    harness: Harness, delegated: str
) -> None:
    """V4.13: the coworker's own timeout does not drop a later run's executor."""
    manager_call = harness.gate("the manager's first LLM call")
    sub_tool = harness.gate("SUB's tool")
    manager_after = harness.gate("the manager's LLM call after SUB's own timeout")
    sub_timed_out = threading.Event()

    def worker_script(call: LLMCall) -> str:
        if call.task == "SUB-TASK":
            return act("hold_tool", n=1) if call.index == 0 else final("result-of-SUB")
        sub_timed_out.wait(BOUND_S)  # WORKER-OWN-TASK runs across SUB's own timeout
        return final("result-of-WORKER-OWN-TASK")

    worker = make_agent("worker", worker_script, 2, tools=[hold_tool(sub_tool)])
    tool = delegation_tool(worker)

    def manager_script(call: LLMCall) -> str:
        if call.index == 0:
            if delegated == "delegated_after":
                manager_call.hold()
            return delegate(tool, "SUB-TASK delegated")
        if "timed out" in call.text:
            sub_timed_out.set()
        manager_after.hold()
        return final("done")

    manager = make_agent("manager", manager_script, LIMIT)
    held_point = manager_call if delegated == "delegated_after" else sub_tool
    error, held = expect_timeout(
        lambda: manager.execute_task(make_task("MANAGER-TASK", manager), tools=[tool]),
        lambda: held_point.holding,
    )
    assert_timed_out_while_held(error, held, held_point.name)

    if delegated == "delegated_after":
        manager_call.release.set()  # the work delegates SUB now, after its timeout
    assert sub_tool.reached.wait(BOUND_S), "SUB was never delegated"
    # SUB's timed wait has begun with the worker's limit of 2 s, and SUB keeps that
    # limit: execute_task reads the field once, and a TimeoutError is not retried.
    # The later run gets a limit above every bound the test waits on, so its own
    # limit cannot race SUB's, which may end only milliseconds before it.
    worker.max_execution_time = 30
    output = make_task("WORKER-OWN-TASK", worker).execute_sync(agent=worker, tools=[plain_tool()])
    assert sub_timed_out.is_set(), "SUB's own timeout did not come during the later run"
    assert sub_tool.holding, "SUB ended before the later run returned"
    assert output.raw == "result-of-WORKER-OWN-TASK"
    assert output.messages, "the later run's TaskOutput.messages are empty"
    assert worker.agent_executor is not None


def test_nested_limit_abandonment_reaches_sub_coworker(harness: Harness) -> None:
    """V4.14: manager (limit 1) -> worker (limit 30) -> subworker; the subworker is freed."""
    blocked = harness.gate("the subworker's tool")

    def subworker_script(call: LLMCall) -> str:
        if call.task == "SUBSUB-TASK":
            return act("hold_tool", n=1) if call.index == 0 else final("result-of-SUBSUB")
        return final(f"result-of-{call.task}")

    subworker = make_agent("subworker", subworker_script, None, tools=[hold_tool(blocked)])
    to_subworker = delegation_tool(subworker)
    worker = make_agent(
        "worker",
        lambda call: delegate(to_subworker, "SUBSUB-TASK delegated", "subworker")
        if call.index == 0
        else final("result-of-SUB"),
        30,
        tools=[to_subworker],
    )
    to_worker = delegation_tool(worker)
    manager = make_agent(
        "manager",
        lambda call: delegate(to_worker, "SUB-TASK delegated") if call.index == 0 else final("done"),
        LIMIT,
    )
    error, held = expect_timeout(
        lambda: manager.execute_task(make_task("MANAGER-TASK", manager), tools=[to_worker]),
        lambda: blocked.holding,
    )
    assert_timed_out_while_held(error, held, "the subworker's tool")

    result = subworker.execute_task(make_task("SUBWORKER-OWN-TASK", subworker), tools=[plain_tool()])
    assert blocked.holding, "the abandoned work ended before the later run returned"
    assert result == "result-of-SUBWORKER-OWN-TASK"
    assert subworker._times_executed == 0


def test_live_failures_count_for_abandoned_retry(harness: Harness) -> None:
    """V4.15: the live run's failures count when the abandoned work's run fails later."""
    manager_call = harness.gate("the manager's first LLM call")
    sub_b_tool = harness.gate("SUB-B's tool")

    def worker_script(call: LLMCall) -> str:
        if call.task == "SUB-A":
            if call.index == 0:
                raise ValueError("SUB-A-boom")
            return final("result-of-SUB-A")
        if call.task == "SUB-B":
            if call.index == 0:
                return act("hold_tool", n=2)
            if call.index == 1:
                raise ValueError("SUB-B-boom")
            return final("result-of-SUB-B")
        if call.index < 2:  # LIVE-TASK fails twice, then answers
            raise ValueError(f"live-boom-{call.index}")
        return final("result-of-LIVE")

    worker = make_agent("worker", worker_script, None, tools=[hold_tool(sub_b_tool)])
    tool = delegation_tool(worker)

    def manager_script(call: LLMCall) -> str:
        if call.index == 0:
            manager_call.hold()
            return delegate(tool, "SUB-A delegated")
        if call.index == 1:
            return delegate(tool, "SUB-B delegated")
        return final("done")

    manager = make_agent("manager", manager_script, LIMIT)
    error, held = expect_timeout(
        lambda: manager.execute_task(make_task("MANAGER-TASK", manager), tools=[tool]),
        lambda: manager_call.holding,
    )
    assert_timed_out_while_held(error, held, "the manager's first LLM call")

    manager_call.release.set()  # SUB-A fails once and is retried; SUB-B then holds
    assert sub_b_tool.reached.wait(BOUND_S), "SUB-B was never delegated"
    result = worker.execute_task(make_task("LIVE-TASK", worker), tools=[plain_tool()])
    assert sub_b_tool.holding, "the abandoned work ended before the live run returned"
    assert result == "result-of-LIVE"
    assert worker._times_executed == 2

    sub_b_tool.release.set()
    assert harness.wait_idle()
    assert len(llm_of(worker).calls_for("SUB-B")) == 2, "SUB-B was retried"
    observed = llm_of(manager).calls_for("MANAGER-TASK")[2].text
    assert "Error executing task with agent 'worker'. Error: SUB-B-boom" in observed


def test_delegated_run_whose_executor_build_straddles_the_timeout(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """V4.16: a delegated run whose executor build spans the timeout runs detached."""
    building = harness.gate("the worker's executor build for SUB")
    sub_tool = harness.gate("SUB's tool")
    sub_called = threading.Event()
    worker: Agent | None = None
    real_add_skill_loader_tool = Agent._add_skill_loader_tool

    def add_skill_loader_tool(self: Agent, tools: Any, task: Any = None) -> Any:
        is_sub = task is not None and task.description.startswith("SUB-TASK")
        if self is worker and is_sub and not building.reached.is_set():
            building.hold()
        return real_add_skill_loader_tool(self, tools, task=task)

    monkeypatch.setattr(Agent, "_add_skill_loader_tool", add_skill_loader_tool)

    def worker_script(call: LLMCall) -> str:
        if call.task == "SUB-TASK":
            if call.index == 0:
                sub_called.set()
                return act("hold_tool", n=1)
            return final("result-of-SUB")
        if call.index == 0:  # WORKER-OWN-TASK, the later run
            building.release.set()  # SUB's build ends; SUB installs or detaches now
            sub_called.wait(BOUND_S)
            return act("plain_tool", n=0)
        return final("result-of-WORKER-OWN-TASK")

    worker = make_agent("worker", worker_script, None, tools=[hold_tool(sub_tool), plain_tool()])
    tool = delegation_tool(worker)
    manager = make_agent(
        "manager",
        lambda call: delegate(tool, "SUB-TASK delegated") if call.index == 0 else final("done"),
        LIMIT,
    )
    error, held = expect_timeout(
        lambda: manager.execute_task(make_task("MANAGER-TASK", manager), tools=[tool]),
        lambda: building.holding,
    )
    assert_timed_out_while_held(error, held, "the delegated run's executor build")

    result = worker.execute_task(make_task("WORKER-OWN-TASK", worker), tools=[plain_tool()])
    assert sub_tool.holding, "SUB ended before the later run returned"
    assert result == "result-of-WORKER-OWN-TASK"
    assert worker._times_executed == 0
    sub_tool.release.set()
    assert harness.wait_idle()
    assert_attributed(llm_of(worker), "SUB-TASK")
    assert_attributed(llm_of(worker), "WORKER-OWN-TASK")


def test_abandoned_hook_prompt_and_later_feedback_prompt_each_get_their_line(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """V4.17: an abandoned hook prompt and a later feedback prompt each get their own line."""
    feeder = harness.feeder(monkeypatch)
    panels = record_panels(monkeypatch)
    first_call = harness.gate("the timed-out work's first LLM call")
    later_answered = threading.Event()
    hook_lines: list[str] = []

    def hook(context: ToolCallHookContext) -> bool | None:
        if context.tool_name != "gated_tool":
            return None
        hook_lines.append(context.request_human_input(prompt="Run gated_tool?", default_message="Type approve:"))
        return None if hook_lines[-1] == "approve" else False

    register_before_tool_call_hook(hook)
    harness.cleanups.append(lambda: unregister_before_tool_call_hook(hook))

    def script(call: LLMCall) -> str:
        if call.task == "FIRST-TASK":
            if call.index == 0:
                first_call.hold()
                return act("gated_tool", n=1)
            return final("first-done")
        later_answered.set()
        return final(f"later-answer-{call.index}")

    agent = make_agent("solo", script, LIMIT, tools=[fn_tool("gated_tool", lambda n: f"gated-out-{n}")])
    error, held = expect_timeout(
        lambda: agent.execute_task(make_task("FIRST-TASK", agent)), lambda: first_call.holding
    )
    assert_timed_out_while_held(error, held, "the work's first LLM call")

    first_call.release.set()  # the work goes on: its tool call's hook asks for a line
    assert feeder.wait_calls(1), "the hook prompt never read the console"
    agent.max_execution_time = 30
    later = harness.start(
        lambda: agent.execute_task(make_task("LATER-TASK", agent, human_input=True)), "later-run"
    )
    assert later_answered.wait(BOUND_S)
    # Not an oracle: the time a prompt that reads beside the hook's is given to show it.
    feeder.wait_calls(2, timeout=1.0)
    feeder.give("approve")
    assert feeder.wait_calls(2), "the later run never read the console"
    feeder.give("please add X")
    assert feeder.wait_calls(3), "the later run did not prompt again after its feedback round"
    feeder.give("")
    assert later.wait()
    assert later.error is None, later.error
    assert hook_lines == ["approve"]
    later_calls = llm_of(agent).calls_for("LATER-TASK")
    assert len(later_calls) == 2 and "please add X" in later_calls[1].text
    assert feeder.max_pending == 1, "two console reads were pending at once"
    approve_given = feeder.given[0][0]
    assert panels.feedback(), "the later run's feedback panel was never printed"
    assert panels.feedback()[0][0] > approve_given, "the later run's panel was printed before the hook got its line"


@pytest.mark.parametrize("when", ["waiting_at_timeout", "asks_after_withdrawal"])
def test_line_typed_for_withdrawn_prompt_never_answers_hook_prompt(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    """V4.18: a hook prompt (an approval gate) never gets the line typed for a withdrawn prompt."""
    feeder = harness.feeder(monkeypatch)
    screen = Screen(monkeypatch)
    asking: list[int] = []
    asked = threading.Event()
    hook_lines: list[str] = []
    gated_runs: list[int] = []

    def hook(context: ToolCallHookContext) -> bool | None:
        if context.tool_name != "gated_tool":
            return None
        asking.append(tick())
        asked.set()
        hook_lines.append(context.request_human_input(prompt="Run gated_tool?"))
        return None if hook_lines[-1] == "approve" else False

    register_before_tool_call_hook(hook)
    harness.cleanups.append(lambda: unregister_before_tool_call_hook(hook))

    def gated_script(call: LLMCall) -> str:
        return act("gated_tool", n=1) if call.index == 0 else final(f"{call.task}-done")

    def timed_script(call: LLMCall) -> str:
        if call.task == "GATED-TASK":
            return gated_script(call)
        return final(f"{call.task}-answer-{call.index}")

    gated = fn_tool("gated_tool", lambda n: gated_runs.append(n) or f"gated-out-{n}")
    timed = make_agent("solo", timed_script, LIMIT, tools=[gated])

    if when == "waiting_at_timeout":
        other = make_agent("other", gated_script, None, tools=[gated])

        def start_other() -> None:
            if feeder.wait_calls(1):
                other.execute_task(make_task("GATED-TASK", other), tools=[gated])

        runner = harness.start(start_other, "gated-run")
    error, held = expect_timeout(
        lambda: timed.execute_task(make_task("FIRST-TASK", timed, human_input=True)),
        lambda: feeder.pending == 1,
    )
    assert_timed_out_while_held(error, held, "the work's console prompt")
    if when == "waiting_at_timeout":
        assert asking, "the hook prompt was not asking when TimeoutError came"
        feeder.give(WITHDRAWN_LINE)  # typed for the feedback panel, right after the timeout
    else:
        timed.max_execution_time = 30
        runner = harness.start(
            lambda: timed.execute_task(make_task("GATED-TASK", timed), tools=[gated]), "gated-run"
        )
        assert asked.wait(BOUND_S), "the later run's hook never asked"
        # Not an oracle: the time a prompt that shows at once is given to show it.
        screen.wait_text("run gated_tool?", -1, timeout=1.0)
        feeder.give(WITHDRAWN_LINE)
    assert feeder.wait_calls(2), "the hook prompt never read a line of its own"
    feeder.give("approve")
    assert runner.wait()
    assert runner.error is None, runner.error

    assert hook_lines == ["approve"], f"the hook prompt returned {hook_lines!r}"
    assert gated_runs == [1]
    withdrawn_given = feeder.given[0][0]
    hooks = [t for t, _ in screen.texts("run gated_tool?")]
    notices = [t for t, _ in screen.texts("withdrawn")]
    assert hooks and hooks[0] > withdrawn_given, "the hook prompt was shown while the withdrawn read was pending"
    assert notices and notices[0] < hooks[0], "no withdrawal notice before the hook prompt"
    assert asking[0] < withdrawn_given, "the hook prompt had not started asking before the line was given"
    assert len(feeder.calls) == len(feeder.given) == 2, "input() was not called once per line"
    assert feeder.max_pending == 1, "two console reads were pending at once"
    assert len(llm_of(timed).calls_for("FIRST-TASK")) == 1, "the timed-out work called the LLM again"


# =========================================================================== criterion 5


def test_timed_out_work_keeps_its_task_after_later_run_prepares(harness: Harness) -> None:
    """V5.1: after the later run's preparation, the work's calls, tools and save stay its own."""
    first_call = harness.gate("the timed-out work's first LLM call")
    saving = harness.gate("the timed-out work's memory save")
    tool_a_runs: list[int] = []

    def on_save(line: str) -> None:
        if line.startswith("Task: FIRST-TASK"):
            saving.hold()

    def tool_a(n: int) -> str:
        tool_a_runs.append(n)
        return f"tool-a-out-{n}"

    def script(call: LLMCall) -> str:
        if call.task == "FIRST-TASK":
            if call.index == 0:
                first_call.hold()
                return act("tool_a", n=1)
            return final("first-done")
        first_call.release.set()  # the work goes on after the later run's preparation
        saving.reached.wait(BOUND_S)
        return final("later-done")

    memory = MemoryStub(on_save=on_save)
    agent = make_agent("solo", script, LIMIT, memory=memory)
    error, held = expect_timeout(
        lambda: agent.execute_task(make_task("FIRST-TASK", agent), tools=[fn_tool("tool_a", tool_a)]),
        lambda: first_call.holding,
    )
    assert_timed_out_while_held(error, held, "the work's first LLM call")

    agent.max_execution_time = 30
    later_tools = [fn_tool("tool_b", lambda n: f"tool-b-out-{n}")]
    result = agent.execute_task(make_task("LATER-TASK", agent), tools=later_tools)
    assert saving.holding, "the timed-out work had not reached its save, or had ended"
    assert result == "later-done"
    assert tool_a_runs == [1], "the timed-out work's tool_a did not run"
    assert_attributed(llm_of(agent), "FIRST-TASK")
    assert memory.saves[0] == "Task: FIRST-TASK"


@pytest.mark.parametrize("later", ["later_direct_run", "second_crew_kickoff"])
def test_delegated_part_keeps_its_task(harness: Harness, later: str) -> None:
    """V5.2: the delegated part's later LLM calls and save carry its own task."""
    sub_tool = harness.gate("SUB's tool")
    sub_saving = harness.gate("SUB's memory save")
    later_started = threading.Event()

    def on_save(line: str) -> None:
        if line.startswith("Task: SUB-TASK"):
            sub_saving.hold()

    memory = MemoryStub(on_save=on_save)

    def worker_script(call: LLMCall) -> str:
        if call.task == "SUB-TASK":
            return act("hold_tool", n=1) if call.index == 0 else final("result-of-SUB")
        sub_tool.release.set()  # WORKER-OWN-TASK: SUB goes on after this run's preparation
        sub_saving.reached.wait(BOUND_S)
        return final(f"result-of-{call.task}")

    worker = make_agent("worker", worker_script, None, tools=[hold_tool(sub_tool)], memory=memory)
    tool = delegation_tool(worker)

    def manager_script(call: LLMCall) -> str:
        if "result-of-SUB" in call.text or "Error executing" in call.text:
            return final("answer-after-SUB")
        if not later_started.is_set():
            return delegate(tool, "SUB-TASK delegated")
        sub_tool.release.set()  # the second kickoff: SUB goes on after its rebuild
        sub_saving.reached.wait(BOUND_S)
        return final("answer-of-second-kickoff")

    manager = make_agent("manager", manager_script, LIMIT)
    if later == "later_direct_run":
        error, held = expect_timeout(
            lambda: manager.execute_task(make_task("MANAGER-TASK", manager), tools=[tool]),
            lambda: sub_tool.holding,
        )
        assert_timed_out_while_held(error, held, "the delegated work's tool")
        later_started.set()
        result = worker.execute_task(make_task("WORKER-OWN-TASK", worker), tools=[plain_tool()])
        assert result == "result-of-WORKER-OWN-TASK"
    else:
        crew = Crew(agents=[manager, worker], tasks=[make_task("MANAGER-TASK", manager, tools=[tool])])
        error, held = expect_timeout(crew.kickoff, lambda: sub_tool.holding)
        assert_timed_out_while_held(error, held, "the delegated work's tool")
        later_started.set()
        manager.max_execution_time = 30
        assert crew.kickoff().raw == "answer-of-second-kickoff"
    assert sub_saving.holding, "SUB had not reached its save, or had ended"
    assert_attributed(llm_of(worker), "SUB-TASK")
    assert "Task: SUB-TASK delegated" in memory.saves


# =========================================================================== criterion 6


@pytest.mark.parametrize("outcome", ["result", "value_error", "hook_aborted"])
def test_in_limit_outcomes_unchanged(harness: Harness, outcome: str) -> None:
    """V6.1: a result, an ordinary error and a deliberate stop inside the limit."""

    def script(call: LLMCall) -> str:
        if outcome == "value_error":
            raise ValueError("boom")
        if outcome == "hook_aborted":
            raise HookAborted("stop")
        return final("in-limit-result")

    agent = make_agent("solo", script, 30)
    task = make_task("IN-LIMIT-TASK", agent)
    if outcome == "result":
        assert agent.execute_task(task) == "in-limit-result"
        assert agent._times_executed == 0
    elif outcome == "value_error":
        with pytest.raises(RuntimeError) as raised:
            agent.execute_task(task)
        assert str(raised.value) == "Task execution failed: boom"
        assert len(llm_of(agent).calls) == 3
        assert agent._times_executed == 3
    else:
        with pytest.raises(HookAborted):
            agent.execute_task(task)
        assert len(llm_of(agent).calls) == 1
        assert agent._times_executed == 0


def test_sequential_tools_results_kept_with_limit(harness: Harness) -> None:
    """V6.2: a second run in the limit returns the first run's result_as_answer output."""

    def script(call: LLMCall) -> str:
        if call.task == "FIRST-TASK":
            return act("answer_tool", n=1)
        return final("own-answer-of-SECOND")

    agent = make_agent("solo", script, 30)
    first = agent.execute_task(make_task("FIRST-TASK", agent), tools=[answer_tool()])
    second = agent.execute_task(make_task("SECOND-TASK", agent), tools=[plain_tool()])
    assert first == "ANSWER-TOOL-OUTPUT-1"
    assert second == "ANSWER-TOOL-OUTPUT-1"


def test_coworker_result_as_answer_stays_coworkers_in_limit(harness: Harness) -> None:
    """V6.3: a coworker's result_as_answer inside the limit stays the coworker's."""

    def worker_script(call: LLMCall) -> str:
        if call.task == "SUB-TASK":
            return act("answer_tool", n=5)
        return final(f"own-answer-of-{call.task}")

    worker = make_agent("worker", worker_script, None, tools=[answer_tool()])
    tool = delegation_tool(worker)
    manager = make_agent(
        "manager",
        lambda call: delegate(tool, "SUB-TASK delegated") if call.index == 0 else final("answer-of-MANAGER-TASK"),
        30,
    )
    assert manager.execute_task(make_task("MANAGER-TASK", manager), tools=[tool]) == "answer-of-MANAGER-TASK"
    plain = worker.execute_task(make_task("WORKER-OWN-TASK", worker), tools=[plain_tool()])
    assert plain == "ANSWER-TOOL-OUTPUT-5"


def test_failed_attempt_tool_results_reach_retry(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    """V6.4: the retry of a failed attempt returns that attempt's result_as_answer output."""
    feeder = harness.feeder(monkeypatch)
    feeder.give(OSError("console read failed"))
    feeder.give("")

    def script(call: LLMCall) -> str:
        if call.index == 0:
            return act("answer_tool", n=1)
        return final("own-answer-of-retry")

    agent = make_agent("solo", script, 30, tools=[answer_tool()])
    result = agent.execute_task(make_task("HI-TASK", agent, human_input=True))
    assert result == "ANSWER-TOOL-OUTPUT-1"
    assert agent._times_executed == 1


def _run_until_released(harness: Harness, call: Callable[[], Any], gate: Gate) -> Runner:
    """Starts the timed call, then releases ``gate`` once the call's limit has passed.

    The call ends with ``TimeoutError`` at its limit, or, where it waits for the work,
    after the release; only its outcome is used.
    """
    runner = harness.start(call, "timed-caller")
    assert gate.reached.wait(BOUND_S), f"{gate.name} was never reached"
    runner.wait(LIMIT + 2.0)
    gate.release.set()
    assert runner.wait(), "the timed call did not end"
    assert harness.wait_idle(), "the timed-out work did not end"
    return runner


def test_abandoned_coworker_run_with_own_limit_is_retried(harness: Harness) -> None:
    """V6.5: the coworker's run (own limit 30) that fails after the caller's timeout is retried."""
    sub_tool = harness.gate("SUB's tool")

    def worker_script(call: LLMCall) -> str:
        if call.index == 0:
            return act("hold_tool", n=1)
        if call.index == 1:
            raise ValueError("SUB-boom")
        return final("result-of-SUB")

    worker = make_agent("worker", worker_script, 30, tools=[hold_tool(sub_tool)])
    tool = delegation_tool(worker)
    manager = make_agent(
        "manager",
        lambda call: delegate(tool, "SUB-TASK delegated") if call.index == 0 else final("done"),
        LIMIT,
    )
    runner = _run_until_released(
        harness, lambda: manager.execute_task(make_task("MANAGER-TASK", manager), tools=[tool]), sub_tool
    )
    assert isinstance(runner.error, TimeoutError)
    assert "result-of-SUB" in llm_of(manager).calls_for("MANAGER-TASK")[1].text


def test_abandoned_coworker_run_stops_when_allowance_used(harness: Harness) -> None:
    """V6.6: with the coworker's allowance used up, its failing run is not retried."""
    sub_tool = harness.gate("SUB's tool")

    def worker_script(call: LLMCall) -> str:
        if call.index == 0:
            return act("hold_tool", n=1)
        if call.index == 1:
            raise ValueError("SUB-boom")
        return final("result-of-SUB")

    worker = make_agent("worker", worker_script, 30, tools=[hold_tool(sub_tool)])
    worker._times_executed = 2
    tool = delegation_tool(worker)
    manager = make_agent(
        "manager",
        lambda call: delegate(tool, "SUB-TASK delegated") if call.index == 0 else final("done"),
        LIMIT,
    )
    runner = _run_until_released(
        harness, lambda: manager.execute_task(make_task("MANAGER-TASK", manager), tools=[tool]), sub_tool
    )
    assert isinstance(runner.error, TimeoutError)
    assert len(llm_of(worker).calls_for("SUB-TASK")) == 2, "SUB was retried"
    observed = llm_of(manager).calls_for("MANAGER-TASK")[1].text
    assert "Error: Task execution failed: SUB-boom" in observed


def test_second_failing_abandoned_run_on_coworker_stops(harness: Harness) -> None:
    """V6.7: after its timeout the work delegates twice; the second run stops after two attempts."""
    manager_call = harness.gate("the manager's first LLM call")

    def worker_script(call: LLMCall) -> str:
        if call.task == "SUB-A":
            if call.index == 0:
                raise ValueError("SUB-A-boom")
            return final("result-of-SUB-A")
        if call.index < 2:
            raise ValueError("SUB-B-boom")
        return final("result-of-SUB-B")

    worker = make_agent("worker", worker_script, None)
    tool = delegation_tool(worker)

    def manager_script(call: LLMCall) -> str:
        if call.index == 0:
            manager_call.hold()
            return delegate(tool, "SUB-A delegated")
        if call.index == 1:
            return delegate(tool, "SUB-B delegated")
        return final("done")

    manager = make_agent("manager", manager_script, LIMIT)
    runner = _run_until_released(
        harness, lambda: manager.execute_task(make_task("MANAGER-TASK", manager), tools=[tool]), manager_call
    )
    assert isinstance(runner.error, TimeoutError)
    assert len(llm_of(worker).calls_for("SUB-B")) == 2
    assert "Error: SUB-B-boom" in llm_of(manager).calls_for("MANAGER-TASK")[2].text


def test_delegation_after_timeout_runs_on_idle_coworker_with_own_limit(harness: Harness) -> None:
    """V6.9: a delegation made after the timeout runs on the idle coworker (own limit 30)."""
    manager_call = harness.gate("the manager's first LLM call")
    worker = make_agent("worker", lambda call: final("result-of-SUB"), 30)
    tool = delegation_tool(worker)

    def manager_script(call: LLMCall) -> str:
        if call.index == 0:
            manager_call.hold()
            return delegate(tool, "SUB-TASK delegated")
        return final("done")

    manager = make_agent("manager", manager_script, LIMIT)
    runner = _run_until_released(
        harness, lambda: manager.execute_task(make_task("MANAGER-TASK", manager), tools=[tool]), manager_call
    )
    assert isinstance(runner.error, TimeoutError)
    assert "result-of-SUB" in llm_of(manager).calls_for("MANAGER-TASK")[1].text
    assert worker._times_executed == 0


def test_detached_run_result_as_answer_is_its_own(harness: Harness) -> None:
    """V6.10: the late delegated run returns its own result_as_answer output."""
    manager_call = harness.gate("the manager's first LLM call")

    def worker_script(call: LLMCall) -> str:
        return act("answer_tool", n=1 if call.task == "FIRST-TASK" else 2)

    worker = make_agent("worker", worker_script, 30, tools=[answer_tool()])
    assert worker.execute_task(make_task("FIRST-TASK", worker)) == "ANSWER-TOOL-OUTPUT-1"
    tool = delegation_tool(worker)

    def manager_script(call: LLMCall) -> str:
        if call.index == 0:
            manager_call.hold()
            return delegate(tool, "SUB-TASK delegated")
        return final("done")

    manager = make_agent("manager", manager_script, LIMIT)
    runner = _run_until_released(
        harness, lambda: manager.execute_task(make_task("MANAGER-TASK", manager), tools=[tool]), manager_call
    )
    assert isinstance(runner.error, TimeoutError)
    observed = llm_of(manager).calls_for("MANAGER-TASK")[1].text
    assert "ANSWER-TOOL-OUTPUT-2" in observed
    assert "ANSWER-TOOL-OUTPUT-1" not in observed


# =========================================================================== included scope


@pytest.mark.parametrize(
    "how", ["default_prompt_withdrawn", "custom_provider_answers_late", "write_held_up_at_timeout"]
)
def test_training_records_nothing_after_timeout(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, tmp_path: Any, how: str
) -> None:
    """V7.1: in training mode the timed-out work leaves no training data behind."""
    monkeypatch.chdir(tmp_path)
    agent = make_agent("trainee", lambda call: final(f"answer-{call.index}"), LIMIT)
    crew = Crew(agents=[agent], tasks=[make_task("TRAIN-TASK", agent)])
    token = None
    if how == "default_prompt_withdrawn":
        # The release right after TimeoutError completes the prompt's pending read
        # within one wait slice of the abandonment flag. So this also catches a
        # withdrawn prompt that takes a completed read before it checks whether its
        # run is abandoned: the line becomes its answer, and the work calls the LLM
        # again. It catches that order whenever the release lands within the slice;
        # placing the line there by construction would need a pause point in the
        # production code.
        feeder = harness.feeder(monkeypatch)
        blocked: Callable[[], bool] = lambda: feeder.pending == 1  # noqa: E731
    elif how == "custom_provider_answers_late":
        answering = harness.gate("the custom provider")

        def answer(formatted_answer: Any, context: Any) -> Any:
            answering.hold()
            context._handle_crew_training_output(formatted_answer, "late")
            return formatted_answer

        token = set_provider(RecordingProvider(answer))
        blocked = lambda: answering.holding  # noqa: E731
    else:
        backend = hold_training_writes(harness, tmp_path)
        harness.feeder(monkeypatch).give("train-feedback")
        blocked = lambda: backend.holding  # noqa: E731
    try:
        error, held = expect_timeout(lambda: crew.train(1, "trained.pkl"), blocked)
        assert_timed_out_while_held(error, held, "the training step")
        calls_at_timeout = len(llm_of(agent).calls)
        harness.release_all()
        assert harness.wait_idle(), "the timed-out work did not end"
        assert CrewTrainingHandler(TRAINING_DATA_FILE).load() == {}
        if how != "write_held_up_at_timeout":
            assert len(llm_of(agent).calls) == calls_at_timeout, "the timed-out work called the LLM again"
    finally:
        harness.release_all()
        harness.wait_idle()
        if token is not None:
            _provider.reset(token)


posix_signals = pytest.mark.skipif(not hasattr(signal, "pthread_kill"), reason="POSIX only")


@contextmanager
def interrupts_raise() -> Iterator[int]:
    """SIGINT raises KeyboardInterrupt in the main thread, the test's, for this block."""
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("the test body does not run on the main thread")
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        yield threading.get_ident()
    finally:
        signal.signal(signal.SIGINT, previous)


@posix_signals
def test_interrupted_caller_abandons_work(harness: Harness) -> None:
    """V7.2: Ctrl+C in the caller's wait abandons the work; the coworker is freed."""
    sub_tool = harness.gate("SUB's tool")

    def worker_script(call: LLMCall) -> str:
        if call.task == "SUB-TASK":
            return act("hold_tool", n=1) if call.index == 0 else final("result-of-SUB")
        return final(f"result-of-{call.task}")

    worker = make_agent("worker", worker_script, None, tools=[hold_tool(sub_tool)])
    tool = delegation_tool(worker)
    manager = make_agent(
        "manager",
        lambda call: delegate(tool, "SUB-TASK delegated") if call.index == 0 else final("done"),
        30,
    )
    interrupted_while_held: bool | None = None
    with interrupts_raise() as main_thread:

        def interrupt() -> None:
            if sub_tool.reached.wait(BOUND_S):
                signal.pthread_kill(main_thread, signal.SIGINT)

        harness.start(interrupt, "interrupter")
        try:
            manager.execute_task(make_task("MANAGER-TASK", manager), tools=[tool])
        except KeyboardInterrupt:
            interrupted_while_held = sub_tool.holding
    assert interrupted_while_held is not None, "KeyboardInterrupt never reached the caller"
    assert interrupted_while_held, "KeyboardInterrupt reached the caller only after the work was released"

    result = worker.execute_task(make_task("WORKER-OWN-TASK", worker), tools=[plain_tool()])
    assert sub_tool.holding, "the abandoned work ended before the later run returned"
    assert result == "result-of-WORKER-OWN-TASK"
    assert worker._times_executed == 0


@posix_signals
@pytest.mark.parametrize("behind", ["behind_hook_prompt", "behind_withdrawn_read"])
def test_prompt_waiting_for_its_turn_is_interruptible_and_frees_the_turn(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, behind: str
) -> None:
    """V7.3: a prompt waiting for the console turn can be interrupted and gives the turn up."""
    feeder = harness.feeder(monkeypatch)
    panels = record_panels(monkeypatch)
    if behind == "behind_hook_prompt":
        _interrupt_prompt_behind_hook_prompt(harness, feeder, panels)
    else:
        _interrupt_prompt_behind_withdrawn_read(harness, feeder, panels)


def _interrupt_prompt_behind_hook_prompt(harness: Harness, feeder: Feeder, panels: PanelLog) -> None:
    """A hook prompt holds the console turn on another thread."""
    context = ToolCallHookContext(tool_name="gated_tool", tool_input={}, tool=None)  # type: ignore[arg-type]
    hook_line: list[str] = []
    hook = harness.start(
        lambda: hook_line.append(context.request_human_input(prompt="Hold the turn?")), "hook-prompt"
    )
    assert feeder.wait_calls(1), "the hook prompt never read the console"
    entering = threading.Event()
    outcome: dict[str, Any] = {}
    with interrupts_raise() as main_thread:

        def interrupt() -> None:
            if entering.wait(BOUND_S):
                # Not an oracle: the time a prompt that reads at once is given to show it.
                feeder.wait_calls(2, timeout=1.0)
                signal.pthread_kill(main_thread, signal.SIGINT)

        harness.start(interrupt, "interrupter")
        try:
            entering.set()
            outcome["line"] = SyncHumanInputProvider._prompt_input(None)
        except KeyboardInterrupt:
            outcome["interrupted_while_hook_reads"] = hook.thread.is_alive() and feeder.pending == 1
    assert outcome.get("interrupted_while_hook_reads") is True, outcome
    assert panels.feedback() == [], "the waiting prompt printed its panel"

    feeder.give("hook-line")
    assert hook.wait()
    assert hook_line == ["hook-line"]
    feeder.give("after")
    assert SyncHumanInputProvider._prompt_input(None) == "after"


def _interrupt_prompt_behind_withdrawn_read(harness: Harness, feeder: Feeder, panels: PanelLog) -> None:
    """A timed run's feedback prompt was withdrawn while its read was pending."""
    agent = make_agent("solo", lambda call: final(f"{call.task}-answer-{call.index}"), LIMIT)
    timed = harness.start(
        lambda: agent.execute_task(make_task("FIRST-TASK", agent, human_input=True)), "timed-caller"
    )
    assert timed.wait(), "the timed call did not end"
    assert isinstance(timed.error, TimeoutError), timed.error
    assert feeder.pending == 1, "the withdrawn prompt's read is not pending"
    entering = threading.Event()
    outcome: dict[str, Any] = {}
    with interrupts_raise() as main_thread:

        def interrupt() -> None:
            if entering.wait(BOUND_S):
                # Not an oracle: the time a prompt that shows at once is given to show it.
                panels.wait_feedback(2, timeout=1.0)
                signal.pthread_kill(main_thread, signal.SIGINT)

        harness.start(interrupt, "interrupter")
        try:
            entering.set()
            outcome["line"] = SyncHumanInputProvider._prompt_input(None)
        except KeyboardInterrupt:
            outcome["interrupted_while_withdrawn_read_pending"] = feeder.pending == 1 and len(feeder.calls) == 1
    assert outcome.get("interrupted_while_withdrawn_read_pending") is True, outcome
    assert len(panels.feedback()) == 1, "the waiting prompt printed its panel"

    feeder.give(WITHDRAWN_LINE)
    assert feeder.wait_answered(1)
    # On a thread of its own, so that a prompt that never gets the turn fails at the bound.
    following = harness.start(lambda: SyncHumanInputProvider._prompt_input(None), "following-prompt")
    assert feeder.wait_calls(2), "no prompt read the console after the withdrawn read got its line"
    feeder.give("after")
    assert following.wait(), "the following prompt did not return"
    assert following.error is None, following.error
    assert following.result == "after"
    assert len(panels.feedback()) == 2, "the following prompt did not show its panel"
    assert feeder.max_pending == 1, "two console reads were pending at once"


@pytest.mark.skipif(not hasattr(os, "register_at_fork"), reason="POSIX only")
def test_timeout_when_sweep_thread_cannot_start(harness: Harness, monkeypatch: pytest.MonkeyPatch) -> None:
    """V7.5: when the sweeper's thread cannot be started, the caller still times out at the limit."""
    abandonment = abandonment_module()
    finished = finished_thread()
    if abandonment is not None:
        monkeypatch.setattr(abandonment, SWEEPER, finished)
    blocked = harness.gate("the timed-out work's tool")
    entered: list[int] = []

    def body(n: int) -> str:
        entered.append(n)
        blocked.hold()
        return f"hold-out-{n}"

    def script(call: LLMCall) -> str:
        if call.task == "FIRST-TASK":
            return act("hold_tool", n=1) if call.index == 0 else final("first-done")
        return final(f"result-of-{call.task}")

    agent = make_agent("solo", script, LIMIT, tools=[fn_tool("hold_tool", body)])
    caller = threading.current_thread()
    in_timed_wait: set[int] = set()
    real_execute_with_timeout = Agent._execute_with_timeout

    def execute_with_timeout(self: Agent, task_prompt: str, task: Task, timeout: int) -> Any:
        in_timed_wait.add(threading.get_ident())
        try:
            return real_execute_with_timeout(self, task_prompt, task, timeout)
        finally:
            in_timed_wait.discard(threading.get_ident())

    refused: list[str] = []
    real_start = threading.Thread.start

    def start(thread: threading.Thread) -> None:
        if (
            not refused
            and blocked.reached.is_set()
            and threading.current_thread() is caller
            and threading.get_ident() in in_timed_wait
        ):
            refused.append(thread.name)
            raise RuntimeError("can't start new thread")
        real_start(thread)

    monkeypatch.setattr(Agent, "_execute_with_timeout", execute_with_timeout)
    monkeypatch.setattr(threading.Thread, "start", start)
    entered_at_timeout: list[int] = []

    def held() -> bool:
        entered_at_timeout.extend(entered)
        return blocked.holding

    error, still_held = expect_timeout(lambda: agent.execute_task(make_task("FIRST-TASK", agent)), held)
    assert_timed_out_while_held(error, still_held, "the work's tool")
    assert refused, "no thread start was refused: the sweeper's start was never made"
    assert entered_at_timeout == [1], "the task was retried"
    assert agent._times_executed == 0
    monkeypatch.setattr(threading.Thread, "start", real_start)
    assert agent.execute_task(make_task("LATER-TASK", agent)) == "result-of-LATER-TASK"
    assert abandonment is not None, f"{ABANDONMENT_MODULE} does not exist"


def _timed_call_on_daemon(harness: Harness, agent: Agent, description: str, gate: Gate) -> Runner:
    def call() -> Any:
        try:
            agent.execute_task(make_task(description, agent))
        except TimeoutError:
            return gate.holding
        return None

    return harness.start(call, f"caller-{agent.role}")


def _blocking_agent(harness: Harness, role: str) -> tuple[Agent, Gate]:
    gate = harness.gate(f"{role}'s tool")

    def script(call: LLMCall) -> str:
        if call.task.startswith("LATER"):
            return final(f"result-of-{call.task}")
        return act("hold_tool", n=1) if call.index == 0 else final("done")

    return make_agent(role, script, LIMIT, tools=[hold_tool(gate)]), gate


@pytest.mark.skipif(not hasattr(os, "register_at_fork"), reason="POSIX only")
@pytest.mark.parametrize("state", ["record_only", "queued_sweep_at_fork"])
def test_timeout_after_process_sweeper_is_gone(
    harness: Harness, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    """V7.6: a caller whose sweeper is gone, as in a child after fork, still times out."""
    abandonment = abandonment_module()
    old_sweeper: Any = None
    if state == "record_only":
        old_sweeper = finished_thread()
        if abandonment is not None:
            monkeypatch.setattr(abandonment, SWEEPER, old_sweeper)
    else:
        stop = harness.event()
        p_sweep_waits = threading.Event()
        if abandonment is not None:
            real_sweep = getattr(abandonment, SWEEP)

            def sweep(*args: Any, **kwargs: Any) -> Any:
                roles = agent_roles_in(args, kwargs)
                if roles & {"P", "Q"} and not stop.is_set():
                    if "P" in roles:
                        p_sweep_waits.set()
                    stop.wait(HOLD_S)  # its tree lock stands held by a thread the child lacks
                return real_sweep(*args, **kwargs)

            monkeypatch.setattr(abandonment, SWEEP, sweep)
        p_agent, _ = _blocking_agent(harness, "P")
        q_agent, _ = _blocking_agent(harness, "Q")
        _timed_call_on_daemon(harness, p_agent, "P-TASK", harness.gate("unused"))
        if abandonment is not None:
            assert p_sweep_waits.wait(BOUND_S), "P's sweep never reached the sweeper"
            old_sweeper = getattr(abandonment, SWEEPER)
        _timed_call_on_daemon(harness, q_agent, "Q-TASK", harness.gate("unused"))
        if abandonment is not None:
            deadline = time.monotonic() + BOUND_S
            while getattr(abandonment, SWEEP_QUEUE).qsize() != 1 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert getattr(abandonment, SWEEP_QUEUE).qsize() == 1, "Q's sweep is not queued behind P's"
            getattr(abandonment, AFTER_FORK)()  # as fork calls it in the child

    c_agent, c_gate = _blocking_agent(harness, "C")
    c_call = _timed_call_on_daemon(harness, c_agent, "C-TASK", c_gate)
    assert c_call.wait(BOUND_S), "C's caller was still waiting at the bound"
    assert c_call.error is None, c_call.error
    assert c_call.result is True, "C's TimeoutError came only after its work was released"
    assert abandonment is not None, f"{ABANDONMENT_MODULE} does not exist"
    record = getattr(abandonment, SWEEPER)
    assert record is not None and record is not old_sweeper and record.is_alive()
    assert c_agent.execute_task(make_task("LATER-TASK", c_agent)) == "result-of-LATER-TASK"
