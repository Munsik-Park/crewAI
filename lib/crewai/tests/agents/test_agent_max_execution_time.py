"""Agent.max_execution_time: the error at the deadline, a later call on the
same agent after a timeout (sync and async entries), and the timed-out work's
tool uses held to its own call's ``max_usage_count``.

Offline: a scripted model and plain tools. A tool that outlasts the limit
waits on an event the test releases, and every test waits for the work it
started to end before it returns.
"""

from __future__ import annotations

from collections.abc import Callable
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

from crewai import Agent, Task
from crewai.events.event_bus import crewai_event_bus
from crewai.events.event_context import _event_id_stack, get_last_event_id
from crewai.events.types.agent_events import (
    AgentExecutionCompletedEvent,
    AgentExecutionStartedEvent,
)
from crewai.events.types.tool_usage_events import ToolUsageFinishedEvent
from crewai.llms.base_llm import BaseLLM
from crewai.tools import BaseTool
import pytest


LIMIT = 1
HOLD = 6.0  # how long a blocking tool waits at most for its release


def _final(answer: str) -> str:
    return f"Thought: I now can give a great answer\nFinal Answer: {answer}"


def _action(tool: str) -> str:
    return f"Thought: I should use the tool\nAction: {tool}\nAction Input: {{}}"


class ScriptedLLM(BaseLLM):
    """Replies from a script per task; the task is the one named first in the
    request (`<NAME> do it`)."""

    def __init__(self, script: dict[str, list[Any]]) -> None:
        super().__init__(model="scripted")
        object.__setattr__(self, "_script", script)
        object.__setattr__(self, "_counts", {})
        object.__setattr__(self, "_lock", threading.Lock())

    def call(  # type: ignore[override]
        self,
        messages: Any,
        tools: Any = None,
        callbacks: Any = None,
        available_functions: Any = None,
        from_task: Any = None,
        from_agent: Any = None,
        response_model: Any = None,
    ) -> Any:
        text = (
            messages
            if isinstance(messages, str)
            else "\n".join(str(m.get("content")) for m in messages)
        )
        name = min(
            (n for n in self._script if f"{n} do it" in text),
            key=lambda n: text.index(f"{n} do it"),
        )
        with self._lock:
            count = self._counts[name] = self._counts.get(name, 0) + 1
        steps = self._script[name]
        step = steps[min(count, len(steps)) - 1]
        return step() if callable(step) else step

    def calls_for(self, name: str) -> int:
        with self._lock:
            return self._counts.get(name, 0)

    def supports_function_calling(self) -> bool:
        return False

    def get_context_window_size(self) -> int:
        return 100_000


class NativeScriptedLLM(ScriptedLLM):
    """The same, with native tool calls: a step may be a list of tool calls."""

    def supports_function_calling(self) -> bool:
        return True


def _tool_call(name: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=f"call_{name}_{time.monotonic_ns()}",
        type="function",
        function=SimpleNamespace(name=name, arguments="{}"),
    )


class CountedTool(BaseTool):
    """Returns at once; counts its runs."""

    name: str = "counted_tool"
    description: str = "Returns at once."
    ran: int = 0

    def _run(self) -> str:
        self.ran += 1
        return "COUNTED"


class BlockingTool(BaseTool):
    """Waits for `release` (at most HOLD seconds), then returns a result that
    names its run: SLOW-RESULT-<n>."""

    name: str = "slow_tool"
    description: str = "Waits for its release, then returns."
    release: Any = None
    runs: Any = None

    def _run(self) -> str:
        n = self.runs.start()
        self.release.wait(HOLD)
        self.runs.end()
        return f"SLOW-RESULT-{n}"


class Runs:
    """Counts a tool's runs and lets a test wait for them to end."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self.started = 0
        self.ended = 0
        self.first_end: float | None = None

    def start(self) -> int:
        with self._cond:
            self.started += 1
            return self.started

    def end(self) -> None:
        with self._cond:
            self.ended += 1
            if self.first_end is None:
                self.first_end = time.monotonic()
            self._cond.notify_all()

    def running(self) -> bool:
        with self._cond:
            return self.started > self.ended

    def wait_ended(self, count: int, timeout: float = HOLD + 4) -> bool:
        with self._cond:
            return self._cond.wait_for(lambda: self.ended >= count, timeout)


def _agent(llm: BaseLLM, tools: list[BaseTool]) -> Agent:
    return Agent(
        role="r",
        goal="g",
        backstory="b",
        llm=llm,
        tools=tools,
        max_execution_time=LIMIT,
        cache=False,
        verbose=False,
    )


def _task(agent: Agent, name: str) -> Task:
    return Task(description=f"{name} do it", expected_output="x", agent=agent)


def _finished_events() -> tuple[list[ToolUsageFinishedEvent], threading.Lock]:
    events: list[ToolUsageFinishedEvent] = []
    lock = threading.Lock()

    @crewai_event_bus.on(ToolUsageFinishedEvent)
    def _record(source: Any, event: ToolUsageFinishedEvent) -> None:
        with lock:
            events.append(event)

    return events, lock


def _settle(release: threading.Event, runs: Runs) -> None:
    """End what the test started: release the tool, wait for its runs, then
    give the work's last step time to record its result and events."""
    release.set()
    runs.wait_ended(runs.started)
    time.sleep(0.5)
    crewai_event_bus.flush()


def test_execute_task_raises_timeout_at_deadline_while_tool_blocks() -> None:
    release, runs = threading.Event(), Runs()
    tool = BlockingTool(release=release, runs=runs)
    llm = ScriptedLLM({"ATASK": [_action("slow_tool"), _final("answer-A")]})
    agent = _agent(llm, [tool])
    try:
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            agent.execute_task(_task(agent, "ATASK"))
        took = time.monotonic() - start

        assert took < LIMIT + 1.5, f"TimeoutError came after {took:.2f}s"
        assert runs.running(), "the error should not wait for the blocked tool"
    finally:
        _settle(release, runs)


def _later_call_script(
    release: threading.Event, runs: Runs
) -> dict[str, list[str | Callable[[], str]]]:
    def b_first() -> str:
        # A's tool returns during B's run; then B uses the same tool with the
        # same arguments.
        release.set()
        runs.wait_ended(1)
        time.sleep(0.5)
        return _action("slow_tool")

    return {
        "ATASK": [_action("slow_tool"), _final("answer-A")],
        "BTASK": [b_first, _final("answer-B")],
    }


def test_later_execute_task_on_same_agent_is_not_broken_by_timed_out_work() -> None:
    release, runs = threading.Event(), Runs()
    tool = BlockingTool(release=release, runs=runs, result_as_answer=True)
    llm = ScriptedLLM(_later_call_script(release, runs))
    agent = _agent(llm, [tool])
    events, lock = _finished_events()
    try:
        with pytest.raises(TimeoutError):
            agent.execute_task(_task(agent, "ATASK"))
        a_error_at = time.monotonic()
        assert runs.running(), "A's tool should still block when B starts"
        # Only A's use has result_as_answer; B's tools are built from the flag now.
        tool.result_as_answer = False
        retries_before = agent._times_executed
        b_start = time.monotonic()

        result = agent.execute_task(_task(agent, "BTASK"))

        _settle(release, runs)
        assert runs.first_end is not None and runs.first_end > b_start
        assert result == "answer-B"
        assert agent._times_executed == retries_before
        assert runs.started == 2, "B's use of the tool with A's arguments should run"
        with lock:
            late = [e for e in events if e.output and "SLOW-RESULT-1" in str(e.output)]
        assert late, "A's work should emit its tool's event after the error"
        assert all(e.task_name == "ATASK do it" for e in late)
        assert a_error_at < runs.first_end
    finally:
        _settle(release, runs)


@pytest.mark.asyncio
async def test_later_aexecute_task_on_same_agent_is_not_broken_by_timed_out_work() -> (
    None
):
    release, runs = threading.Event(), Runs()
    tool = BlockingTool(release=release, runs=runs, result_as_answer=True)
    llm = ScriptedLLM(_later_call_script(release, runs))
    agent = _agent(llm, [tool])
    events, lock = _finished_events()
    try:
        with pytest.raises(TimeoutError):
            await agent.aexecute_task(_task(agent, "ATASK"))
        assert runs.running(), "A's tool should still block when B starts"
        tool.result_as_answer = False
        retries_before = agent._times_executed
        b_start = time.monotonic()

        result = await agent.aexecute_task(_task(agent, "BTASK"))
        b_messages = "\n".join(str(m.get("content")) for m in agent.last_messages)

        _settle(release, runs)
        assert runs.first_end is not None and runs.first_end > b_start
        assert result == "answer-B"
        assert agent._times_executed == retries_before
        assert runs.started == 2, "B's use of the tool with A's arguments should run"
        assert b_messages
        assert "ATASK do it" not in b_messages
        assert "SLOW-RESULT-1" not in b_messages
        with lock:
            late = [e for e in events if e.output and "SLOW-RESULT-1" in str(e.output)]
        assert all(e.task_name == "ATASK do it" for e in late)
    finally:
        _settle(release, runs)


@pytest.mark.asyncio
async def test_caller_event_linkage_after_successful_aexecute_task_with_limit() -> None:
    started: list[AgentExecutionStartedEvent] = []
    completed: list[AgentExecutionCompletedEvent] = []

    @crewai_event_bus.on(AgentExecutionStartedEvent)
    def _on_start(source: Any, event: AgentExecutionStartedEvent) -> None:
        started.append(event)

    @crewai_event_bus.on(AgentExecutionCompletedEvent)
    def _on_done(source: Any, event: AgentExecutionCompletedEvent) -> None:
        completed.append(event)

    llm = ScriptedLLM({"ATASK": [_final("answer-A")]})
    agent = _agent(llm, [])

    result = await agent.aexecute_task(_task(agent, "ATASK"))
    last_id = get_last_event_id()
    stack = _event_id_stack.get()
    crewai_event_bus.flush()

    assert result == "answer-A"
    assert len(started) == 1 and len(completed) == 1
    assert last_id == completed[0].event_id
    assert stack == ()
    if sys.version_info >= (3, 12):
        # wait_for awaits the run in the caller's task: the completion
        # follows the run's own last event.
        assert completed[0].previous_event_id != started[0].event_id
    else:
        # wait_for runs it in a task of its own, with a context of its own.
        assert completed[0].previous_event_id == started[0].event_id


@pytest.mark.parametrize(
    "used_before", [False, True], ids=["none-before", "one-before"]
)
def test_timed_out_work_tool_uses_stay_within_its_own_usage_limit(
    used_before: bool,
) -> None:
    """After A's TimeoutError its work goes on asking for a tool with
    ``max_usage_count=1`` (native tool calls): the tool runs once in A's call
    and its leftover work together, and a later call still gets its one use."""
    release, runs = threading.Event(), Runs()
    slow = BlockingTool(release=release, runs=runs)
    counted = CountedTool(max_usage_count=1)
    attempts = 2 if used_before else 3
    a_steps: list[Any] = [[_tool_call("counted_tool")]] if used_before else []
    a_steps += [[_tool_call("slow_tool")]]
    a_steps += [[_tool_call("counted_tool")] for _ in range(attempts)]
    a_steps += ["answer-A"]
    llm = NativeScriptedLLM(
        {"ATASK": a_steps, "BTASK": [[_tool_call("counted_tool")], "answer-B"]}
    )
    agent = _agent(llm, [slow, counted])
    try:
        with pytest.raises(TimeoutError):
            agent.execute_task(_task(agent, "ATASK"))
        assert counted.ran == (1 if used_before else 0)

        release.set()
        deadline = time.monotonic() + HOLD
        while llm.calls_for("ATASK") < len(a_steps) and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.5)  # the last step records its result
        assert llm.calls_for("ATASK") == len(a_steps), "A's work did not finish"
        assert counted.ran == 1, f"the tool ran {counted.ran} times for A's call"

        agent.max_execution_time = 10
        assert agent.execute_task(_task(agent, "BTASK")) == "answer-B"
        assert counted.ran == 2, "a later call should still get its own use"
    finally:
        _settle(release, runs)
