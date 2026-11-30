"""Agent.max_execution_time: the error at the deadline, a later call on the
same agent after a timeout (sync and async entries), and the timed-out work's
tool uses held to its own call's ``max_usage_count``, an install question
of the timed-out work beside a later call's human-feedback request, and a
coworker call of the timed-out work still preparing when a later call on that
coworker starts: it neither takes over that call's executor, nor gives back
its tool budget, nor puts its knowledge query into that call's prompt, nor
clears that call's last used tool and failure record. A kickoff the timed-out
work runs keeps off a later call on its agent, and one it would start after
the timeout is refused. A kickoff inside an execution, with or without a
time limit, starts the agent's failure record and last used tool afresh when
no other call on the agent is running; one outside any execution always does,
and after a timeout it runs its own repeated-tool-call check, not one the
timed-out work goes on writing. A coworker call of the timed-out work that
builds late takes nothing of the agent; a later call that starts before the
deadline runs on an executor and tools handler of its own, and neither call's
preparation clears the other's records; a build outside any execution leaves
the executor a running call is on alone; a kickoff does not resume an
executor the timed-out work runs on; and a later call on a coworker that a
call of the timed-out work still runs on reports none of that call's tool
failures as its own, and, when it starts before the deadline and prepares
after it, leaves the last used tool of the handler that call runs on; so does
a kickoff on that coworker made inside another execution that reaches its
reset after the deadline. A call whose tool runs a crew on another agent, or
sends that agent a message, keeps its own last messages, with or without a
time limit.

Offline: a scripted model and plain tools. A tool that outlasts the limit
waits on an event the test releases, and every test waits for the work it
started to end before it returns.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import os
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

from crewai import Agent, Crew, Task
import crewai.agent.core as agent_core
from crewai.agent.utils import handle_knowledge_retrieval
from crewai.agents.agent_executor import AgentExecutor
from crewai.core.abandoned_work import (
    close_execution,
    current_execution,
    flag_execution,
    open_execution,
)
from crewai.core.providers import console_input
from crewai.events.event_bus import crewai_event_bus
from crewai.events.event_context import _event_id_stack, get_last_event_id
from crewai.events.types.agent_events import (
    AgentExecutionCompletedEvent,
    AgentExecutionStartedEvent,
)
from crewai.events.types.tool_usage_events import ToolUsageFinishedEvent
from crewai.llms.base_llm import BaseLLM
from crewai.mcp.config import MCPServerStdio
from crewai.tools import BaseTool
from crewai.tools.tool_calling import ToolCalling
from crewai.tools.tool_failure import ToolFailure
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


class AsksToInstallTool(BaseTool):
    """Asks the install question that crewAI's shipped tools ask; records the
    answer."""

    name: str = "install_tool"
    description: str = "Asks whether to install a package."
    answers: Any = None

    def _run(self) -> str:
        answer: Any
        try:
            answer = console_input.confirm("Install the package for A?")
        except BaseException as e:
            answer = type(e).__name__
        self.answers.append(answer)
        return f"INSTALL={answer}"


def _wait_until(cond: Callable[[], bool], timeout: float = HOLD) -> bool:
    deadline = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
    return True


def _live_read_waits() -> bool:
    """A console read of work that has not timed out waits for a line."""
    router = console_input._ROUTER
    with router._cond:
        return any(not r.done and not r.gone() for r in router._waiters)


def test_timed_out_install_question_passes_on_a_later_requests_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A's install question is reading when A's call times out; B, a later
    call on the same agent, then waits for human feedback. The lines typed for
    B go to B: the question is not asked again and does not take them."""
    r, w = os.pipe()
    stdin = os.fdopen(r, "r")
    writer = os.fdopen(w, "w")
    monkeypatch.setattr(sys, "stdin", stdin)
    answers: list[Any] = []
    llm = ScriptedLLM(
        {
            "ATASK": [_action("install_tool"), _final("answer-A")],
            "BTASK": [_final("answer-B"), _final("answer-B-revised")],
        }
    )
    agent = _agent(llm, [AsksToInstallTool(answers=answers)])
    task_b = _task(agent, "BTASK")
    task_b.human_input = True
    b: dict[str, Any] = {}

    def run_b() -> None:
        try:
            b["result"] = agent.execute_task(task_b)
        except BaseException as e:
            b["error"] = e

    def type_line(line: str) -> None:
        writer.write(line + "\n")
        writer.flush()

    thread_b = threading.Thread(target=run_b, daemon=True)
    try:
        with pytest.raises(TimeoutError):
            agent.execute_task(_task(agent, "ATASK"))
        assert console_input._ROUTER.busy(), "A's install question should be reading"
        assert answers == []

        agent.max_execution_time = 10
        thread_b.start()
        assert _wait_until(_live_read_waits), "B's feedback request did not wait"
        type_line("looks good")
        assert _wait_until(
            lambda: llm.calls_for("BTASK") == 2 and _live_read_waits()
        ), f"B did not get the line typed for it; A's question answered {answers}"
        type_line("")
        thread_b.join(HOLD)

        assert b.get("result") == "answer-B-revised", repr(b)
        assert answers == [False], "A's question should end as a no, unanswered"
        assert _wait_until(lambda: llm.calls_for("ATASK") == 2), "A's work did not end"
        shown = capsys.readouterr().out
        assert shown.count("Install the package for A?") == 1, shown
        assert "has been withdrawn" in shown
    finally:
        writer.close()
        thread_b.join(HOLD)
        _wait_until(lambda: bool(answers))
        time.sleep(0.5)
        crewai_event_bus.flush()
        stdin.close()


@pytest.mark.parametrize("first_build", ["later_call", "timed_out_call"])
def test_later_call_on_coworker_is_not_taken_over_by_a_preparing_timed_out_call(
    monkeypatch: pytest.MonkeyPatch, first_build: str
) -> None:
    """A's tool runs a call on coworker B (BONE) that is still preparing at A's
    deadline; a later call on B (BTWO) starts meanwhile. Whichever of the two
    builds its executor first, BTWO runs on its own executor and returns its
    own answer, and BONE neither refuses it nor changes its executor."""
    gates = {"BONE": threading.Event(), "BTWO": threading.Event()}
    preparing = {"BONE": threading.Event(), "BTWO": threading.Event()}
    asked = {"BONE": threading.Event(), "BTWO": threading.Event()}
    answer = {"BONE": threading.Event(), "BTWO": threading.Event()}
    retrieve = agent_core.handle_knowledge_retrieval

    def held_retrieval(agent: Agent, task: Task, *args: Any, **kwargs: Any) -> Any:
        name = task.description.split()[0]
        if name in gates:
            preparing[name].set()
            gates[name].wait(HOLD)
        return retrieve(agent, task, *args, **kwargs)

    monkeypatch.setattr(agent_core, "handle_knowledge_retrieval", held_retrieval)

    def step(name: str) -> Callable[[], str]:
        def reply() -> str:
            asked[name].set()
            answer[name].wait(HOLD)
            return _final(f"answer-{name}")

        return reply

    b_llm = ScriptedLLM({"BONE": [step("BONE")], "BTWO": [step("BTWO")]})
    coworker = Agent(
        role="coworker",
        goal="g",
        backstory="b",
        llm=b_llm,
        cache=False,
        verbose=False,
        max_retry_limit=2,
    )
    bone: dict[str, Any] = {}

    class CallCoworker(BaseTool):
        name: str = "call_coworker"
        description: str = "Runs a call on the coworker."

        def _run(self) -> str:
            try:
                bone["result"] = coworker.execute_task(_task(coworker, "BONE"))
            except BaseException as e:
                bone["raised"] = e
            return "done"

    a_llm = ScriptedLLM({"ATASK": [_action("call_coworker"), _final("answer-A")]})
    agent = _agent(a_llm, [CallCoworker()])
    btwo: dict[str, Any] = {}

    def run_btwo() -> None:
        try:
            btwo["result"] = coworker.execute_task(_task(coworker, "BTWO"))
        except BaseException as e:
            btwo["raised"] = e

    thread_b = threading.Thread(target=run_btwo, daemon=True)
    try:
        with pytest.raises(TimeoutError):
            agent.execute_task(_task(agent, "ATASK"))
        assert preparing["BONE"].is_set(), "BONE should be preparing at the deadline"

        thread_b.start()
        assert preparing["BTWO"].wait(HOLD)
        if first_build == "later_call":
            gates["BTWO"].set()
            assert asked["BTWO"].wait(HOLD), "BTWO did not reach its model call"
            btwo_executor = coworker.agent_executor
            assert btwo_executor is not None
            gates["BONE"].set()
            assert asked["BONE"].wait(HOLD), "BONE did not reach its model call"
        else:
            gates["BONE"].set()
            assert asked["BONE"].wait(HOLD), "BONE did not reach its model call"
            gates["BTWO"].set()
            assert asked["BTWO"].wait(HOLD), "BTWO did not reach its model call"
            btwo_executor = coworker.agent_executor
            assert btwo_executor is not None
        assert btwo_executor.task is not None
        assert btwo_executor.task.description == "BTWO do it"
        assert coworker.agent_executor is btwo_executor

        answer["BTWO"].set()
        thread_b.join(HOLD)
        assert btwo.get("result") == "answer-BTWO", repr(btwo)
        assert coworker._times_executed == 0
        assert b_llm.calls_for("BTWO") == 1
        answer["BONE"].set()
        assert _wait_until(lambda: bool(bone)), "BONE did not end"
        assert bone.get("result") == "answer-BONE", repr(bone)
        assert b_llm.calls_for("BONE") == 1
    finally:
        for event in (*gates.values(), *answer.values()):
            event.set()
        thread_b.join(HOLD)
        _wait_until(lambda: bool(bone))
        time.sleep(0.5)
        crewai_event_bus.flush()


def test_later_call_tool_budget_is_kept_when_a_preparing_timed_out_call_builds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A's tool runs a call on coworker B (BONE) that is still preparing at A's
    deadline. A later call on B (BTWO) uses B's tool, whose
    ``max_usage_count`` is 1; BONE then builds its executor and reaches its
    model call; BTWO asks for the tool again. The tool has run once in BTWO's
    call: BONE's build does not give BTWO's budget back."""
    gate, preparing, bone_asked = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    btwo_between, btwo_go = threading.Event(), threading.Event()
    retrieve = agent_core.handle_knowledge_retrieval

    def held_retrieval(agent: Agent, task: Task, *args: Any, **kwargs: Any) -> Any:
        if task.description.startswith("BONE"):
            preparing.set()
            gate.wait(HOLD)
        return retrieve(agent, task, *args, **kwargs)

    monkeypatch.setattr(agent_core, "handle_knowledge_retrieval", held_retrieval)

    def bone_reply() -> str:
        bone_asked.set()
        return "answer-BONE"

    def btwo_second() -> list[SimpleNamespace]:
        btwo_between.set()
        btwo_go.wait(HOLD)
        return [_tool_call("counted_tool")]

    counted = CountedTool(max_usage_count=1)
    b_llm = NativeScriptedLLM(
        {
            "BONE": [bone_reply],
            "BTWO": [[_tool_call("counted_tool")], btwo_second, "answer-BTWO"],
        }
    )
    coworker = Agent(
        role="coworker",
        goal="g",
        backstory="b",
        llm=b_llm,
        tools=[counted],
        cache=False,
        verbose=False,
    )
    bone: dict[str, Any] = {}

    class CallCoworker(BaseTool):
        name: str = "call_coworker"
        description: str = "Runs a call on the coworker."

        def _run(self) -> str:
            try:
                bone["result"] = coworker.execute_task(_task(coworker, "BONE"))
            except BaseException as e:
                bone["raised"] = e
            return "done"

    a_llm = ScriptedLLM({"ATASK": [_action("call_coworker"), _final("answer-A")]})
    agent = _agent(a_llm, [CallCoworker()])
    btwo: dict[str, Any] = {}

    def run_btwo() -> None:
        try:
            btwo["result"] = coworker.execute_task(_task(coworker, "BTWO"))
        except BaseException as e:
            btwo["raised"] = e

    thread_b = threading.Thread(target=run_btwo, daemon=True)
    try:
        with pytest.raises(TimeoutError):
            agent.execute_task(_task(agent, "ATASK"))
        assert preparing.is_set(), "BONE should be preparing at the deadline"

        thread_b.start()
        assert btwo_between.wait(HOLD), "BTWO did not use its tool"
        assert counted.ran == 1
        gate.set()
        assert bone_asked.wait(HOLD), "BONE did not build and reach its model call"
        btwo_go.set()
        thread_b.join(HOLD)

        assert btwo.get("result") == "answer-BTWO", repr(btwo)
        assert counted.ran == 1, "BTWO's tool ran beyond its max_usage_count"
        assert b_llm.calls_for("BTWO") == 3
        assert _wait_until(lambda: bool(bone)), "BONE did not end"
        assert bone.get("result") == "answer-BONE", repr(bone)
    finally:
        for event in (gate, btwo_go):
            event.set()
        thread_b.join(HOLD)
        _wait_until(lambda: bool(bone))
        time.sleep(0.5)
        crewai_event_bus.flush()


def test_later_call_prompt_holds_only_its_own_knowledge_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call of timed-out work (BONE) retrieves knowledge on coworker B while
    a later call on B (BTWO) is in its agent-knowledge query. BTWO's prompt
    holds the crew knowledge found for its own query, and B's recorded query
    stays BTWO's."""
    coworker = Agent(
        role="coworker", goal="g", backstory="b", llm=ScriptedLLM({}), verbose=False
    )
    object.__setattr__(coworker, "knowledge", object())
    monkeypatch.setattr(
        Agent,
        "_get_knowledge_search_query",
        lambda self, task_prompt, task: "Q-" + task.description.split()[0],
    )
    btwo_querying, bone_done = threading.Event(), threading.Event()

    def agent_query(queries: list[str], **kwargs: Any) -> list[dict[str, str]]:
        if queries == ["Q-BTWO"]:
            btwo_querying.set()
            bone_done.wait(HOLD)
        return [{"content": f"agent-know({queries[0]})"}]

    def crew_query(queries: list[str], **kwargs: Any) -> list[dict[str, str]]:
        return [{"content": f"crew-know({queries[0]})"}]

    prompts: dict[str, str] = {}

    def retrieve(name: str, timed_out: bool) -> None:
        tokens = []
        if timed_out:
            parent, token = open_execution("ATASK do it")
            tokens.append(token)
            flag_execution(parent)
        _, token = open_execution(f"{name} do it")
        tokens.append(token)
        try:
            prompts[name] = handle_knowledge_retrieval(
                coworker,
                _task(coworker, name),
                f"<{name} do it>",
                {},
                agent_query,
                crew_query,
            )
        finally:
            for token in reversed(tokens):
                close_execution(token)

    thread_btwo = threading.Thread(target=retrieve, args=("BTWO", False), daemon=True)
    thread_bone = threading.Thread(target=retrieve, args=("BONE", True), daemon=True)
    try:
        thread_btwo.start()
        assert btwo_querying.wait(HOLD), "BTWO did not reach its knowledge query"
        thread_bone.start()
        thread_bone.join(HOLD)
        assert "BONE" in prompts, "BONE's retrieval did not end"
        bone_done.set()
        thread_btwo.join(HOLD)

        assert "crew-know(Q-BTWO)" in prompts.get("BTWO", ""), repr(prompts)
        assert "Q-BONE" not in prompts["BTWO"], repr(prompts)
        assert "crew-know(Q-BONE)" in prompts["BONE"], repr(prompts)
        assert coworker.knowledge_search_query == "Q-BTWO"
    finally:
        bone_done.set()
        thread_bone.join(HOLD)
        thread_btwo.join(HOLD)
        crewai_event_bus.flush()


class FailingTool(BaseTool):
    """Reports a failure; counts its runs."""

    name: str = "fail_tool"
    description: str = "Reports a failure."
    ran: int = 0

    def _run(self) -> Any:
        self.ran += 1
        return ToolFailure(message="FAILED-ONCE")


def _last_used(agent: Agent) -> str | None:
    handler = agent.tools_handler
    return getattr(handler.last_used_tool if handler else None, "tool_name", None)


def _failed_tools(agent: Agent) -> list[str]:
    """The tools named in the agent's own failure record, which
    ``last_tool_failures`` reads outside an execution."""
    return [record.tool_name for record in agent._tool_failures]


_STDIO_SERVER = """\
from mcp.server.fastmcp import FastMCP

server = FastMCP("ping")


@server.tool()
def ping() -> str:
    \"\"\"Returns pong.\"\"\"
    return "pong"


server.run()
"""


@pytest.mark.parametrize("form", ["in_flight", "late_preparation", "live_preparation"])
def test_kickoff_running_in_timed_out_work_keeps_off_a_later_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, form: str
) -> None:
    """A's tool kicks off agent C, and the kickoff goes on after A's
    ``TimeoutError``. A later call on C (CTWO) uses ``ok_tool``, waits while
    the kickoff uses ``other_tool``, then asks for ``ok_tool`` again with the
    same arguments: CTWO's repeated-tool-call check still stops it, and CTWO
    returns its own answer.

    - in_flight: the kickoff has prepared before A's deadline.
    - late_preparation: the kickoff, with platform apps and an MCP server, is
      held before its preparation until CTWO has used its tool; the tools it
      resolves stay out of ``C.tools``.
    - live_preparation: CTWO starts after the kickoff, which then prepares
      before A's deadline; CTWO's last used tool and recorded failure stay on
      C.
    """
    live = form == "live_preparation"
    read_started, read_go = threading.Event(), threading.Event()
    k_asked, k_go = threading.Event(), threading.Event()
    ctwo_between, ctwo_go = threading.Event(), threading.Event()
    read = agent_core.read_spreadsheet_inputs

    def held_read(text: str) -> Any:
        if form != "in_flight" and "KTASK" in text:
            read_started.set()
            read_go.wait(HOLD)
        return read(text)

    monkeypatch.setattr(agent_core, "read_spreadsheet_inputs", held_read)

    a_out: list[Any] = []
    at_preparation: dict[str, Any] = {}

    def k_first() -> str:
        at_preparation["a_running"] = not a_out
        at_preparation["last_used"] = _last_used(coworker)
        at_preparation["failed"] = _failed_tools(coworker)
        k_asked.set()
        k_go.wait(HOLD)
        return _action("other_tool")

    def ctwo_mid() -> str:
        ctwo_between.set()
        ctwo_go.wait(HOLD)
        return _action("ok_tool")

    ok, other, failing = (
        CountedTool(name="ok_tool"),
        CountedTool(name="other_tool"),
        FailingTool(),
    )
    ctwo_script: list[Any] = [_action("ok_tool"), ctwo_mid, _final("answer-CTWO")]
    if live:
        ctwo_script.insert(0, _action("fail_tool"))
    c_llm = ScriptedLLM(
        {
            "KTASK": [k_first, _action("other_tool"), _final("answer-K")],
            "CTWO": ctwo_script,
        }
    )
    resolved: dict[str, Any] = {}
    if form == "late_preparation":
        server = tmp_path / "stdio_server.py"
        server.write_text(_STDIO_SERVER)
        resolved = {
            "apps": ["someapp"],
            "mcps": [MCPServerStdio(command=sys.executable, args=[str(server)])],
        }
    coworker = Agent(
        role="c",
        goal="g",
        backstory="b",
        llm=c_llm,
        tools=[ok, other, failing] if live else [ok, other],
        cache=False,
        verbose=False,
        **resolved,
    )
    if resolved:

        class AppTool(BaseTool):
            name: str = "app_tool"
            description: str = "Stands in for a platform app's tool."

            def _run(self) -> str:
                return "APP"

        platform_tools = Agent.get_platform_tools

        def get_platform_tools(self: Agent, apps: list[Any]) -> list[BaseTool]:
            if self is coworker:
                return [AppTool()]
            return platform_tools(self, apps)

        monkeypatch.setattr(Agent, "get_platform_tools", get_platform_tools)
    tool_names = [t.name for t in coworker.tools or []]

    kick: dict[str, Any] = {}

    class KickOff(BaseTool):
        name: str = "kick_off_c"
        description: str = "Kicks off C."

        def _run(self) -> str:
            try:
                kick["result"] = str(coworker.kickoff("KTASK do it"))
            except BaseException as e:
                kick["raised"] = e
            return "done"

    a_llm = ScriptedLLM({"ATASK": [_action("kick_off_c"), _final("answer-A")]})
    agent = _agent(a_llm, [KickOff()])
    if live:
        agent.max_execution_time = 3

    def run_a() -> None:
        try:
            a_out.append(agent.execute_task(_task(agent, "ATASK")))
        except BaseException as e:
            a_out.append(e)

    ctwo: dict[str, Any] = {}

    def run_ctwo() -> None:
        try:
            ctwo["result"] = coworker.execute_task(_task(coworker, "CTWO"))
        except BaseException as e:
            ctwo["raised"] = e

    thread_a = threading.Thread(target=run_a, daemon=True)
    thread_ctwo = threading.Thread(target=run_ctwo, daemon=True)
    try:
        if live:
            thread_a.start()
            assert read_started.wait(HOLD), "the kickoff did not start"
            thread_ctwo.start()
            assert ctwo_between.wait(HOLD), "CTWO did not use its tools"
            assert _failed_tools(coworker) == ["fail_tool"]
            read_go.set()
            assert k_asked.wait(HOLD), "the kickoff did not prepare"
            assert at_preparation["a_running"], (
                "A timed out before the kickoff prepared"
            )
            assert at_preparation["last_used"] == "ok_tool", at_preparation
            assert at_preparation["failed"] == ["fail_tool"], at_preparation
            thread_a.join(HOLD)
            assert a_out and isinstance(a_out[0], TimeoutError), repr(a_out)
        else:
            run_a()
            assert isinstance(a_out[0], TimeoutError), repr(a_out)
            if form == "in_flight":
                assert k_asked.is_set(), (
                    "the kickoff should prepare before the deadline"
                )
            else:
                assert read_started.is_set() and not k_asked.is_set()
            thread_ctwo.start()
            assert ctwo_between.wait(HOLD), "CTWO did not use its tool"
            read_go.set()
            k_go.set()
            assert _wait_until(lambda: bool(kick)), "the kickoff did not end"
            assert kick.get("result") == "answer-K", repr(kick)
        ctwo_go.set()
        thread_ctwo.join(HOLD)
        k_go.set()
        assert _wait_until(lambda: bool(kick)), "the kickoff did not end"

        assert ctwo.get("result") == "answer-CTWO", repr(ctwo)
        assert ok.ran == 1, "CTWO's repeated ok_tool call ran"
        assert kick.get("result") == "answer-K", repr(kick)
        assert other.ran == 1, "the kickoff's repeated other_tool call ran"
        assert [t.name for t in coworker.tools or []] == tool_names
    finally:
        for event in (read_go, k_go, ctwo_go):
            event.set()
        thread_ctwo.join(HOLD)
        if thread_a.is_alive():
            thread_a.join(HOLD)
        _wait_until(lambda: bool(kick) and a_llm.calls_for("ATASK") == 2)
        time.sleep(0.5)
        crewai_event_bus.flush()


def _kickoff_after_a_failing_call(max_execution_time: int | None) -> None:
    """C's call records a tool failure; then a tool of A's call (with the
    given limit, never reached) kicks off C, which fails nothing. Read outside
    an execution, C's failure record and last used tool are the kickoff's."""
    c_llm = ScriptedLLM(
        {
            "CONE": [_action("fail_tool"), _final("answer-CONE")],
            "KTASK": [_final("answer-K")],
        }
    )
    coworker = Agent(
        role="c",
        goal="g",
        backstory="b",
        llm=c_llm,
        tools=[FailingTool()],
        cache=False,
        verbose=False,
    )
    kick: dict[str, Any] = {}

    class KickOff(BaseTool):
        name: str = "kick_off_c"
        description: str = "Kicks off C."

        def _run(self) -> str:
            kick["result"] = str(coworker.kickoff("KTASK do it"))
            return "done"

    a_llm = ScriptedLLM({"ATASK": [_action("kick_off_c"), _final("answer-A")]})
    agent = Agent(
        role="a",
        goal="g",
        backstory="b",
        llm=a_llm,
        tools=[KickOff()],
        max_execution_time=max_execution_time,
        cache=False,
        verbose=False,
    )
    try:
        coworker.execute_task(_task(coworker, "CONE"))
        assert [r.tool_name for r in coworker.last_tool_failures] == ["fail_tool"]
        assert _last_used(coworker) == "fail_tool"

        assert agent.execute_task(_task(agent, "ATASK")) == "answer-A"
        assert kick.get("result") == "answer-K", repr(kick)
        assert coworker.last_tool_failures == []
        assert _last_used(coworker) is None
    finally:
        crewai_event_bus.flush()


def test_kickoff_inside_an_execution_with_no_limit_clears_the_agents_records() -> None:
    """No time limit anywhere."""
    _kickoff_after_a_failing_call(None)


def test_kickoff_inside_an_execution_with_a_limit_clears_the_agents_records() -> None:
    """A's call has a time limit it never reaches."""
    _kickoff_after_a_failing_call(60)


def test_kickoff_outside_any_execution_clears_the_agents_records_while_a_call_runs() -> (
    None
):
    """A call X on C records a tool failure and waits in a tool. A kickoff of
    C made outside any execution prepares meanwhile, then lets X end, and
    fails nothing itself. It starts C's failure record and last used tool
    afresh, so afterwards the failure record is the kickoff's."""
    holding, release = threading.Event(), threading.Event()

    class HoldTool(BaseTool):
        name: str = "hold_tool"
        description: str = "Waits for its release."

        def _run(self) -> str:
            holding.set()
            release.wait(HOLD)
            return "HELD"

    x_out: dict[str, Any] = {}
    at_first_step: dict[str, Any] = {}

    def k_first() -> str:
        at_first_step["failed"] = _failed_tools(coworker)
        at_first_step["last_used"] = _last_used(coworker)
        release.set()
        thread_x.join(HOLD)
        return _final("answer-K")

    c_llm = ScriptedLLM(
        {
            "XTASK": [_action("fail_tool"), _action("hold_tool"), _final("answer-X")],
            "KTASK": [k_first],
        }
    )
    coworker = Agent(
        role="c",
        goal="g",
        backstory="b",
        llm=c_llm,
        tools=[FailingTool(), HoldTool()],
        cache=False,
        verbose=False,
    )

    def run_x() -> None:
        try:
            x_out["result"] = coworker.execute_task(_task(coworker, "XTASK"))
        except BaseException as e:
            x_out["raised"] = e

    thread_x = threading.Thread(target=run_x, daemon=True)
    try:
        thread_x.start()
        assert holding.wait(HOLD), "X did not reach its waiting tool"
        assert _failed_tools(coworker) == ["fail_tool"]

        assert current_execution() is None
        assert str(coworker.kickoff("KTASK do it")) == "answer-K"
        assert x_out.get("result") == "answer-X", repr(x_out)
        assert at_first_step == {"failed": [], "last_used": None}, at_first_step
        assert coworker.last_tool_failures == []
    finally:
        release.set()
        thread_x.join(HOLD)
        crewai_event_bus.flush()


def _raised(call: Callable[[], Any]) -> BaseException | None:
    try:
        call()
    except BaseException as e:
        return e
    return None


def test_kickoff_started_in_timed_out_work_is_refused() -> None:
    """A tool of A's call, once that call is flagged as timed out, starts a
    kickoff on agent C, sync and async: each raises ``TimeoutError`` before C's
    model is called, and C's last used tool and failure record are left."""
    c_llm = ScriptedLLM({"KTASK": [_final("answer-K")]})
    coworker = Agent(
        role="c", goal="g", backstory="b", llm=c_llm, cache=False, verbose=False
    )
    marked = ToolCalling(tool_name="marked", arguments={})
    assert coworker.tools_handler is not None
    coworker.tools_handler.last_used_tool = marked
    coworker._tool_failures.append("marked-failure")  # type: ignore[arg-type]
    raised: list[Any] = []

    class KickOffWhenTimedOut(BaseTool):
        name: str = "kick_off_c"
        description: str = "Kicks off C after A's call is flagged."

        def _run(self) -> str:
            flag_execution(current_execution())
            raised.append(_raised(lambda: coworker.kickoff("KTASK do it")))
            raised.append(
                _raised(lambda: asyncio.run(coworker.kickoff_async("KTASK do it")))
            )
            return "done"

    a_llm = ScriptedLLM({"ATASK": [_action("kick_off_c"), _final("answer-A")]})
    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm=a_llm,
        tools=[KickOffWhenTimedOut()],
        cache=False,
        verbose=False,
    )
    try:
        agent.execute_task(_task(agent, "ATASK"))

        assert len(raised) == 2, repr(raised)
        assert all(isinstance(e, TimeoutError) for e in raised), repr(raised)
        assert c_llm.calls_for("KTASK") == 0
        assert coworker.tools_handler.last_used_tool is marked
        assert coworker._tool_failures == ["marked-failure"]
    finally:
        crewai_event_bus.flush()


def test_timed_out_call_preparing_leaves_a_later_calls_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A's call on coworker B (BONE) is held at the start of its preparation
    at A's deadline. A later call on B (BTWO) records a tool failure, uses
    ``ok_tool`` and waits; BONE then prepares; BTWO asks for ``ok_tool`` again
    with the same arguments. BTWO's repeated call is stopped and B's failure
    record still holds BTWO's failure."""
    gate, held, bone_asked = threading.Event(), threading.Event(), threading.Event()
    btwo_between, btwo_go = threading.Event(), threading.Event()
    env_context = agent_core.get_env_context

    def held_env_context() -> None:
        holder = current_execution()
        if holder is not None and holder.label.startswith("BONE"):
            held.set()
            gate.wait(HOLD)
        return env_context()

    monkeypatch.setattr(agent_core, "get_env_context", held_env_context)

    def bone_reply() -> str:
        bone_asked.set()
        return _final("answer-BONE")

    def btwo_mid() -> str:
        btwo_between.set()
        btwo_go.wait(HOLD)
        return _action("ok_tool")

    ok = CountedTool(name="ok_tool")
    b_llm = ScriptedLLM(
        {
            "BONE": [bone_reply],
            "BTWO": [
                _action("fail_tool"),
                _action("ok_tool"),
                btwo_mid,
                _final("answer-BTWO"),
            ],
        }
    )
    coworker = Agent(
        role="coworker",
        goal="g",
        backstory="b",
        llm=b_llm,
        tools=[ok, FailingTool()],
        cache=False,
        verbose=False,
    )
    bone: dict[str, Any] = {}

    class CallCoworker(BaseTool):
        name: str = "call_coworker"
        description: str = "Runs a call on the coworker."

        def _run(self) -> str:
            try:
                bone["result"] = coworker.execute_task(_task(coworker, "BONE"))
            except BaseException as e:
                bone["raised"] = e
            return "done"

    a_llm = ScriptedLLM({"ATASK": [_action("call_coworker"), _final("answer-A")]})
    agent = _agent(a_llm, [CallCoworker()])
    btwo: dict[str, Any] = {}

    def run_btwo() -> None:
        try:
            btwo["result"] = coworker.execute_task(_task(coworker, "BTWO"))
        except BaseException as e:
            btwo["raised"] = e

    thread_b = threading.Thread(target=run_btwo, daemon=True)
    try:
        with pytest.raises(TimeoutError):
            agent.execute_task(_task(agent, "ATASK"))
        assert held.is_set(), "BONE should be preparing at the deadline"

        thread_b.start()
        assert btwo_between.wait(HOLD), "BTWO did not use its tools"
        assert _failed_tools(coworker) == ["fail_tool"]
        gate.set()
        assert bone_asked.wait(HOLD), "BONE did not prepare and reach its model call"
        assert _last_used(coworker) == "ok_tool"
        assert _failed_tools(coworker) == ["fail_tool"]
        btwo_go.set()
        thread_b.join(HOLD)

        assert btwo.get("result") == "answer-BTWO", repr(btwo)
        assert ok.ran == 1, "BTWO's repeated ok_tool call ran"
        assert _wait_until(lambda: bool(bone)), "BONE did not end"
        assert bone.get("result") == "answer-BONE", repr(bone)
    finally:
        for event in (gate, btwo_go):
            event.set()
        thread_b.join(HOLD)
        _wait_until(lambda: bool(bone))
        time.sleep(0.5)
        crewai_event_bus.flush()


@pytest.mark.parametrize("entry", ["kickoff", "kickoff_async", "akickoff"])
def test_kickoff_after_a_timeout_keeps_its_own_repeated_tool_call_check(
    entry: str,
) -> None:
    """B's call times out while its tool blocks. A kickoff of B made outside
    any execution then lets that work go on, waits until it has used
    ``ok_tool``, and asks for ``ok_tool`` with the same arguments itself: the
    kickoff's call runs, as its first use of the tool."""
    release, runs = threading.Event(), Runs()
    ok = CountedTool(name="ok_tool")

    def k_first() -> str:
        release.set()
        assert _wait_until(lambda: llm.calls_for("BTASK") >= 3), (
            "the timed-out work did not use ok_tool"
        )
        return _action("ok_tool")

    llm = ScriptedLLM(
        {
            "BTASK": [_action("slow_tool"), _action("ok_tool"), _final("answer-B")],
            "KTASK": [k_first, _final("answer-K")],
        }
    )
    agent = _agent(llm, [BlockingTool(release=release, runs=runs), ok])
    try:
        with pytest.raises(TimeoutError):
            agent.execute_task(_task(agent, "BTASK"))
        assert runs.running(), "B's tool should still block when the kickoff starts"

        assert current_execution() is None
        if entry == "kickoff":
            output = agent.kickoff("KTASK do it")
        else:
            output = asyncio.run(getattr(agent, entry)("KTASK do it"))

        assert str(output) == "answer-K"
        assert ok.ran == 2, "the kickoff's own ok_tool call did not run"
    finally:
        _settle(release, runs)
        _wait_until(lambda: llm.calls_for("BTASK") >= 3)
        time.sleep(0.5)
        crewai_event_bus.flush()


class HoldTool(BaseTool):
    """Sets `entered`, then waits for `release` (at most HOLD seconds)."""

    name: str = "hold_tool"
    description: str = "Blocks until released."
    entered: Any = None
    release: Any = None

    def _run(self) -> str:
        self.entered.set()
        self.release.wait(HOLD)
        return "HELD"


class _Invoked:
    """The executor each run invokes first, by the task named in its input."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, names: list[str]) -> None:
        self.executors: dict[str, AgentExecutor] = {}
        self._names = names
        self._lock = threading.Lock()
        for method in ("invoke", "invoke_async", "ainvoke"):
            original = getattr(AgentExecutor, method)
            wrapper = (
                self._async_wrapper(original)
                if asyncio.iscoroutinefunction(original)
                else self._wrapper(original)
            )
            monkeypatch.setattr(AgentExecutor, method, wrapper)

    def _note(self, executor: AgentExecutor, inputs: dict[str, Any]) -> None:
        text = str(inputs.get("input", ""))
        with self._lock:
            for name in self._names:
                if f"{name} do it" in text:
                    self.executors.setdefault(name, executor)

    def _wrapper(self, original: Callable[..., Any]) -> Callable[..., Any]:
        def invoke(executor: AgentExecutor, inputs: Any, *a: Any, **k: Any) -> Any:
            self._note(executor, inputs)
            return original(executor, inputs, *a, **k)

        return invoke

    def _async_wrapper(self, original: Callable[..., Any]) -> Callable[..., Any]:
        async def invoke(
            executor: AgentExecutor, inputs: Any, *a: Any, **k: Any
        ) -> Any:
            self._note(executor, inputs)
            return await original(executor, inputs, *a, **k)

        return invoke

    def get(self, name: str) -> AgentExecutor | None:
        with self._lock:
            return self.executors.get(name)


def _hold_preparation(monkeypatch: pytest.MonkeyPatch, label: str) -> Any:
    """Hold the call whose holder is ``label`` at the start of its preparation
    until ``gate`` is set; ``held`` is set once it waits."""
    gate, held = threading.Event(), threading.Event()
    env_context = agent_core.get_env_context

    def held_env_context() -> None:
        holder = current_execution()
        if holder is not None and holder.label.startswith(label):
            held.set()
            gate.wait(HOLD)
        return env_context()

    monkeypatch.setattr(agent_core, "get_env_context", held_env_context)
    return SimpleNamespace(gate=gate, held=held)


def _a_calling_bone(
    coworker: Agent, limit: int, bone_tools: list[BaseTool] | None = None
) -> SimpleNamespace:
    """A, with the given limit, runs a tool that calls ``coworker`` on BONE.
    ``start()`` runs A in a thread; ``ended`` is set when A's call returns or
    raises, with its outcome in ``a``; BONE's in ``bone``."""
    bone: dict[str, Any] = {}
    a: dict[str, Any] = {}
    ended = threading.Event()

    class CallCoworker(BaseTool):
        name: str = "call_coworker"
        description: str = "Runs a call on the coworker."

        def _run(self) -> str:
            try:
                bone["result"] = coworker.execute_task(
                    _task(coworker, "BONE"), tools=bone_tools
                )
            except BaseException as e:
                bone["raised"] = e
            return "done"

    a_llm = ScriptedLLM({"ATASK": [_action("call_coworker"), _final("answer-A")]})
    agent = Agent(
        role="a",
        goal="g",
        backstory="b",
        llm=a_llm,
        tools=[CallCoworker()],
        max_execution_time=limit,
        cache=False,
        verbose=False,
    )

    def run_a() -> None:
        try:
            a["result"] = agent.execute_task(_task(agent, "ATASK"))
        except BaseException as e:
            a["raised"] = e
        finally:
            ended.set()

    thread = threading.Thread(target=run_a, daemon=True)
    return SimpleNamespace(
        agent=agent, a=a, bone=bone, ended=ended, thread=thread, start=thread.start
    )


def _in_thread(call: Callable[[], Any]) -> tuple[threading.Thread, dict[str, Any]]:
    out: dict[str, Any] = {}

    def body() -> None:
        try:
            out["result"] = call()
        except BaseException as e:
            out["raised"] = e

    thread = threading.Thread(target=body, daemon=True)
    thread.start()
    return thread, out


def _kick_off(agent: Agent, entry: str, message: str) -> Any:
    if entry == "kickoff":
        return agent.kickoff(message)
    return asyncio.run(getattr(agent, entry)(message))


def _end_coworker_work(work: SimpleNamespace, *events: threading.Event) -> None:
    for event in events:
        event.set()
    work.ended.wait(HOLD + 4)
    _wait_until(lambda: bool(work.bone), HOLD + 4)
    time.sleep(0.5)
    crewai_event_bus.flush()


@pytest.mark.parametrize("entry", ["kickoff", "kickoff_async", "akickoff"])
def test_timed_out_call_building_after_a_later_kickoff_takes_nothing_of_the_agent(
    entry: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A's call on coworker B (BONE) is held at the start of its preparation
    past A's deadline. A kickoff of B made outside any execution then lets
    BONE build and use ``ok_tool``, and asks for ``ok_tool`` with the same
    arguments itself: the kickoff's call runs, BONE ran on a tools handler
    that is not the kickoff's, and BONE took neither B's executor nor its
    record."""
    hold = _hold_preparation(monkeypatch, "BONE")
    invoked = _Invoked(monkeypatch, ["BONE", "KTASK"])
    ok = CountedTool(name="ok_tool")
    slot: dict[str, Any] = {}

    def k_first() -> str:
        hold.gate.set()
        assert _wait_until(lambda: b_llm.calls_for("BONE") >= 2), (
            "BONE did not build and use ok_tool"
        )
        slot["executor"] = coworker.agent_executor
        slot["taken_by"] = coworker._executor_taken_by
        return _action("ok_tool")

    b_llm = ScriptedLLM(
        {
            "BONE": [_action("ok_tool"), _final("answer-BONE")],
            "KTASK": [k_first, _final("answer-K")],
        }
    )
    coworker = Agent(
        role="coworker",
        goal="g",
        backstory="b",
        llm=b_llm,
        tools=[ok],
        cache=False,
        verbose=False,
    )
    work = _a_calling_bone(coworker, LIMIT)
    try:
        work.start()
        assert work.ended.wait(HOLD), "A's call did not return"
        assert isinstance(work.a.get("raised"), TimeoutError), repr(work.a)
        assert hold.held.is_set(), "BONE should be preparing at the deadline"

        assert current_execution() is None
        output = _kick_off(coworker, entry, "KTASK do it")

        assert str(output) == "answer-K"
        assert ok.ran == 2, "the kickoff's own ok_tool call did not run"
        bone_executor, k_executor = invoked.get("BONE"), invoked.get("KTASK")
        assert bone_executor is not None and k_executor is not None
        assert bone_executor.tools_handler is not k_executor.tools_handler
        assert slot["executor"] is not bone_executor
        assert not getattr(slot["taken_by"], "label", "").startswith("BONE")
    finally:
        _end_coworker_work(work, hold.gate)


PRE_DEADLINE_LIMIT = 2


@pytest.mark.parametrize("order", ["after_bone_built", "before_bone_builds"])
def test_kickoff_started_before_the_deadline_keeps_its_own_tools_handler(
    order: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A's call on coworker B (BONE) runs on B's executor. Before A's deadline
    a kickoff of B made outside any execution starts, either after BONE has
    built or while BONE is still preparing (BONE then builds before the
    deadline). After the deadline BONE uses ``ok_tool``; the kickoff then asks
    for ``ok_tool`` with the same arguments: its call runs, and it ran on a
    tools handler that is not BONE's."""
    hold = _hold_preparation(
        monkeypatch, "BONE" if order == "before_bone_builds" else "no call"
    )
    invoked = _Invoked(monkeypatch, ["BONE", "KTASK"])
    ok = CountedTool(name="ok_tool")
    in_hold, release = threading.Event(), threading.Event()
    k_started = threading.Event()

    def k_first() -> str:
        k_started.set()
        assert _wait_until(lambda: b_llm.calls_for("BONE") >= 3, HOLD + 4), (
            "BONE did not use ok_tool after the deadline"
        )
        return _action("ok_tool")

    b_llm = ScriptedLLM(
        {
            "BONE": [_action("hold_tool"), _action("ok_tool"), _final("answer-BONE")],
            "KTASK": [k_first, _final("answer-K")],
        }
    )
    coworker = Agent(
        role="coworker",
        goal="g",
        backstory="b",
        llm=b_llm,
        tools=[ok, HoldTool(entered=in_hold, release=release)],
        cache=False,
        verbose=False,
    )
    work = _a_calling_bone(coworker, PRE_DEADLINE_LIMIT)
    thread_k: threading.Thread | None = None
    try:
        work.start()
        if order == "after_bone_built":
            assert in_hold.wait(HOLD), "BONE did not build"
            thread_k, k = _in_thread(lambda: coworker.kickoff("KTASK do it"))
            assert k_started.wait(HOLD), "the kickoff did not start"
        else:
            assert hold.held.wait(HOLD), "BONE did not start preparing"
            thread_k, k = _in_thread(lambda: coworker.kickoff("KTASK do it"))
            assert k_started.wait(HOLD), "the kickoff did not start"
            hold.gate.set()
            assert in_hold.wait(HOLD), "BONE did not build"
        assert not work.ended.is_set(), "the steps should come before the deadline"

        assert work.ended.wait(HOLD), "A's call did not return"
        assert isinstance(work.a.get("raised"), TimeoutError), repr(work.a)
        release.set()
        thread_k.join(HOLD + 4)

        assert str(k.get("result")) == "answer-K", repr(k)
        assert ok.ran == 2, "the kickoff's own ok_tool call did not run"
        bone_executor, k_executor = invoked.get("BONE"), invoked.get("KTASK")
        assert bone_executor is not None and k_executor is not None
        assert bone_executor.tools_handler is not k_executor.tools_handler
    finally:
        _end_coworker_work(work, hold.gate, release)
        if thread_k is not None:
            thread_k.join(HOLD)


def test_later_call_started_before_the_deadline_runs_on_an_executor_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A's call on coworker B (BONE) has built and blocks in a tool. Before
    A's deadline a later call on B runs to its end: it returns its own
    answer, BONE's executor still carries BONE's task, and B's last messages
    are the later call's."""
    invoked = _Invoked(monkeypatch, ["BONE", "LTASK"])
    in_hold, release = threading.Event(), threading.Event()
    b_llm = ScriptedLLM(
        {
            "BONE": [_action("hold_tool"), _final("answer-BONE")],
            "LTASK": [_action("ok_tool"), _final("answer-L")],
        }
    )
    coworker = Agent(
        role="coworker",
        goal="g",
        backstory="b",
        llm=b_llm,
        tools=[CountedTool(name="ok_tool"), HoldTool(entered=in_hold, release=release)],
        cache=False,
        verbose=False,
    )
    work = _a_calling_bone(coworker, PRE_DEADLINE_LIMIT)
    try:
        work.start()
        assert in_hold.wait(HOLD), "BONE did not build"

        later = _raised(
            lambda: work.bone.setdefault(
                "later", coworker.execute_task(_task(coworker, "LTASK"))
            )
        )
        messages = "\n".join(str(m.get("content")) for m in coworker.last_messages)
        assert not work.ended.is_set(), "the later call should end before the deadline"

        assert later is None, repr(later)
        assert work.bone.pop("later") == "answer-L"
        bone_executor = invoked.get("BONE")
        assert bone_executor is not None and bone_executor.task is not None
        assert bone_executor.task.description == "BONE do it"
        assert "LTASK do it" in messages
        assert "BONE do it" not in messages
    finally:
        _end_coworker_work(work, release)


def test_live_coworker_call_preparing_leaves_a_running_calls_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A's call on coworker B (BONE) is held at the start of its preparation,
    before A's deadline. A later call on B (XTASK) records a tool failure and
    waits; BONE then prepares: B's failure record still holds XTASK's
    failure, and both calls return their own answers."""
    hold = _hold_preparation(monkeypatch, "BONE")
    x_failed, x_release, bone_asked = (threading.Event() for _ in range(3))

    def x_second() -> str:
        x_failed.set()
        x_release.wait(HOLD)
        return _final("answer-X")

    def bone_reply() -> str:
        bone_asked.set()
        return _final("answer-BONE")

    b_llm = ScriptedLLM(
        {"BONE": [bone_reply], "XTASK": [_action("fail_tool"), x_second]}
    )
    coworker = Agent(
        role="coworker",
        goal="g",
        backstory="b",
        llm=b_llm,
        tools=[FailingTool()],
        cache=False,
        verbose=False,
    )
    work = _a_calling_bone(coworker, 3)
    thread_x: threading.Thread | None = None
    try:
        work.start()
        assert hold.held.wait(HOLD), "BONE did not start preparing"
        thread_x, x = _in_thread(
            lambda: coworker.execute_task(_task(coworker, "XTASK"))
        )
        assert x_failed.wait(HOLD), "XTASK did not record its failure"
        assert _failed_tools(coworker) == ["fail_tool"]
        hold.gate.set()
        assert _wait_until(lambda: bone_asked.is_set() or bool(work.bone)), (
            "BONE did not prepare"
        )
        assert "raised" not in work.a, "BONE should prepare before the deadline"

        assert _failed_tools(coworker) == ["fail_tool"]
        x_release.set()
        thread_x.join(HOLD)
        assert x.get("result") == "answer-X", repr(x)
        assert _wait_until(lambda: bool(work.bone)), "BONE did not end"
        assert work.bone.get("result") == "answer-BONE", repr(work.bone)
    finally:
        _end_coworker_work(work, hold.gate, x_release)
        if thread_x is not None:
            thread_x.join(HOLD)


def test_timed_out_call_preparing_leaves_a_running_kickoffs_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A's call on coworker B (BONE) is held at the start of its preparation
    past A's deadline. A kickoff of B made outside any execution records a
    tool failure and waits; BONE then prepares: B's failure record still
    holds the kickoff's failure."""
    hold = _hold_preparation(monkeypatch, "BONE")
    k_failed, bone_asked = threading.Event(), threading.Event()

    def k_second() -> str:
        k_failed.set()
        bone_asked.wait(HOLD)
        return _final("answer-K")

    def bone_reply() -> str:
        bone_asked.set()
        return _final("answer-BONE")

    b_llm = ScriptedLLM(
        {"BONE": [bone_reply], "KTASK": [_action("fail_tool"), k_second]}
    )
    coworker = Agent(
        role="coworker",
        goal="g",
        backstory="b",
        llm=b_llm,
        tools=[FailingTool()],
        cache=False,
        verbose=False,
    )
    work = _a_calling_bone(coworker, LIMIT)
    thread_k: threading.Thread | None = None
    try:
        work.start()
        assert work.ended.wait(HOLD), "A's call did not return"
        assert isinstance(work.a.get("raised"), TimeoutError), repr(work.a)
        assert hold.held.is_set(), "BONE should be preparing at the deadline"

        thread_k, k = _in_thread(lambda: coworker.kickoff("KTASK do it"))
        assert k_failed.wait(HOLD), "the kickoff did not record its failure"
        assert _failed_tools(coworker) == ["fail_tool"]
        hold.gate.set()
        assert bone_asked.wait(HOLD), "BONE did not prepare and reach its model call"

        assert _failed_tools(coworker) == ["fail_tool"]
        thread_k.join(HOLD)
        assert str(k.get("result")) == "answer-K", repr(k)
    finally:
        _end_coworker_work(work, hold.gate, bone_asked)
        if thread_k is not None:
            thread_k.join(HOLD)


@pytest.mark.parametrize("later", ["crew_kickoff", "create_agent_executor"])
def test_build_outside_any_execution_leaves_a_running_calls_executor(
    later: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A's call on coworker B (BONE) runs with tools of its own, has built and
    blocks in one of them. Before A's deadline, from outside any execution, a
    crew with a task on B is kicked off, or B's executor is built: BONE's
    executor keeps its tools and prompt, BONE's own tool runs after the
    deadline, and the later build is not BONE's executor."""
    invoked = _Invoked(monkeypatch, ["BONE", "LTASK"])
    in_hold, release = threading.Event(), threading.Event()
    own = CountedTool(name="own_tool")
    b_llm = ScriptedLLM(
        {
            "BONE": [_action("hold_tool"), _action("own_tool"), _final("answer-BONE")],
            "LTASK": [_final("answer-L")],
        }
    )
    coworker = Agent(
        role="coworker",
        goal="g",
        backstory="b",
        llm=b_llm,
        tools=[CountedTool(name="ok_tool")],
        cache=False,
        verbose=False,
    )
    work = _a_calling_bone(
        coworker,
        PRE_DEADLINE_LIMIT,
        bone_tools=[HoldTool(entered=in_hold, release=release), own],
    )
    try:
        work.start()
        assert in_hold.wait(HOLD), "BONE did not build"
        bone_executor = invoked.get("BONE")
        assert bone_executor is not None
        bone_prompt = bone_executor.prompt

        outcome: dict[str, Any] = {}
        if later == "crew_kickoff":
            crew = Crew(
                agents=[coworker],
                tasks=[
                    Task(description="LTASK do it", expected_output="x", agent=coworker)
                ],
                verbose=False,
            )
            outcome["raised"] = _raised(
                lambda: outcome.setdefault("result", crew.kickoff())
            )
        else:
            coworker.create_agent_executor()
        assert not work.ended.is_set(), "the later call should end before the deadline"

        assert [t.name for t in bone_executor.tools] == ["hold_tool", "own_tool"]
        assert bone_executor.prompt is bone_prompt
        if later == "crew_kickoff":
            assert outcome["raised"] is None, repr(outcome["raised"])
            assert outcome["result"].raw == "answer-L"
            assert invoked.get("LTASK") is not bone_executor
        else:
            assert coworker.agent_executor is not bone_executor

        assert work.ended.wait(HOLD), "A's call did not return"
        assert isinstance(work.a.get("raised"), TimeoutError), repr(work.a)
        release.set()
        assert _wait_until(lambda: own.ran == 1), "BONE's own tool did not run"
    finally:
        _end_coworker_work(work, release)


@pytest.mark.parametrize("entry", ["kickoff", "kickoff_async", "akickoff"])
def test_kickoff_does_not_resume_an_executor_timed_out_work_runs_on(
    entry: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B's call times out while its tool blocks; its executor is then marked
    as resuming, as a checkpoint restore marks it. A kickoff of B made outside
    any execution returns its own answer, on neither that executor nor its
    tools handler, and the timed-out work keeps both."""
    invoked = _Invoked(monkeypatch, ["LTASK"])
    release, runs = threading.Event(), Runs()
    llm = ScriptedLLM(
        {
            "BTASK": [_action("slow_tool"), _final("answer-B")],
            "LTASK": [_final("answer-L")],
        }
    )
    agent = _agent(llm, [BlockingTool(release=release, runs=runs)])
    try:
        with pytest.raises(TimeoutError):
            agent.execute_task(_task(agent, "BTASK"))
        first_executor, first_handler = agent.agent_executor, agent.tools_handler
        assert first_executor is not None
        first_executor._resuming = True

        assert current_execution() is None
        outcome: dict[str, Any] = {}
        outcome["raised"] = _raised(
            lambda: outcome.setdefault("result", _kick_off(agent, entry, "LTASK do it"))
        )

        assert outcome["raised"] is None, repr(outcome["raised"])
        assert str(outcome["result"]) == "answer-L"
        later_executor = invoked.get("LTASK")
        assert later_executor is not None
        assert later_executor is not first_executor
        assert later_executor.tools_handler is not first_handler
        assert first_executor.tools_handler is first_handler
    finally:
        _settle(release, runs)
        _wait_until(lambda: llm.calls_for("BTASK") >= 2)
        time.sleep(0.5)
        crewai_event_bus.flush()


@pytest.mark.parametrize("entry", ["execute_task", "aexecute_task"])
def test_later_call_on_coworker_reports_none_of_a_timed_out_calls_failures(
    entry: str,
) -> None:
    """A's call on coworker B (BONE) records a tool failure and then blocks in
    a tool at A's deadline. A later call on B (LTASK), made while BONE still
    blocks, fails nothing: afterwards B's ``last_tool_failures`` is empty."""
    entered, release = threading.Event(), threading.Event()
    b_llm = ScriptedLLM(
        {
            "BONE": [_action("fail_tool"), _action("hold_tool"), _final("answer-C")],
            "LTASK": [_final("answer-L")],
        }
    )
    coworker = Agent(
        role="coworker",
        goal="g",
        backstory="b",
        llm=b_llm,
        tools=[FailingTool(), HoldTool(entered=entered, release=release)],
        cache=False,
        verbose=False,
    )
    work = _a_calling_bone(coworker, LIMIT)
    try:
        work.start()
        assert work.ended.wait(HOLD), "A's call did not end"
        assert isinstance(work.a.get("raised"), TimeoutError), repr(work.a)
        assert entered.is_set(), "BONE should block in its tool at the deadline"
        assert not work.bone, "BONE should still run"
        assert [r.tool_name for r in coworker.last_tool_failures] == ["fail_tool"]

        task = _task(coworker, "LTASK")
        if entry == "execute_task":
            result = coworker.execute_task(task)
        else:
            result = asyncio.run(coworker.aexecute_task(task))

        assert result == "answer-L"
        assert not work.bone, "BONE should still run after the later call"
        assert coworker.last_tool_failures == []
    finally:
        _end_coworker_work(work, release)


@pytest.mark.parametrize("entry", ["execute_task", "aexecute_task"])
def test_later_call_preparing_after_the_deadline_leaves_a_timed_out_calls_last_tool(
    monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    """A's call on coworker B (BONE) uses ``counted_tool`` and waits in its
    next model step. A later call on B (LTASK) starts before A's deadline and
    is held at the start of its preparation until A has timed out. BONE then
    asks for ``counted_tool`` again with the same arguments: the repeated call
    is still stopped, so the tool has run once."""
    in_step, go = threading.Event(), threading.Event()

    def bone_second_step() -> str:
        in_step.set()
        go.wait(HOLD)
        return _action("counted_tool")

    counted = CountedTool()
    b_llm = ScriptedLLM(
        {
            "BONE": [_action("counted_tool"), bone_second_step, _final("answer-C")],
            "LTASK": [_final("answer-L")],
        }
    )
    coworker = Agent(
        role="coworker",
        goal="g",
        backstory="b",
        llm=b_llm,
        tools=[counted],
        cache=False,
        verbose=False,
    )
    hold = _hold_preparation(monkeypatch, "LTASK")
    work = _a_calling_bone(coworker, PRE_DEADLINE_LIMIT)
    later: threading.Thread | None = None
    try:
        work.start()
        assert in_step.wait(HOLD), "BONE did not reach its second step"
        assert counted.ran == 1

        task = _task(coworker, "LTASK")
        if entry == "execute_task":
            later, out = _in_thread(lambda: coworker.execute_task(task))
        else:
            later, out = _in_thread(lambda: asyncio.run(coworker.aexecute_task(task)))
        assert hold.held.wait(HOLD), "the later call did not start preparing"
        assert not work.ended.is_set(), (
            "the later call should start before the deadline"
        )

        assert work.ended.wait(HOLD), "A's call did not end"
        assert isinstance(work.a.get("raised"), TimeoutError), repr(work.a)
        hold.gate.set()
        later.join(HOLD)
        assert out.get("result") == "answer-L", repr(out)
        assert not work.bone, "BONE should still run after the later call"

        go.set()
        assert _wait_until(lambda: bool(work.bone), HOLD + 4), "BONE did not end"
        assert counted.ran == 1
    finally:
        hold.gate.set()
        if later is not None:
            later.join(HOLD)
        _end_coworker_work(work, go)


@pytest.mark.parametrize("entry", ["kickoff", "kickoff_async", "akickoff"])
def test_kickoff_inside_an_execution_resetting_after_the_deadline_leaves_a_timed_out_calls_last_tool(
    entry: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A's call on coworker B (BONE) uses ``counted_tool`` and waits in its
    next model step. Before A's deadline, a call of another agent (XTASK) runs
    a tool that makes a kickoff of B. The kickoff lets go of nothing, since
    BONE is live, and is then held until A has timed out before it goes on to
    reset B's records. BONE then asks for ``counted_tool`` again with the same
    arguments: the repeated call is still stopped, so the tool has run once."""
    in_step, go = threading.Event(), threading.Event()
    seen: dict[str, Any] = {}
    let_go = agent_core.Agent._let_go_of_abandoned_executor

    def held_let_go(agent: Agent, holder: Any) -> None:
        let_go(agent, holder)
        if (
            agent is coworker
            and holder is not None
            and holder.label.startswith("XTASK")
            and "taker" not in seen
        ):
            taker = agent._executor_taken_by
            seen["taker"] = getattr(taker, "label", None)
            seen["abandoned at let-go"] = taker is not None and taker.abandoned()
            seen["abandoned at reset"] = taker is not None and _wait_until(
                taker.abandoned
            )

    monkeypatch.setattr(agent_core.Agent, "_let_go_of_abandoned_executor", held_let_go)

    def bone_second_step() -> str:
        in_step.set()
        go.wait(HOLD)
        return _action("counted_tool")

    counted = CountedTool()
    b_llm = ScriptedLLM(
        {
            "BONE": [_action("counted_tool"), bone_second_step, _final("answer-C")],
            "KTASK": [_final("answer-K")],
        }
    )
    coworker = Agent(
        role="coworker",
        goal="g",
        backstory="b",
        llm=b_llm,
        tools=[counted],
        cache=False,
        verbose=False,
    )
    kicked: dict[str, Any] = {}

    class KickCoworker(BaseTool):
        name: str = "kick_coworker"
        description: str = "Runs a kickoff of the coworker."

        def _run(self) -> str:
            kicked["result"] = _kick_off(coworker, entry, "KTASK do it")
            return "kicked"

    caller = Agent(
        role="caller",
        goal="g",
        backstory="b",
        llm=ScriptedLLM({"XTASK": [_action("kick_coworker"), _final("answer-X")]}),
        tools=[KickCoworker()],
        cache=False,
        verbose=False,
    )
    work = _a_calling_bone(coworker, PRE_DEADLINE_LIMIT)
    try:
        work.start()
        assert in_step.wait(HOLD), "BONE did not reach its second step"
        assert counted.ran == 1
        assert not work.ended.is_set(), "the kickoff should start before the deadline"

        assert caller.execute_task(_task(caller, "XTASK")) == "answer-X"

        assert str(kicked.get("result")) == "answer-K", repr(kicked)
        assert str(seen.get("taker", "")).startswith("BONE"), repr(seen)
        assert seen["abandoned at let-go"] is False
        assert seen["abandoned at reset"] is True
        assert work.ended.wait(HOLD), "A's call did not end"
        assert isinstance(work.a.get("raised"), TimeoutError), repr(work.a)
        assert not work.bone, "BONE should still run after the kickoff"

        go.set()
        assert _wait_until(lambda: bool(work.bone), HOLD + 4), "BONE did not end"
        assert counted.ran == 1
    finally:
        _end_coworker_work(work, go)


@pytest.mark.parametrize("max_execution_time", [None, 60])
@pytest.mark.parametrize("nested", ["crew_kickoff", "message"])
def test_call_running_another_agent_from_a_tool_keeps_its_own_last_messages(
    nested: str, max_execution_time: int | None
) -> None:
    """A tool of A's call runs a crew on B, or sends B a message; A's limit, if
    any, is never reached. A's last messages, and its task's output messages,
    are A's conversation, not B's."""
    b_llm = ScriptedLLM({"BTASK": [_final("answer-B")]})
    coworker = Agent(
        role="b", goal="g", backstory="b", llm=b_llm, cache=False, verbose=False
    )

    class RunB(BaseTool):
        name: str = "run_b"
        description: str = "Runs B."

        def _run(self) -> str:
            if nested == "message":
                return coworker.message("BTASK do it")
            crew = Crew(agents=[coworker], tasks=[_task(coworker, "BTASK")])
            return str(crew.kickoff().raw)

    a_llm = ScriptedLLM({"ATASK": [_action("run_b"), _final("answer-A")]})
    agent = Agent(
        role="a",
        goal="g",
        backstory="b",
        llm=a_llm,
        tools=[RunB()],
        max_execution_time=max_execution_time,
        cache=False,
        verbose=False,
    )
    try:
        output = _task(agent, "ATASK").execute_sync(agent=agent)
        assert output.raw == "answer-A"
        assert b_llm.calls_for("BTASK") == 1

        def text(messages: Any) -> str:
            return " ".join(str(m.get("content")) for m in messages or [])

        assert "ATASK do it" in text(agent.last_messages)
        assert "BTASK do it" not in text(agent.last_messages)
        assert "ATASK do it" in text(output.messages)
        assert "BTASK do it" not in text(output.messages)
        assert "answer-B" in text(agent.last_messages)
    finally:
        crewai_event_bus.flush()
