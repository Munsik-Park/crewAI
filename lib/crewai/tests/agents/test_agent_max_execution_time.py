"""Agent.max_execution_time: the error at the deadline, a later call on the
same agent after a timeout (sync and async entries), and the timed-out work's
tool uses held to its own call's ``max_usage_count``, an install question
of the timed-out work beside a later call's human-feedback request, and a
coworker call of the timed-out work still preparing when a later call on that
coworker starts: it neither takes over that call's executor, nor gives back
its tool budget, nor puts its knowledge query into that call's prompt.

Offline: a scripted model and plain tools. A tool that outlasts the limit
waits on an event the test releases, and every test waits for the work it
started to end before it returns.
"""

from __future__ import annotations

from collections.abc import Callable
import os
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

from crewai import Agent, Task
import crewai.agent.core as agent_core
from crewai.agent.utils import handle_knowledge_retrieval
from crewai.core.abandoned_work import close_execution, flag_execution, open_execution
from crewai.core.providers import console_input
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
