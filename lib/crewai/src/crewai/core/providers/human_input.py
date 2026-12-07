"""Human input provider for HITL (Human-in-the-Loop) flows."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
from contextvars import ContextVar, Token
import sys
import threading
from typing import TYPE_CHECKING, Protocol, runtime_checkable


if TYPE_CHECKING:
    from crewai.agent.core import Agent
    from crewai.agents.parser import AgentFinish
    from crewai.crew import Crew
    from crewai.llms.base_llm import BaseLLM
    from crewai.task import Task
    from crewai.utilities.types import LLMMessage


class ExecutorContext(Protocol):
    """Context interface for human input providers to interact with executor."""

    task: Task | None
    crew: Crew | None
    messages: list[LLMMessage]
    ask_for_human_input: bool
    llm: BaseLLM
    agent: Agent

    def _invoke_loop(self) -> AgentFinish:
        """Invoke the agent loop and return the result."""
        ...

    def _is_training_mode(self) -> bool:
        """Check if training mode is active."""
        ...

    def _handle_crew_training_output(
        self,
        result: AgentFinish,
        human_feedback: str | None = None,
    ) -> None:
        """Handle training output."""
        ...

    def _format_feedback_message(self, feedback: str) -> LLMMessage:
        """Format feedback as a message."""
        ...


class AsyncExecutorContext(ExecutorContext, Protocol):
    """Extended context for executors that support async invocation."""

    async def _ainvoke_loop(self) -> AgentFinish:
        """Invoke the agent loop asynchronously and return the result."""
        ...


class _Withdrawn(Exception):  # noqa: N818 - an outcome, not an error
    """A feedback prompt of work whose caller stopped waiting was withdrawn."""


def _in_region() -> bool:
    from crewai.agent import _abandonment

    return _abandonment.current_region() is not None


def _run_abandoned() -> bool:
    from crewai.agent import _abandonment

    return _abandonment.run_abandoned()


_SLICE = 0.1

_NOTICE_READ_PENDING = (
    "This feedback prompt was withdrawn: its run stopped waiting for it, and the "
    "task's current answer stands. The next line typed at the console is discarded, "
    "and crewAI's next prompt is shown after it."
)
_NOTICE_READ_DONE = (
    "This feedback prompt was withdrawn: its run stopped waiting for it, and the "
    "task's current answer stands. The line typed for it is discarded."
)
_DISCARD_CONFIRMATION = (
    "The line typed after the withdrawn feedback prompt was discarded; "
    "no prompt received it."
)


class _SharedRead:
    """One ``input()`` call on a daemon thread, the answer of the prompt that started it.

    ``withdrawn`` is set when that prompt leaves without taking it: its line is then
    discarded when it comes. ``left`` is set once that prompt has given up the turn,
    after any notice it printed. ``say`` prints a message on the console.
    """

    __slots__ = ("done", "error", "left", "line", "say", "withdrawn")

    def __init__(self, say: Callable[[str], None] | None) -> None:
        self.done = False
        self.line: str | None = None
        self.error: BaseException | None = None
        self.withdrawn = False
        self.left = False
        self.say = say


class _ConsoleTurn:
    """crewAI's sync console prompts take the console one at a time, in arrival order.

    No prompt takes the turn while a withdrawn read is pending, so a line typed for
    a withdrawn prompt is never another prompt's answer.
    """

    def __init__(self) -> None:
        self.cond = threading.Condition()
        self.waiting: deque[object] = deque()
        self.holder: object | None = None
        self.shared: _SharedRead | None = None

    def _blocked(self, me: object) -> bool:
        read = self.shared
        return (
            self.holder is not None
            or self.waiting[0] is not me
            or (read is not None and read.withdrawn)
        )

    def _start_shared_read(self, say: Callable[[str], None] | None) -> _SharedRead:
        read = _SharedRead(say)

        def reader() -> None:
            line: str | None = None
            error: BaseException | None = None
            try:
                line = input()
            except BaseException as e:  # re-raised by the prompt that started the read
                error = e
            with self.cond:
                if not read.withdrawn:
                    read.line, read.error, read.done = line, error, True
                    self.cond.notify_all()
                    return
                # Discarded. A typed line is confirmed after the prompt's notice;
                # the hold on later prompts ends only once that is printed.
                confirm = error is None and read.say is not None
                while confirm and not read.left:
                    self.cond.wait(_SLICE)
            try:
                if confirm and read.say is not None:
                    read.say(_DISCARD_CONFIRMATION)
            finally:
                with self.cond:
                    if self.shared is read:
                        self.shared = None
                    self.cond.notify_all()

        self.shared = read
        threading.Thread(target=reader, name="crewai-console-read", daemon=True).start()
        return read

    def _leave(self, read: _SharedRead | None) -> None:
        """The prompt that started ``read`` leaves without taking it."""
        if read is None or self.shared is not read:
            return
        if read.done:
            self.shared = None
        else:
            read.withdrawn = True

    def prompt(
        self,
        show: Callable[[], None],
        withdrawable: bool,
        say: Callable[[str], None] | None = None,
    ) -> str:
        """Show a prompt on its turn and return the line typed for it.

        A prompt that cannot be withdrawn reads with ``input()`` on its own thread.
        A withdrawable prompt reads through a shared read, and raises
        ``_Withdrawn`` once its run is abandoned, whether it is still waiting for
        its turn or already shown; no line becomes its answer after that. If it
        was shown, it prints a notice through ``say`` before it gives up the turn.
        The read it leaves is discarded: at once if its line has come, otherwise
        when the line comes, and then a confirmation is printed. Until then no
        prompt takes the turn. Every wait is made in short slices, so a pending
        ``KeyboardInterrupt`` is raised in the waiting thread, which then gives up
        its place.
        """
        me = object()
        with self.cond:
            self.waiting.append(me)
            try:
                while self._blocked(me):
                    if withdrawable and _run_abandoned():
                        raise _Withdrawn
                    self.cond.wait(_SLICE)
            except BaseException:
                self.waiting.remove(me)
                self.cond.notify_all()
                raise
            self.waiting.popleft()
            self.holder = me
        read: _SharedRead | None = None
        taken = False
        try:
            if withdrawable and _run_abandoned():
                raise _Withdrawn
            show()
            if not withdrawable:
                return input()
            with self.cond:
                read = self._start_shared_read(say)
                while True:
                    if _run_abandoned():
                        pending = not read.done
                        self._leave(read)
                        break
                    if read.done:
                        taken = True
                        self.shared = None
                        if read.error is not None:
                            raise read.error
                        return read.line or ""
                    self.cond.wait(_SLICE)
            if say is not None:
                say(_NOTICE_READ_PENDING if pending else _NOTICE_READ_DONE)
            raise _Withdrawn
        finally:
            with self.cond:
                if not taken:
                    self._leave(read)
                if read is not None:
                    read.left = True
                self.holder = None
                self.cond.notify_all()


_console_turn = _ConsoleTurn()


def _console_prompt(
    show: Callable[[], None],
    withdrawable: bool,
    say: Callable[[str], None] | None = None,
) -> str:
    return _console_turn.prompt(show, withdrawable, say)


@runtime_checkable
class HumanInputProvider(Protocol):
    """Protocol for human input handling.

    Implementations handle the full feedback flow:
    - Sync: prompt user, loop until satisfied
    - Async: use non-blocking I/O and async invoke loop
    """

    def setup_messages(self, context: ExecutorContext) -> bool:
        """Set up messages for execution.

        Called before standard message setup. Allows providers to handle
        conversation resumption or other custom message initialization.

        Args:
            context: Executor context with messages list to modify.

        Returns:
            True if messages were set up (skip standard setup),
            False to use standard setup.
        """
        ...

    def post_setup_messages(self, context: ExecutorContext) -> None:
        """Called after standard message setup.

        Allows providers to modify messages after standard setup completes.
        Only called when setup_messages returned False.

        Args:
            context: Executor context with messages list to modify.
        """
        ...

    def handle_feedback(
        self,
        formatted_answer: AgentFinish,
        context: ExecutorContext,
    ) -> AgentFinish:
        """Handle the full human feedback flow synchronously.

        Args:
            formatted_answer: The agent's current answer.
            context: Executor context for callbacks.

        Returns:
            The final answer after feedback processing.

        Raises:
            Exception: Async implementations may raise to signal external handling.
        """
        ...

    async def handle_feedback_async(
        self,
        formatted_answer: AgentFinish,
        context: AsyncExecutorContext,
    ) -> AgentFinish:
        """Handle the full human feedback flow asynchronously.

        Uses non-blocking I/O for user prompts and async invoke loop
        for agent re-execution.

        Args:
            formatted_answer: The agent's current answer.
            context: Async executor context for callbacks.

        Returns:
            The final answer after feedback processing.
        """
        ...

    @staticmethod
    def _get_output_string(answer: AgentFinish) -> str:
        """Extract output string from answer.

        Args:
            answer: The agent's finished answer.

        Returns:
            String representation of the output.
        """
        if isinstance(answer.output, str):
            return answer.output
        return answer.output.model_dump_json()


class SyncHumanInputProvider(HumanInputProvider):
    """Default human input provider with sync and async support."""

    def setup_messages(self, context: ExecutorContext) -> bool:
        """Use standard message setup.

        Args:
            context: Executor context (unused).

        Returns:
            False to use standard setup.
        """
        return False

    def post_setup_messages(self, context: ExecutorContext) -> None:
        """No-op for sync provider.

        Args:
            context: Executor context (unused).
        """

    def handle_feedback(
        self,
        formatted_answer: AgentFinish,
        context: ExecutorContext,
    ) -> AgentFinish:
        """Handle feedback synchronously with terminal prompts.

        Args:
            formatted_answer: The agent's current answer.
            context: Executor context for callbacks.

        Returns:
            The final answer after feedback processing.
        """
        try:
            feedback = self._prompt_input(context.crew)
        except _Withdrawn:
            return formatted_answer

        if context._is_training_mode():
            return self._handle_training_feedback(formatted_answer, feedback, context)

        return self._handle_regular_feedback(formatted_answer, feedback, context)

    async def handle_feedback_async(
        self,
        formatted_answer: AgentFinish,
        context: AsyncExecutorContext,
    ) -> AgentFinish:
        """Handle feedback asynchronously without blocking the event loop.

        Args:
            formatted_answer: The agent's current answer.
            context: Async executor context for callbacks.

        Returns:
            The final answer after feedback processing.
        """
        feedback = await self._prompt_input_async(context.crew)

        if context._is_training_mode():
            return await self._handle_training_feedback_async(
                formatted_answer, feedback, context
            )

        return await self._handle_regular_feedback_async(
            formatted_answer, feedback, context
        )

    @staticmethod
    def _handle_training_feedback(
        initial_answer: AgentFinish,
        feedback: str,
        context: ExecutorContext,
    ) -> AgentFinish:
        """Process training feedback (single iteration).

        Args:
            initial_answer: The agent's initial answer.
            feedback: Human feedback string.
            context: Executor context for callbacks.

        Returns:
            Improved answer after processing feedback.
        """
        context._handle_crew_training_output(initial_answer, feedback)
        context.messages.append(context._format_feedback_message(feedback))
        improved_answer = context._invoke_loop()
        context._handle_crew_training_output(improved_answer)
        context.ask_for_human_input = False
        return improved_answer

    def _handle_regular_feedback(
        self,
        current_answer: AgentFinish,
        initial_feedback: str,
        context: ExecutorContext,
    ) -> AgentFinish:
        """Process regular feedback with iteration loop.

        Args:
            current_answer: The agent's current answer.
            initial_feedback: Initial human feedback string.
            context: Executor context for callbacks.

        Returns:
            Final answer after all feedback iterations.
        """
        feedback = initial_feedback
        answer = current_answer

        while context.ask_for_human_input:
            if feedback.strip() == "":
                context.ask_for_human_input = False
            else:
                context.messages.append(context._format_feedback_message(feedback))
                answer = context._invoke_loop()
                try:
                    feedback = self._prompt_input(context.crew)
                except _Withdrawn:
                    return answer

        return answer

    @staticmethod
    async def _handle_training_feedback_async(
        initial_answer: AgentFinish,
        feedback: str,
        context: AsyncExecutorContext,
    ) -> AgentFinish:
        """Process training feedback asynchronously (single iteration).

        Args:
            initial_answer: The agent's initial answer.
            feedback: Human feedback string.
            context: Async executor context for callbacks.

        Returns:
            Improved answer after processing feedback.
        """
        context._handle_crew_training_output(initial_answer, feedback)
        context.messages.append(context._format_feedback_message(feedback))
        improved_answer = await context._ainvoke_loop()
        context._handle_crew_training_output(improved_answer)
        context.ask_for_human_input = False
        return improved_answer

    async def _handle_regular_feedback_async(
        self,
        current_answer: AgentFinish,
        initial_feedback: str,
        context: AsyncExecutorContext,
    ) -> AgentFinish:
        """Process regular feedback with async iteration loop.

        Args:
            current_answer: The agent's current answer.
            initial_feedback: Initial human feedback string.
            context: Async executor context for callbacks.

        Returns:
            Final answer after all feedback iterations.
        """
        feedback = initial_feedback
        answer = current_answer

        while context.ask_for_human_input:
            if feedback.strip() == "":
                context.ask_for_human_input = False
            else:
                context.messages.append(context._format_feedback_message(feedback))
                answer = await context._ainvoke_loop()
                feedback = await self._prompt_input_async(context.crew)

        return answer

    @staticmethod
    def _prompt_input(crew: Crew | None) -> str:
        """Show rich panel and prompt for input.

        The prompt is shown only when no other crewAI console prompt is showing.
        Inside a run with ``max_execution_time`` it is withdrawn once the caller
        stops waiting for that run. Withdrawn after it was shown, it prints a
        notice that the next line typed is discarded, or that the line typed for
        it is, and crewAI's next console prompt is shown only after that line.

        Args:
            crew: The crew instance for context.

        Returns:
            User input string from terminal.
        """
        from rich.panel import Panel
        from rich.text import Text

        from crewai.events.event_listener import event_listener

        formatter = event_listener.formatter
        if crew and getattr(crew, "_train", False):
            prompt_text = (
                "TRAINING MODE: Provide feedback to improve the agent's performance.\n\n"
                "This will be used to train better versions of the agent.\n"
                "Please provide detailed feedback about the result quality and reasoning process."
            )
            title = "🎓 Training Feedback Required"
        else:
            prompt_text = (
                "Provide feedback on the Final Result above.\n\n"
                "• If you are happy with the result, simply hit Enter without typing anything.\n"
                "• Otherwise, provide specific improvement requests.\n"
                "• You can provide multiple rounds of feedback until satisfied."
            )
            title = "💬 Human Feedback Required"

        paused = False

        def show() -> None:
            nonlocal paused
            formatter.pause_live_updates()
            paused = True
            content = Text()
            content.append(prompt_text, style="yellow")

            prompt_panel = Panel(
                content,
                title=title,
                border_style="yellow",
                padding=(1, 2),
            )
            formatter.console.print(prompt_panel)

        def say(message: str) -> None:
            formatter.console.print(Text(f"\n{message}", style="yellow"))

        try:
            response = _console_prompt(show, withdrawable=_in_region(), say=say)
            if response.strip() != "":
                formatter.console.print("\n[cyan]Processing your feedback...[/cyan]")
            return response
        finally:
            if paused:
                formatter.resume_live_updates()

    @staticmethod
    async def _prompt_input_async(crew: Crew | None) -> str:
        """Show rich panel and prompt for input without blocking the event loop.

        Args:
            crew: The crew instance for context.

        Returns:
            User input string from terminal.
        """
        from rich.panel import Panel
        from rich.text import Text

        from crewai.events.event_listener import event_listener

        formatter = event_listener.formatter
        formatter.pause_live_updates()

        try:
            if crew and getattr(crew, "_train", False):
                prompt_text = (
                    "TRAINING MODE: Provide feedback to improve the agent's performance.\n\n"
                    "This will be used to train better versions of the agent.\n"
                    "Please provide detailed feedback about the result quality and reasoning process."
                )
                title = "🎓 Training Feedback Required"
            else:
                prompt_text = (
                    "Provide feedback on the Final Result above.\n\n"
                    "• If you are happy with the result, simply hit Enter without typing anything.\n"
                    "• Otherwise, provide specific improvement requests.\n"
                    "• You can provide multiple rounds of feedback until satisfied."
                )
                title = "💬 Human Feedback Required"

            content = Text()
            content.append(prompt_text, style="yellow")

            prompt_panel = Panel(
                content,
                title=title,
                border_style="yellow",
                padding=(1, 2),
            )
            formatter.console.print(prompt_panel)

            response = await _async_readline()
            if response.strip() != "":
                formatter.console.print("\n[cyan]Processing your feedback...[/cyan]")
            return response
        finally:
            formatter.resume_live_updates()


async def _async_readline() -> str:
    """Read a line from stdin using the event loop's native I/O.

    Falls back to asyncio.to_thread on platforms where piping stdin
    is unsupported.

    Returns:
        The line read from stdin, with trailing newline stripped.
    """
    loop = asyncio.get_running_loop()
    try:
        reader = asyncio.StreamReader()
        protocol = asyncio.StreamReaderProtocol(reader)
        await loop.connect_read_pipe(lambda: protocol, sys.stdin)
        raw = await reader.readline()
        return raw.decode().rstrip("\n")
    except (OSError, NotImplementedError, ValueError):
        return await asyncio.to_thread(input)


_provider: ContextVar[HumanInputProvider | None] = ContextVar(
    "human_input_provider",
    default=None,
)


def get_provider() -> HumanInputProvider:
    """Get the current human input provider.

    Returns:
        The current provider, or a new SyncHumanInputProvider if none set.
    """
    provider = _provider.get()
    if provider is None:
        initialized_provider = SyncHumanInputProvider()
        set_provider(initialized_provider)
        return initialized_provider
    return provider


def set_provider(provider: HumanInputProvider) -> Token[HumanInputProvider | None]:
    """Set the human input provider for the current context.

    Args:
        provider: The provider to use.

    Returns:
        Token that can be used to reset to previous value.
    """
    return _provider.set(provider)


def reset_provider(token: Token[HumanInputProvider | None]) -> None:
    """Reset the provider to its previous value.

    Args:
        token: Token returned from set_provider.
    """
    _provider.reset(token)
