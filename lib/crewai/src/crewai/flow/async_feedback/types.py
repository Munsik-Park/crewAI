"""Core types for async human feedback in Flows.

This module defines the protocol, exception, and context types used for
non-blocking human-in-the-loop workflows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Protocol, TypeGuard, runtime_checkable

# pydantic accepts typing.TypedDict only from Python 3.12 on.
from typing_extensions import NotRequired, TypedDict


if TYPE_CHECKING:
    from crewai.flow.flow import Flow


class ExecutionProgress(TypedDict):
    """Listener bookkeeping of a paused flow, restored on resume.

    Attributes:
        pending_events: Partly met listener conditions, by listener key, with
            the trigger names of that condition that have already occurred.
        fired_or_listeners: Multi-event ``or_`` listeners that already fired.
        completed_methods: Methods that completed before the flow paused.
    """

    pending_events: dict[str, list[str]]
    fired_or_listeners: list[str]
    completed_methods: list[str]


class EarlierMethodOutput(TypedDict):
    """One completed method's output, in JSON-native form."""

    method: str
    output: Any
    human_feedback: NotRequired[Any]


def _copy_earlier_outputs(value: Any) -> list[EarlierMethodOutput] | None:
    """Return a copy of ``value`` if it is a list of output records, else ``None``."""
    if not isinstance(value, list):
        return None
    records: list[EarlierMethodOutput] = []
    for entry in value:
        if not (
            isinstance(entry, dict)
            and isinstance(entry.get("method"), str)
            and "output" in entry
        ):
            return None
        record = EarlierMethodOutput(method=entry["method"], output=entry["output"])
        if "human_feedback" in entry:
            record["human_feedback"] = entry["human_feedback"]
        records.append(record)
    return records


def _is_str_list(value: Any) -> TypeGuard[list[str]]:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _copy_execution_progress(value: Any) -> ExecutionProgress | None:
    """Return a JSON-native copy of ``value``, or ``None`` if it is not shaped
    like ``ExecutionProgress``."""
    if not isinstance(value, dict):
        return None
    pending_events = value.get("pending_events")
    fired_or_listeners = value.get("fired_or_listeners")
    completed_methods = value.get("completed_methods")
    if not (
        isinstance(pending_events, dict)
        and all(
            isinstance(key, str) and _is_str_list(names)
            for key, names in pending_events.items()
        )
        and _is_str_list(fired_or_listeners)
        and _is_str_list(completed_methods)
    ):
        return None
    return ExecutionProgress(
        pending_events={key: list(names) for key, names in pending_events.items()},
        fired_or_listeners=list(fired_or_listeners),
        completed_methods=list(completed_methods),
    )


@dataclass
class PendingFeedbackContext:
    """Context capturing everything needed to resume a paused flow.

    When a flow is paused waiting for async human feedback, this dataclass
    stores all the information needed to:
    1. Identify which flow execution is waiting
    2. What method triggered the feedback request
    3. What was shown to the human
    4. How to route the response when it arrives

    Attributes:
        flow_id: Unique identifier for the flow instance (from state.id)
        flow_class: Fully qualified class name (e.g., "myapp.flows.ReviewFlow")
        method_name: Name of the method that triggered feedback request
        method_output: The output that was shown to the human for review
        message: The message displayed when requesting feedback
        emit: Optional list of outcome strings for routing
        default_outcome: Outcome to use when no feedback is provided
        metadata: Optional metadata for external system integration
        llm: LLM model string for outcome collapsing
        requested_at: When the feedback was requested
        execution_uuid: Outermost kickoff uuid to restore on resume so traces
            stay on the same run after HITL pause. ``None`` only for pending
            rows persisted before this field existed; resume then creates a
            new uuid. New pauses always store a value.
        trace_context: Previous trace and root span IDs, used to link the resumed
            execution segment. Absent when execution tracing was disabled.
        execution_progress: Which listener conditions were partly met, which
            ``or_`` listeners had fired and which methods had completed when
            the flow paused; ``Flow.from_pending`` restores it so joins and
            fire-once listeners continue on resume. It holds only method and
            trigger names, never state values, outputs or feedback. The names
            are those the flow's definition declares, except in
            ``completed_methods`` after ``Flow.from_pending``: a completed
            method that the restored flow no longer declares keeps its name
            there, and a later pause saves it again. ``None`` on the context a
            provider receives (it is set when the pause is saved), for rows
            persisted before this field existed, and for a stored value not of
            this shape; resume then starts with no such progress.
        earlier_outputs: Outputs of the methods that completed before the
            flow paused, in completion order, each converted to a JSON-native
            value (objects that are not become dicts or strings). An output
            whose conversion raises, as its ``__repr__`` or a dataclass field
            can, or whose converted value cannot be encoded as JSON, as an int
            too long to turn into a string cannot, is stored as the string
            ``"<unserializable:TypeName>"``, or ``"<unserializable>"`` when
            its type's name cannot be read.
            ``Flow.from_pending`` restores them so listeners read
            ``outputs.<method>`` as without pausing. ``method_outputs`` reads
            as without pausing only for JSON values; other outputs arrive
            there in the converted form.
            ``None`` in the same cases as ``execution_progress``, and when
            the persistence refused the pending record with them twice in a
            row: the pause was then saved without them, and listeners read no
            earlier outputs after ``Flow.from_pending``.
        reached_as_start: Whether the reviewed method was running as a start
            method rather than as a listener when the flow paused; on resume
            the outcome of a review reached as a listener re-arms the fired
            ``or_`` listeners on it. ``None`` in the same cases as
            ``execution_progress``.

    Example:
        ```python
        context = PendingFeedbackContext(
            flow_id="abc-123",
            flow_class="myapp.ReviewFlow",
            method_name="review_content",
            method_output={"title": "Draft", "body": "..."},
            message="Please review and approve or reject:",
            emit=["approved", "rejected"],
            llm="gpt-5.4-mini",
        )
        ```
    """

    flow_id: str
    flow_class: str
    method_name: str
    method_output: Any
    message: str
    emit: list[str] | None = None
    default_outcome: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    llm: dict[str, Any] | str | None = None
    requested_at: datetime = field(default_factory=datetime.now)
    execution_uuid: str | None = None
    trace_context: tuple[int, int] | None = None
    execution_progress: ExecutionProgress | None = None
    earlier_outputs: list[EarlierMethodOutput] | None = None
    reached_as_start: bool | None = None

    @staticmethod
    def _make_json_safe(value: Any) -> Any:
        """Convert a value to a JSON-serializable form.

        Handles Pydantic models, dataclasses, and arbitrary objects by
        progressively falling back to string representation.
        """
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, (list, tuple)):
            return [PendingFeedbackContext._make_json_safe(v) for v in value]
        if isinstance(value, dict):
            return {
                k: PendingFeedbackContext._make_json_safe(v) for k, v in value.items()
            }

        from pydantic import BaseModel

        if isinstance(value, BaseModel):
            return value.model_dump(mode="json")
        import dataclasses

        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return PendingFeedbackContext._make_json_safe(dataclasses.asdict(value))
        return str(value)

    def to_dict(self) -> dict[str, Any]:
        """Serialize context to a dictionary for persistence.

        Returns:
            Dictionary representation suitable for JSON serialization.
        """
        return {
            "flow_id": self.flow_id,
            "flow_class": self.flow_class,
            "method_name": self.method_name,
            "method_output": self._make_json_safe(self.method_output),
            "message": self.message,
            "emit": self.emit,
            "default_outcome": self.default_outcome,
            "metadata": self._make_json_safe(self.metadata),
            "llm": self.llm,
            "requested_at": self.requested_at.isoformat(),
            "execution_uuid": self.execution_uuid,
            "trace_context": list(self.trace_context) if self.trace_context else None,
            "execution_progress": _copy_execution_progress(self.execution_progress),
            "earlier_outputs": _copy_earlier_outputs(self.earlier_outputs),
            "reached_as_start": self.reached_as_start,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PendingFeedbackContext:
        """Deserialize context from a dictionary.

        Args:
            data: Dictionary representation of the context.

        Returns:
            Reconstructed PendingFeedbackContext instance.
        """
        requested_at = data.get("requested_at")
        if isinstance(requested_at, str):
            requested_at = datetime.fromisoformat(requested_at)
        elif requested_at is None:
            requested_at = datetime.now()

        trace_context = data.get("trace_context")
        if not (
            isinstance(trace_context, (list, tuple))
            and len(trace_context) == 2
            and all(isinstance(value, int) for value in trace_context)
        ):
            trace_context = None

        reached_as_start = data.get("reached_as_start")
        if not isinstance(reached_as_start, bool):
            reached_as_start = None

        return cls(
            flow_id=data["flow_id"],
            flow_class=data["flow_class"],
            method_name=data["method_name"],
            method_output=data.get("method_output"),
            message=data.get("message", ""),
            emit=data.get("emit"),
            default_outcome=data.get("default_outcome"),
            metadata=data.get("metadata", {}),
            llm=data.get("llm"),
            requested_at=requested_at,
            execution_uuid=data.get("execution_uuid"),
            trace_context=(trace_context[0], trace_context[1])
            if trace_context
            else None,
            execution_progress=_copy_execution_progress(data.get("execution_progress")),
            earlier_outputs=_copy_earlier_outputs(data.get("earlier_outputs")),
            reached_as_start=reached_as_start,
        )


class HumanFeedbackPending(Exception):  # noqa: N818 - Not an error, a control flow signal
    """Signal that flow execution should pause for async human feedback.

    When raised by a provider, the flow framework will:
    1. Stop execution at the current method
    2. Automatically persist state and context (if persistence is configured)
    3. Return this object to the caller (not re-raise it)

    The caller receives this as a return value from `flow.kickoff()`, enabling
    graceful handling of the paused state without try/except blocks:

        ```python
        result = flow.kickoff()
        if isinstance(result, HumanFeedbackPending):
            # Flow is paused, handle async feedback
            print(f"Waiting for feedback: {result.context.flow_id}")
        else:
            # Normal completion
            print(f"Flow completed: {result}")
        ```

    Note:
        The flow framework automatically saves pending feedback when this
        exception is raised. Providers do NOT need to call `save_pending_feedback`
        manually - just raise this exception and the framework handles persistence.

    Attributes:
        context: The PendingFeedbackContext with all details needed to resume
        callback_info: Optional dict with information for external systems
            (e.g., webhook URL, ticket ID, Slack thread ID)

    Example:
        ```python
        class SlackProvider(HumanFeedbackProvider):
            def request_feedback(self, context, flow):
                # Send notification to external system
                ticket_id = self.create_slack_thread(context)

                # Raise to pause - framework handles persistence automatically
                raise HumanFeedbackPending(
                    context=context,
                    callback_info={
                        "slack_channel": "#reviews",
                        "thread_id": ticket_id,
                    },
                )
        ```
    """

    def __init__(
        self,
        context: PendingFeedbackContext,
        callback_info: dict[str, Any] | None = None,
        message: str | None = None,
    ):
        """Initialize the pending feedback exception.

        Args:
            context: The pending feedback context with flow details
            callback_info: Optional information for external system callbacks
            message: Optional custom message (defaults to descriptive message)
        """
        self.context = context
        self.callback_info = callback_info or {}

        if message is None:
            message = (
                f"Human feedback pending for flow '{context.flow_id}' "
                f"at method '{context.method_name}'"
            )
        super().__init__(message)


@runtime_checkable
class HumanFeedbackProvider(Protocol):
    """Protocol for human feedback collection strategies.

    Implement this protocol to create custom feedback providers that integrate
    with external systems like Slack, Teams, email, or custom APIs.

    Providers can be either:
    - **Synchronous (blocking)**: Return feedback string directly
    - **Asynchronous (non-blocking)**: Raise HumanFeedbackPending to pause

    The default ConsoleProvider is synchronous and blocks waiting for input.
    For async workflows, implement a provider that raises HumanFeedbackPending.

    Note:
        The flow framework automatically handles state persistence when
        HumanFeedbackPending is raised. Providers only need to:
        1. Notify the external system (Slack, email, webhook, etc.)
        2. Raise HumanFeedbackPending with the context and callback info

    Example synchronous provider:
        ```python
        class ConsoleProvider(HumanFeedbackProvider):
            def request_feedback(self, context, flow):
                print(context.method_output)
                return input("Your feedback: ")
        ```

    Example async provider:
        ```python
        class SlackProvider(HumanFeedbackProvider):
            def __init__(self, channel: str):
                self.channel = channel

            def request_feedback(self, context, flow):
                # Send notification to Slack
                thread_id = self.post_to_slack(
                    channel=self.channel,
                    message=context.message,
                    content=context.method_output,
                )

                # Raise to pause - framework handles persistence automatically
                raise HumanFeedbackPending(
                    context=context,
                    callback_info={
                        "channel": self.channel,
                        "thread_id": thread_id,
                    },
                )
        ```
    """

    def request_feedback(
        self,
        context: PendingFeedbackContext,
        flow: Flow[Any],
    ) -> str:
        """Request feedback from a human.

        For synchronous providers, block and return the feedback string.
        For async providers, notify the external system and raise
        HumanFeedbackPending to pause the flow.

        Args:
            context: The pending feedback context containing all details
                about what feedback is needed and how to route the response.
            flow: The Flow instance, providing access to state and name.

        Returns:
            The human's feedback as a string (synchronous providers only).

        Raises:
            HumanFeedbackPending: To signal that the flow should pause and
                wait for external feedback. The framework will automatically
                persist state when this is raised.
        """
        ...
