"""Tests for async human feedback functionality.

This module tests the async/non-blocking human feedback flow, including:
- PendingFeedbackContext creation and serialization
- HumanFeedbackPending exception handling
- HumanFeedbackProvider protocol
- ConsoleProvider
- Flow.from_pending() and Flow.resume()
- SQLite persistence with pending feedback
- Dispatch of a routed review's own completion on resume
- Listener progress saved with a pause and restored by Flow.from_pending()
- Outputs of methods completed before a pause, read again after restore
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, closing, contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, ClassVar
from unittest.mock import MagicMock, patch

import portalocker.exceptions
import pytest
from pydantic import BaseModel, TypeAdapter

from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.flow_events import FlowPausedEvent
from crewai.flow import Flow, HumanFeedbackResult, start, listen, human_feedback
from crewai.flow import and_, or_, router
from crewai.flow.async_feedback import (
    ConsoleProvider,
    HumanFeedbackPending,
    HumanFeedbackProvider,
    PendingFeedbackContext,
)
from crewai.flow.persistence import SQLiteFlowPersistence
from crewai.flow.persistence.base import FlowPersistence
from crewai_core import lock_store


# PendingFeedbackContext Tests


class TestPendingFeedbackContext:
    """Tests for PendingFeedbackContext dataclass."""

    def test_create_basic_context(self) -> None:
        """Test creating a basic pending feedback context."""
        context = PendingFeedbackContext(
            flow_id="test-flow-123",
            flow_class="myapp.flows.ReviewFlow",
            method_name="review_content",
            method_output="Content to review",
            message="Please review this content:",
        )

        assert context.flow_id == "test-flow-123"
        assert context.flow_class == "myapp.flows.ReviewFlow"
        assert context.method_name == "review_content"
        assert context.method_output == "Content to review"
        assert context.message == "Please review this content:"
        assert context.emit is None
        assert context.default_outcome is None
        assert context.metadata == {}
        assert isinstance(context.requested_at, datetime)

    def test_create_context_with_emit(self) -> None:
        """Test creating context with routing outcomes."""
        context = PendingFeedbackContext(
            flow_id="test-flow-456",
            flow_class="myapp.flows.ApprovalFlow",
            method_name="submit_for_approval",
            method_output={"document": "content"},
            message="Approve or reject:",
            emit=["approved", "rejected", "needs_revision"],
            default_outcome="needs_revision",
            llm="gpt-4o-mini",
        )

        assert context.emit == ["approved", "rejected", "needs_revision"]
        assert context.default_outcome == "needs_revision"
        assert context.llm == "gpt-4o-mini"

    def test_to_dict_serialization(self) -> None:
        """Test serializing context to dictionary."""
        context = PendingFeedbackContext(
            flow_id="test-flow-789",
            flow_class="myapp.flows.TestFlow",
            method_name="test_method",
            method_output={"key": "value"},
            message="Test message",
            emit=["yes", "no"],
            metadata={"channel": "#reviews"},
        )

        result = context.to_dict()

        assert result["flow_id"] == "test-flow-789"
        assert result["flow_class"] == "myapp.flows.TestFlow"
        assert result["method_name"] == "test_method"
        assert result["method_output"] == {"key": "value"}
        assert result["message"] == "Test message"
        assert result["emit"] == ["yes", "no"]
        assert result["metadata"] == {"channel": "#reviews"}
        assert "requested_at" in result

    def test_from_dict_deserialization(self) -> None:
        """Test deserializing context from dictionary."""
        data = {
            "flow_id": "test-flow-abc",
            "flow_class": "myapp.flows.TestFlow",
            "method_name": "my_method",
            "method_output": "output value",
            "message": "Feedback message",
            "emit": ["option_a", "option_b"],
            "default_outcome": "option_a",
            "metadata": {"user_id": "123"},
            "llm": "gpt-4o-mini",
            "requested_at": "2024-01-15T10:30:00",
        }

        context = PendingFeedbackContext.from_dict(data)

        assert context.flow_id == "test-flow-abc"
        assert context.flow_class == "myapp.flows.TestFlow"
        assert context.method_name == "my_method"
        assert context.emit == ["option_a", "option_b"]
        assert context.default_outcome == "option_a"
        assert context.llm == "gpt-4o-mini"

    def test_roundtrip_serialization(self) -> None:
        """Test that to_dict/from_dict roundtrips correctly."""
        original = PendingFeedbackContext(
            flow_id="roundtrip-test",
            flow_class="test.TestFlow",
            method_name="test",
            method_output={"nested": {"data": [1, 2, 3]}},
            message="Test",
            emit=["a", "b"],
            metadata={"key": "value"},
        )

        serialized = original.to_dict()
        restored = PendingFeedbackContext.from_dict(serialized)

        assert restored.flow_id == original.flow_id
        assert restored.flow_class == original.flow_class
        assert restored.method_name == original.method_name
        assert restored.method_output == original.method_output
        assert restored.emit == original.emit
        assert restored.metadata == original.metadata


# HumanFeedbackPending Exception Tests


class TestHumanFeedbackPending:
    """Tests for HumanFeedbackPending exception."""

    def test_basic_exception(self) -> None:
        """Test creating basic pending exception."""
        context = PendingFeedbackContext(
            flow_id="exc-test",
            flow_class="test.Flow",
            method_name="method",
            method_output="output",
            message="message",
        )

        exc = HumanFeedbackPending(context=context)

        assert exc.context == context
        assert exc.callback_info == {}
        assert "exc-test" in str(exc)
        assert "method" in str(exc)

    def test_exception_with_callback_info(self) -> None:
        """Test pending exception with callback information."""
        context = PendingFeedbackContext(
            flow_id="callback-test",
            flow_class="test.Flow",
            method_name="method",
            method_output="output",
            message="message",
        )

        exc = HumanFeedbackPending(
            context=context,
            callback_info={
                "webhook_url": "https://example.com/webhook",
                "slack_thread": "123456",
            },
        )

        assert exc.callback_info["webhook_url"] == "https://example.com/webhook"
        assert exc.callback_info["slack_thread"] == "123456"

    def test_exception_with_custom_message(self) -> None:
        """Test pending exception with custom message."""
        context = PendingFeedbackContext(
            flow_id="msg-test",
            flow_class="test.Flow",
            method_name="method",
            method_output="output",
            message="message",
        )

        exc = HumanFeedbackPending(
            context=context,
            message="Custom pending message",
        )

        assert str(exc) == "Custom pending message"

    def test_exception_is_catchable(self) -> None:
        """Test that exception can be caught and handled."""
        context = PendingFeedbackContext(
            flow_id="catch-test",
            flow_class="test.Flow",
            method_name="method",
            method_output="output",
            message="message",
        )

        with pytest.raises(HumanFeedbackPending) as exc_info:
            raise HumanFeedbackPending(context=context)

        assert exc_info.value.context.flow_id == "catch-test"


# HumanFeedbackProvider Protocol Tests


class TestHumanFeedbackProvider:
    """Tests for HumanFeedbackProvider protocol."""

    def test_protocol_compliance_sync_provider(self) -> None:
        """Test that sync provider complies with protocol."""

        class SyncProvider:
            def request_feedback(
                self, context: PendingFeedbackContext, flow: Flow
            ) -> str:
                return "sync feedback"

        provider = SyncProvider()
        assert isinstance(provider, HumanFeedbackProvider)

    def test_protocol_compliance_async_provider(self) -> None:
        """Test that async provider complies with protocol."""

        class AsyncProvider:
            def request_feedback(
                self, context: PendingFeedbackContext, flow: Flow
            ) -> str:
                raise HumanFeedbackPending(context=context)

        provider = AsyncProvider()
        assert isinstance(provider, HumanFeedbackProvider)


# ConsoleProvider Tests


class TestConsoleProvider:
    """Tests for ConsoleProvider."""

    def test_provider_initialization(self) -> None:
        """Test console provider initialization."""
        provider = ConsoleProvider()
        assert provider.verbose is True

        quiet_provider = ConsoleProvider(verbose=False)
        assert quiet_provider.verbose is False



# SQLite Persistence Tests for Async Feedback


class TestSQLitePendingFeedback:
    """Tests for SQLite persistence with pending feedback."""

    def test_save_and_load_pending_feedback(self) -> None:
        """Test saving and loading pending feedback context."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            context = PendingFeedbackContext(
                flow_id="persist-test-123",
                flow_class="test.TestFlow",
                method_name="review",
                method_output={"data": "test"},
                message="Review this:",
                emit=["approved", "rejected"],
                llm="gpt-4o-mini",
            )

            state_data = {"counter": 10, "items": ["a", "b"]}

            persistence.save_pending_feedback(
                flow_uuid="persist-test-123",
                context=context,
                state_data=state_data,
            )

            result = persistence.load_pending_feedback("persist-test-123")

            assert result is not None
            loaded_state, loaded_context = result
            assert loaded_state["counter"] == 10
            assert loaded_state["items"] == ["a", "b"]
            assert loaded_context.flow_id == "persist-test-123"
            assert loaded_context.emit == ["approved", "rejected"]

    def test_load_nonexistent_pending_feedback(self) -> None:
        """Test loading pending feedback that doesn't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            result = persistence.load_pending_feedback("nonexistent-id")
            assert result is None

    def test_clear_pending_feedback(self) -> None:
        """Test clearing pending feedback after resume."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            context = PendingFeedbackContext(
                flow_id="clear-test",
                flow_class="test.Flow",
                method_name="method",
                method_output="output",
                message="message",
            )

            persistence.save_pending_feedback(
                flow_uuid="clear-test",
                context=context,
                state_data={"key": "value"},
            )

            assert persistence.load_pending_feedback("clear-test") is not None

            persistence.clear_pending_feedback("clear-test")

            assert persistence.load_pending_feedback("clear-test") is None

    def test_replace_existing_pending_feedback(self) -> None:
        """Test that saving pending feedback replaces existing entry."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            flow_id = "replace-test"

            context1 = PendingFeedbackContext(
                flow_id=flow_id,
                flow_class="test.Flow",
                method_name="method1",
                method_output="output1",
                message="message1",
            )
            persistence.save_pending_feedback(
                flow_uuid=flow_id,
                context=context1,
                state_data={"version": 1},
            )

            context2 = PendingFeedbackContext(
                flow_id=flow_id,
                flow_class="test.Flow",
                method_name="method2",
                method_output="output2",
                message="message2",
            )
            persistence.save_pending_feedback(
                flow_uuid=flow_id,
                context=context2,
                state_data={"version": 2},
            )

            result = persistence.load_pending_feedback(flow_id)
            assert result is not None
            state, context = result
            assert state["version"] == 2
            assert context.method_name == "method2"


# Custom Async Provider Tests


class TestCustomAsyncProvider:
    """Tests for custom async providers."""

    def test_provider_raises_pending_exception(self) -> None:
        """Test that async provider raises HumanFeedbackPending."""

        class WebhookProvider:
            def __init__(self, webhook_url: str):
                self.webhook_url = webhook_url

            def request_feedback(
                self, context: PendingFeedbackContext, flow: Flow
            ) -> str:
                raise HumanFeedbackPending(
                    context=context,
                    callback_info={"url": f"{self.webhook_url}/{context.flow_id}"},
                )

        provider = WebhookProvider("https://example.com/api")
        context = PendingFeedbackContext(
            flow_id="webhook-test",
            flow_class="test.Flow",
            method_name="method",
            method_output="output",
            message="message",
        )
        mock_flow = MagicMock()

        with pytest.raises(HumanFeedbackPending) as exc_info:
            provider.request_feedback(context, mock_flow)

        assert exc_info.value.callback_info["url"] == (
            "https://example.com/api/webhook-test"
        )


# Flow.from_pending and resume Tests


class TestFlowResumeWithFeedback:
    """Tests for Flow.from_pending and resume."""

    def test_from_pending_uses_default_persistence(self) -> None:
        """Test that from_pending uses SQLiteFlowPersistence by default."""

        class TestFlow(Flow):
            @start()
            def begin(self):
                return "started"

        with pytest.raises(ValueError, match="No pending feedback found"):
            TestFlow.from_pending("nonexistent-id")

    def test_from_pending_raises_for_missing_flow(self) -> None:
        """Test that from_pending raises error for nonexistent flow."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestFlow(Flow):
                @start()
                def begin(self):
                    return "started"

            with pytest.raises(ValueError, match="No pending feedback found"):
                TestFlow.from_pending("nonexistent-id", persistence)

    def test_from_pending_restores_state(self) -> None:
        """Test that from_pending correctly restores flow state."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestState(BaseModel):
                id: str = "test-restore-123"
                counter: int = 0

            class TestFlow(Flow[TestState]):
                @start()
                def begin(self):
                    return "started"

            # Manually save pending feedback
            context = PendingFeedbackContext(
                flow_id="test-restore-123",
                flow_class="test.TestFlow",
                method_name="review",
                method_output="content",
                message="Review:",
            )
            persistence.save_pending_feedback(
                flow_uuid="test-restore-123",
                context=context,
                state_data={"id": "test-restore-123", "counter": 42},
            )

            flow = TestFlow.from_pending("test-restore-123", persistence)

            assert flow._pending_feedback_context is not None
            assert flow._pending_feedback_context.flow_id == "test-restore-123"
            assert flow._is_execution_resuming is True
            assert flow.state.counter == 42

    def test_suppressed_resume_emits_a_matched_lifecycle_pair(self) -> None:
        """A suppressed resume emits exactly one start and one finish.

        Both lifecycle events used to be gated on ``suppress_flow_events`` here,
        while the kickoff path emits them either way -- so a suppressed resume was
        invisible in flow telemetry. Ungating only the start would have been worse:
        a start with no terminal event breaks pairing in the other direction.

        The flag is not a gate for emission. It asks for console quiet -- see
        ``_flow_origin`` in ``events/event_listener.py``, which says so and notes it
        "can legitimately be set on a caller's own flow" -- and the listener already
        honours it wherever it prints.

        Counts are asserted exactly, and the resume is a real one that runs to
        completion, so neither an unpaired event nor a swallowed failure can pass.
        """
        from crewai.events.event_bus import crewai_event_bus
        from crewai.events.types.flow_events import (
            FlowFinishedEvent,
            FlowStartedEvent,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            persistence = SQLiteFlowPersistence(os.path.join(tmpdir, "flows.db"))

            class TestFlow(Flow):
                suppress_flow_events = True

                @start()
                @human_feedback(message="Review this:")
                def generate(self):
                    return "generated content"

                @listen(generate)
                def process(self, feedback_result):
                    return f"Processed: {feedback_result.feedback}"

            context = PendingFeedbackContext(
                flow_id="suppressed-resume-1",
                flow_class="test.TestFlow",
                method_name="generate",
                method_output="generated content",
                message="Review this:",
            )
            persistence.save_pending_feedback(
                flow_uuid="suppressed-resume-1",
                context=context,
                state_data={"id": "suppressed-resume-1"},
            )

            flow = TestFlow.from_pending("suppressed-resume-1", persistence)

            seen: list[str] = []
            original_emit = crewai_event_bus.emit

            def capture_emit(source, event):
                if isinstance(event, FlowStartedEvent):
                    seen.append("started")
                elif isinstance(event, FlowFinishedEvent):
                    seen.append("finished")
                return original_emit(source, event)

            with patch.object(crewai_event_bus, "emit", side_effect=capture_emit):
                result = flow.resume("looks good!")

            assert result is not None
            assert seen.count("started") == 1, (
                f"expected exactly one flow_started on a suppressed resume, got {seen}"
            )
            assert seen.count("finished") == 1, (
                f"expected exactly one flow_finished to pair with it, got {seen} -- "
                f"an unpaired event breaks started/finished pairing and every "
                f"duration built on it"
            )

    def test_resume_without_pending_raises_error(self) -> None:
        """Test that resume raises error without pending context."""

        class TestFlow(Flow):
            @start()
            def begin(self):
                return "started"

        flow = TestFlow()

        with pytest.raises(ValueError, match="No pending feedback context"):
            flow.resume("some feedback")

    def test_resume_from_async_context_raises_error(self) -> None:
        """Test that resume() raises RuntimeError when called from async context."""
        import asyncio

        class TestFlow(Flow):
            @start()
            def begin(self):
                return "started"

        async def call_resume_from_async():
            with tempfile.TemporaryDirectory() as tmpdir:
                db_path = os.path.join(tmpdir, "test.db")
                persistence = SQLiteFlowPersistence(db_path)

                context = PendingFeedbackContext(
                    flow_id="async-context-test",
                    flow_class="TestFlow",
                    method_name="begin",
                    method_output="output",
                    message="Review:",
                )
                persistence.save_pending_feedback(
                    flow_uuid="async-context-test",
                    context=context,
                    state_data={"id": "async-context-test"},
                )

                flow = TestFlow.from_pending("async-context-test", persistence)

                # This should raise RuntimeError because we're in an async context
                with pytest.raises(RuntimeError, match="cannot be called from within an async context"):
                    flow.resume("feedback")

        asyncio.run(call_resume_from_async())

    @pytest.mark.asyncio
    async def test_resume_async_direct(self) -> None:
        """Test resume_async() can be called directly in async context."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestFlow(Flow):
                @start()
                @human_feedback(message="Review:")
                def generate(self):
                    return "content"

                @listen(generate)
                def process(self, result):
                    return f"processed: {result.feedback}"

            context = PendingFeedbackContext(
                flow_id="async-direct-test",
                flow_class="TestFlow",
                method_name="generate",
                method_output="content",
                message="Review:",
            )
            persistence.save_pending_feedback(
                flow_uuid="async-direct-test",
                context=context,
                state_data={"id": "async-direct-test"},
            )

            flow = TestFlow.from_pending("async-direct-test", persistence)

            with patch("crewai.flow.runtime.crewai_event_bus.emit"):
                result = await flow.resume_async("async feedback")

            assert flow.last_human_feedback is not None
            assert flow.last_human_feedback.feedback == "async feedback"

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_resume_basic(self, mock_emit: MagicMock) -> None:
        """Test basic resume functionality."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestFlow(Flow):
                @start()
                @human_feedback(message="Review this:")
                def generate(self):
                    return "generated content"

                @listen(generate)
                def process(self, feedback_result):
                    return f"Processed: {feedback_result.feedback}"

            # Manually save pending feedback (simulating async pause)
            context = PendingFeedbackContext(
                flow_id="resume-test-123",
                flow_class="test.TestFlow",
                method_name="generate",
                method_output="generated content",
                message="Review this:",
            )
            persistence.save_pending_feedback(
                flow_uuid="resume-test-123",
                context=context,
                state_data={"id": "resume-test-123"},
            )

            flow = TestFlow.from_pending("resume-test-123", persistence)
            result = flow.resume("looks good!")

            assert flow.last_human_feedback is not None
            assert flow.last_human_feedback.feedback == "looks good!"
            assert flow.last_human_feedback.output == "generated content"

            assert persistence.load_pending_feedback("resume-test-123") is None

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_terminal_resume_without_emit_returns_feedback_result(
        self, mock_emit: MagicMock
    ) -> None:
        """Terminal resumed non-emit methods return the full feedback result."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestFlow(Flow):
                @start()
                @human_feedback(message="Review this:", metadata={"stage": "draft"})
                def generate(self):
                    return {"content": "generated content"}

            context = PendingFeedbackContext(
                flow_id="terminal-non-emit-test-123",
                flow_class="test.TestFlow",
                method_name="generate",
                method_output={"content": "generated content"},
                message="Review this:",
                metadata={"stage": "draft"},
            )
            persistence.save_pending_feedback(
                flow_uuid="terminal-non-emit-test-123",
                context=context,
                state_data={"id": "terminal-non-emit-test-123"},
            )

            flow = TestFlow.from_pending("terminal-non-emit-test-123", persistence)
            result = flow.resume("looks good!")

            assert isinstance(result, HumanFeedbackResult)
            assert result.output == {"content": "generated content"}
            assert result.feedback == "looks good!"
            assert result.outcome is None
            assert result.metadata == {"stage": "draft"}
            assert flow.method_outputs == [result]

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_resume_routing(self, mock_emit: MagicMock) -> None:
        """Test resume with routing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestFlow(Flow):
                result_path: str = ""

                @start()
                @human_feedback(
                    message="Approve?",
                    emit=["approved", "rejected"],
                    llm="gpt-4o-mini",
                )
                def review(self):
                    return "content"

                @listen("approved")
                def handle_approved(self):
                    self.result_path = "approved"
                    return "Approved!"

                @listen("rejected")
                def handle_rejected(self):
                    self.result_path = "rejected"
                    return "Rejected!"

            context = PendingFeedbackContext(
                flow_id="route-test-123",
                flow_class="test.TestFlow",
                method_name="review",
                method_output="content",
                message="Approve?",
                emit=["approved", "rejected"],
                llm="gpt-4o-mini",
            )
            persistence.save_pending_feedback(
                flow_uuid="route-test-123",
                context=context,
                state_data={"id": "route-test-123"},
            )

            flow = TestFlow.from_pending("route-test-123", persistence)

            with patch.object(flow, "_collapse_to_outcome", return_value="approved"):
                result = flow.resume("yes, this looks great")

            assert flow.last_human_feedback.outcome == "approved"
            assert flow.result_path == "approved"

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_terminal_resume_with_emit_returns_method_output(
        self, mock_emit: MagicMock
    ) -> None:
        """Terminal resumed emit methods return the original method output."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)
            method_output = {"content": "original content", "status": "ready"}

            class TestFlow(Flow):
                @start()
                @human_feedback(
                    message="Approve?",
                    emit=["approved", "rejected"],
                    llm="gpt-4o-mini",
                )
                def review(self):
                    return method_output

            context = PendingFeedbackContext(
                flow_id="terminal-route-test-123",
                flow_class="test.TestFlow",
                method_name="review",
                method_output=method_output,
                message="Approve?",
                emit=["approved", "rejected"],
                llm="gpt-4o-mini",
            )
            persistence.save_pending_feedback(
                flow_uuid="terminal-route-test-123",
                context=context,
                state_data={"id": "terminal-route-test-123"},
            )

            flow = TestFlow.from_pending("terminal-route-test-123", persistence)

            with patch.object(flow, "_collapse_to_outcome", return_value="approved"):
                result = flow.resume("yes, this looks great")

            assert result == method_output
            assert flow.method_outputs == [method_output]
            assert flow.last_human_feedback.outcome == "approved"

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_resume_records_method_output_before_downstream_listeners(
        self, mock_emit: MagicMock
    ) -> None:
        """Downstream listeners can read outputs from the resumed method."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestFlow(Flow):
                @start()
                @human_feedback(message="Review:")
                def review(self):
                    return "generated content"

                @listen(review)
                def downstream(self, result):
                    self.state["seen_outputs"] = self.method_outputs
                    return f"downstream:{result.output}"

            context = PendingFeedbackContext(
                flow_id="listener-output-test-123",
                flow_class="test.TestFlow",
                method_name="review",
                method_output="generated content",
                message="Review:",
            )
            persistence.save_pending_feedback(
                flow_uuid="listener-output-test-123",
                context=context,
                state_data={"id": "listener-output-test-123"},
            )

            flow = TestFlow.from_pending("listener-output-test-123", persistence)
            result = flow.resume("looks good")

            assert result == "downstream:generated content"
            assert len(flow.state["seen_outputs"]) == 1
            seen_output = flow.state["seen_outputs"][0]
            assert isinstance(seen_output, HumanFeedbackResult)
            assert seen_output.output == "generated content"
            assert seen_output.feedback == "looks good"


# Integration Tests with @human_feedback decorator


class TestAsyncHumanFeedbackIntegration:
    """Integration tests for async human feedback with decorator."""

    def test_decorator_with_provider_parameter(self) -> None:
        """Test that decorator accepts provider parameter."""

        class MockProvider:
            def request_feedback(
                self, context: PendingFeedbackContext, flow: Flow
            ) -> str:
                raise HumanFeedbackPending(context=context)

        class TestFlow(Flow):
            @start()
            @human_feedback(
                message="Review:",
                provider=MockProvider(),
            )
            def review(self):
                return "content"

        flow = TestFlow()
        method = getattr(flow, "review")
        assert hasattr(method, "__human_feedback_config__")
        assert method.__human_feedback_config__.provider is not None

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_async_provider_pauses_flow(self, mock_emit: MagicMock) -> None:
        """Test that async provider pauses flow execution."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            class PausingProvider:
                def __init__(self, persistence: SQLiteFlowPersistence):
                    self.persistence = persistence

                def request_feedback(
                    self, context: PendingFeedbackContext, flow: Flow
                ) -> str:
                    self.persistence.save_pending_feedback(
                        flow_uuid=context.flow_id,
                        context=context,
                        state_data=flow.state if isinstance(flow.state, dict) else flow.state.model_dump(),
                    )
                    raise HumanFeedbackPending(
                        context=context,
                        callback_info={"saved": True},
                    )

            class TestFlow(Flow):
                @start()
                @human_feedback(
                    message="Review:",
                    provider=PausingProvider(persistence),
                )
                def generate(self):
                    return "generated content"

            flow = TestFlow(persistence=persistence)

            # kickoff now returns HumanFeedbackPending instead of raising it
            result = flow.kickoff()

            assert isinstance(result, HumanFeedbackPending)
            assert result.callback_info["saved"] is True

            flow_id = result.context.flow_id

            persisted = persistence.load_pending_feedback(flow_id)
            assert persisted is not None

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_full_async_flow_cycle(self, mock_emit: MagicMock) -> None:
        """Test complete async flow: start -> pause -> resume."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            flow_id_holder: list[str] = []

            class SaveAndPauseProvider:
                def __init__(self, persistence: SQLiteFlowPersistence):
                    self.persistence = persistence

                def request_feedback(
                    self, context: PendingFeedbackContext, flow: Flow
                ) -> str:
                    flow_id_holder.append(context.flow_id)
                    self.persistence.save_pending_feedback(
                        flow_uuid=context.flow_id,
                        context=context,
                        state_data=flow.state if isinstance(flow.state, dict) else flow.state.model_dump(),
                    )
                    raise HumanFeedbackPending(context=context)

            class ReviewFlow(Flow):
                processed_feedback: str = ""

                @start()
                @human_feedback(
                    message="Review this content:",
                    provider=SaveAndPauseProvider(persistence),
                )
                def generate(self):
                    return "AI generated content"

                @listen(generate)
                def process(self, feedback_result):
                    self.processed_feedback = feedback_result.feedback
                    return f"Final: {feedback_result.feedback}"

            flow1 = ReviewFlow(persistence=persistence)
            result = flow1.kickoff()

            # kickoff now returns HumanFeedbackPending instead of raising it
            assert isinstance(result, HumanFeedbackPending)
            assert len(flow_id_holder) == 1
            paused_flow_id = flow_id_holder[0]

            flow2 = ReviewFlow.from_pending(paused_flow_id, persistence)
            result = flow2.resume("This is my feedback")

            assert flow2.last_human_feedback.feedback == "This is my feedback"
            assert flow2.processed_feedback == "This is my feedback"


# Edge Case Tests


class TestAutoPersistence:
    """Tests for automatic persistence when no persistence is provided."""

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_auto_persistence_when_none_provided(self, mock_emit: MagicMock) -> None:
        """Test that persistence is auto-created when HumanFeedbackPending is raised."""

        class PausingProvider:
            def request_feedback(
                self, context: PendingFeedbackContext, flow: Flow
            ) -> str:
                raise HumanFeedbackPending(
                    context=context,
                    callback_info={"paused": True},
                )

        class TestFlow(Flow):
            @start()
            @human_feedback(
                message="Review:",
                provider=PausingProvider(),
            )
            def generate(self):
                return "content"

        flow = TestFlow()
        assert flow.persistence is None

        # kickoff should auto-create persistence when HumanFeedbackPending is raised
        result = flow.kickoff()

        assert isinstance(result, HumanFeedbackPending)

        # Persistence should have been auto-created
        assert flow.persistence is not None

        flow_id = result.context.flow_id
        loaded = flow.persistence.load_pending_feedback(flow_id)
        assert loaded is not None


class TestCollapseToOutcomeJsonParsing:
    """Tests for _collapse_to_outcome JSON parsing edge cases."""

    def test_json_string_response_is_parsed(self) -> None:
        """Test that JSON string response from LLM is correctly parsed."""
        flow = Flow()

        with patch("crewai.llm.LLM") as MockLLM:
            mock_llm = MagicMock()
            # Simulate LLM returning JSON string (the bug we fixed)
            mock_llm.call.return_value = '{"outcome": "approved"}'
            MockLLM.return_value = mock_llm

            result = flow._collapse_to_outcome(
                feedback="I approve this",
                outcomes=["approved", "rejected"],
                llm="gpt-4o-mini",
            )

        assert result == "approved"

    def test_plain_string_response_is_matched(self) -> None:
        """Test that plain string response is correctly matched."""
        flow = Flow()

        with patch("crewai.llm.LLM") as MockLLM:
            mock_llm = MagicMock()
            # Simulate LLM returning plain outcome string
            mock_llm.call.return_value = "rejected"
            MockLLM.return_value = mock_llm

            result = flow._collapse_to_outcome(
                feedback="This is not good",
                outcomes=["approved", "rejected"],
                llm="gpt-4o-mini",
            )

        assert result == "rejected"

    def test_invalid_json_falls_back_to_matching(self) -> None:
        """Test that invalid JSON falls back to string matching."""
        flow = Flow()

        with patch("crewai.llm.LLM") as MockLLM:
            mock_llm = MagicMock()
            mock_llm.call.return_value = "{invalid json but says approved"
            MockLLM.return_value = mock_llm

            result = flow._collapse_to_outcome(
                feedback="looks good",
                outcomes=["approved", "rejected"],
                llm="gpt-4o-mini",
            )

        assert result == "approved"

    def test_json_without_outcome_raises(self) -> None:
        """Parsed JSON missing a usable outcome fails closed."""
        from crewai.flow.human_feedback import HumanFeedbackCollapseError

        flow = Flow()

        with patch("crewai.llm.LLM") as MockLLM:
            mock_llm = MagicMock()
            mock_llm.call.return_value = '{"foo": "bar"}'
            MockLLM.return_value = mock_llm

            with pytest.raises(HumanFeedbackCollapseError, match="Could not match"):
                flow._collapse_to_outcome(
                    feedback="looks good",
                    outcomes=["approved", "rejected"],
                    llm="gpt-4o-mini",
                )

    def test_non_object_json_does_not_attribute_error(self) -> None:
        """JSON that is not an object is matched as raw text, not parsed.get."""
        from crewai.flow.human_feedback import HumanFeedbackCollapseError

        flow = Flow()

        with patch("crewai.llm.LLM") as MockLLM:
            mock_llm = MagicMock()
            mock_llm.call.return_value = "null"
            MockLLM.return_value = mock_llm

            with pytest.raises(HumanFeedbackCollapseError, match="Could not match"):
                flow._collapse_to_outcome(
                    feedback="looks good",
                    outcomes=["approved", "rejected"],
                    llm="gpt-4o-mini",
                )

    def test_llm_exception_falls_back_to_simple_prompting(self) -> None:
        """Test that LLM exception triggers fallback to simple prompting."""
        flow = Flow()

        with patch("crewai.llm.LLM") as MockLLM:
            mock_llm = MagicMock()
            # First call raises, second call succeeds (fallback)
            mock_llm.call.side_effect = [
                Exception("Structured output failed"),
                "approved",
            ]
            MockLLM.return_value = mock_llm

            result = flow._collapse_to_outcome(
                feedback="I approve",
                outcomes=["approved", "rejected"],
                llm="gpt-4o-mini",
            )

        assert result == "approved"
        # Verify it was called twice (initial + fallback)
        assert mock_llm.call.call_count == 2


class TestLLMObjectPreservedInContext:
    """Tests that BaseLLM objects have their model string preserved in PendingFeedbackContext."""

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_basellm_object_model_string_survives_roundtrip(self, mock_emit: MagicMock) -> None:
        """Test that when llm is a BaseLLM object, its model string is stored in context
        so that outcome collapsing works after async pause/resume.

        This is the exact bug: locally the sync path keeps the LLM object in memory,
        but in production the async path serializes the context and the LLM object was
        discarded (stored as None), causing resume to skip classification and always
        fall back to emit[0].
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            from crewai.llm import LLM
            mock_llm_obj = LLM(
                model="llama3",
                provider="ollama",
                base_url="http://localhost:11434",
            )

            class PausingProvider:
                def __init__(self, persistence: SQLiteFlowPersistence):
                    self.persistence = persistence
                    self.captured_context: PendingFeedbackContext | None = None

                def request_feedback(
                    self, context: PendingFeedbackContext, flow: Flow
                ) -> str:
                    self.captured_context = context
                    self.persistence.save_pending_feedback(
                        flow_uuid=context.flow_id,
                        context=context,
                        state_data=flow.state if isinstance(flow.state, dict) else flow.state.model_dump(),
                    )
                    raise HumanFeedbackPending(context=context)

            provider = PausingProvider(persistence)

            class TestFlow(Flow):
                result_path: str = ""

                @start()
                @human_feedback(
                    message="Approve?",
                    emit=["needs_changes", "approved"],
                    llm=mock_llm_obj,
                    default_outcome="approved",
                    provider=provider,
                )
                def review(self):
                    return "content for review"

                @listen("approved")
                def handle_approved(self):
                    self.result_path = "approved"
                    return "Approved!"

                @listen("needs_changes")
                def handle_changes(self):
                    self.result_path = "needs_changes"
                    return "Changes needed"

            flow1 = TestFlow(persistence=persistence)
            result = flow1.kickoff()
            assert isinstance(result, HumanFeedbackPending)

            assert provider.captured_context is not None
            assert isinstance(provider.captured_context.llm, dict)
            assert provider.captured_context.llm["model"] == "ollama/llama3"

            flow_id = result.context.flow_id
            loaded = persistence.load_pending_feedback(flow_id)
            assert loaded is not None
            _, loaded_context = loaded
            assert isinstance(loaded_context.llm, dict)
            assert loaded_context.llm["model"] == "ollama/llama3"

            flow2 = TestFlow.from_pending(flow_id, persistence)
            assert flow2._pending_feedback_context is not None
            assert isinstance(flow2._pending_feedback_context.llm, dict)
            assert flow2._pending_feedback_context.llm["model"] == "ollama/llama3"

            with patch.object(flow2, "_collapse_to_outcome", return_value="approved") as mock_collapse:
                flow2.resume("this looks good, proceed!")

            # The key assertion: _collapse_to_outcome was called (not skipped due to llm=None)
            mock_collapse.assert_called_once()
            call_kwargs = mock_collapse.call_args
            assert call_kwargs.kwargs["feedback"] == "this looks good, proceed!"
            assert call_kwargs.kwargs["outcomes"] == ["needs_changes", "approved"]
            # LLM should be a live object (from _human_feedback_llm) or reconstructed, not None
            assert call_kwargs.kwargs["llm"] is not None
            assert getattr(call_kwargs.kwargs["llm"], "model", None) == "llama3"
            assert flow2.last_human_feedback.outcome == "approved"
            assert flow2.result_path == "approved"

    def test_string_llm_still_works(self) -> None:
        """Test that passing llm as a string still works correctly."""
        context = PendingFeedbackContext(
            flow_id="str-llm-test",
            flow_class="test.Flow",
            method_name="review",
            method_output="output",
            message="Review:",
            emit=["approved", "rejected"],
            llm="gpt-4o-mini",
        )

        serialized = context.to_dict()
        restored = PendingFeedbackContext.from_dict(serialized)
        assert restored.llm == "gpt-4o-mini"

    def test_none_llm_when_no_model_attr(self) -> None:
        """Test that llm is None when object has no model attribute."""
        from crewai.flow.human_feedback import _serialize_llm_for_context

        mock_obj = MagicMock(spec=[])
        assert _serialize_llm_for_context(mock_obj) is None

    def test_provider_prefix_added_to_bare_model(self) -> None:
        """Test that provider prefix is added when model has no slash."""
        from crewai.flow.human_feedback import _serialize_llm_for_context
        from crewai.llm import LLM

        llm = LLM(
            model="llama3",
            provider="ollama",
            base_url="http://localhost:11434",
        )
        result = _serialize_llm_for_context(llm)
        assert isinstance(result, dict)
        assert result["model"] == "ollama/llama3"

    def test_provider_prefix_not_doubled_when_already_present(self) -> None:
        """Test that provider prefix is not added when model already has a slash."""
        from crewai.flow.human_feedback import _serialize_llm_for_context
        from crewai.llm import LLM

        llm = LLM(model="ollama/llama3", base_url="http://localhost:11434")
        result = _serialize_llm_for_context(llm)
        assert isinstance(result, dict)
        assert result["model"] == "ollama/llama3"

    def test_no_provider_attr_falls_back_to_bare_model(self) -> None:
        """Test that objects without to_config_dict fall back to model string."""
        from crewai.flow.human_feedback import _serialize_llm_for_context

        mock_obj = MagicMock(spec=[])
        mock_obj.model = "gpt-4o-mini"
        assert _serialize_llm_for_context(mock_obj) == "gpt-4o-mini"


class TestAsyncHumanFeedbackEdgeCases:
    """Edge case tests for async human feedback."""

    def test_pending_context_with_complex_output(self) -> None:
        """Test context with complex nested output."""
        complex_output = {
            "items": [{"id": 1, "name": "Item 1"}, {"id": 2, "name": "Item 2"}],
            "metadata": {"total": 2, "page": 1},
            "nested": {"deep": {"value": "test"}},
        }

        context = PendingFeedbackContext(
            flow_id="complex-test",
            flow_class="test.Flow",
            method_name="method",
            method_output=complex_output,
            message="Review:",
        )

        # Serialize and deserialize
        serialized = context.to_dict()
        json_str = json.dumps(serialized)
        restored = PendingFeedbackContext.from_dict(json.loads(json_str))

        assert restored.method_output == complex_output

    def test_empty_feedback_uses_default_outcome(self) -> None:
        """Test that empty feedback uses default outcome during resume."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestFlow(Flow):
                @start()
                def generate(self):
                    return "content"

            context = PendingFeedbackContext(
                flow_id="default-test",
                flow_class="test.Flow",
                method_name="generate",
                method_output="content",
                message="Review:",
                emit=["approved", "rejected"],
                default_outcome="approved",
                llm="gpt-4o-mini",
            )
            persistence.save_pending_feedback(
                flow_uuid="default-test",
                context=context,
                state_data={"id": "default-test"},
            )

            flow = TestFlow.from_pending("default-test", persistence)

            with patch("crewai.flow.runtime.crewai_event_bus.emit"):
                result = flow.resume("")

            assert flow.last_human_feedback.outcome == "approved"

    def test_resume_without_feedback_uses_default(self) -> None:
        """Test that resume() can be called without feedback argument."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestFlow(Flow):
                @start()
                def step(self):
                    return "output"

            context = PendingFeedbackContext(
                flow_id="no-feedback-test",
                flow_class="TestFlow",
                method_name="step",
                method_output="test output",
                message="Review:",
                emit=["approved", "rejected"],
                default_outcome="approved",
                llm="gpt-4o-mini",
            )
            persistence.save_pending_feedback(
                flow_uuid="no-feedback-test",
                context=context,
                state_data={"id": "no-feedback-test"},
            )

            flow = TestFlow.from_pending("no-feedback-test", persistence)

            with patch("crewai.flow.runtime.crewai_event_bus.emit"):
                result = flow.resume()

            assert flow.last_human_feedback.outcome == "approved"
            assert flow.last_human_feedback.feedback == ""




class TestResumeLLMFromSerializedContext:
    """Resume rebuilds the collapse LLM from the serialized context alone."""

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_resume_builds_llm_from_serialized_context(
        self, mock_emit: MagicMock
    ) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test_flows.db")
            persistence = SQLiteFlowPersistence(db_path)

            class TestFlow(Flow):
                @start()
                @human_feedback(
                    message="Approve?",
                    emit=["approved", "rejected"],
                    llm="gpt-4o-mini",
                )
                def review(self):
                    return "content"

            context = PendingFeedbackContext(
                flow_id="fallback-test",
                flow_class="TestFlow",
                method_name="review",
                method_output="content",
                message="Approve?",
                emit=["approved", "rejected"],
                llm="gpt-4o-mini",
            )
            persistence.save_pending_feedback(
                flow_uuid="fallback-test",
                context=context,
                state_data={"id": "fallback-test"},
            )

            flow = TestFlow.from_pending("fallback-test", persistence)

            captured_llm = []

            def capture_llm(feedback, outcomes, llm):
                captured_llm.append(llm)
                return "approved"

            with patch.object(flow, "_collapse_to_outcome", side_effect=capture_llm):
                flow.resume("looks good!")

            assert len(captured_llm) == 1
            from crewai.llms.base_llm import BaseLLM as BaseLLMClass
            assert isinstance(captured_llm[0], BaseLLMClass)
            assert captured_llm[0].model == "gpt-4o-mini"


# learn=True on resumed feedback


def _pause(tmpdir: str, flow_cls: type[Flow], flow_id: str, **context: Any) -> Flow:
    """Persist a pending review for ``flow_cls.draft`` and restore it, as AMP does."""
    persistence = SQLiteFlowPersistence(os.path.join(tmpdir, "flows.db"))
    persistence.save_pending_feedback(
        flow_uuid=flow_id,
        context=PendingFeedbackContext(
            flow_id=flow_id,
            flow_class=f"test.{flow_cls.__name__}",
            method_name="draft",
            method_output="reviewed draft",
            message="Review:",
            llm="gpt-4o-mini",
            **context,
        ),
        state_data={"id": flow_id},
    )
    flow = flow_cls.from_pending(flow_id, persistence)
    flow.memory = MagicMock()
    flow.memory.recall.return_value = []
    return flow


def _distill_llm(*responses: Any) -> MagicMock:
    llm = MagicMock()
    llm.supports_function_calling.return_value = True
    llm.call.side_effect = list(responses)
    return llm


class TestLearnOnResume:
    """A reply that resumes a paused flow teaches lessons like an in-run reply."""

    def test_resume_stores_lessons_distilled_from_the_reply(self) -> None:
        from crewai.flow.human_feedback import DistilledLessons

        class LearnFlow(Flow):
            @start()
            @human_feedback(message="Review:", llm="gpt-4o-mini", learn=True)
            def draft(self):
                return "draft"

        with tempfile.TemporaryDirectory() as tmpdir:
            flow = _pause(tmpdir, LearnFlow, "learn-resume-1")
            llm = _distill_llm(DistilledLessons(lessons=["Cite a source for every claim"]))
            with patch("crewai.llm.LLM", return_value=llm):
                flow.resume("Always cite your sources")

        flow.memory.remember_many.assert_called_once_with(
            ["Cite a source for every claim"], source="hitl"
        )
        distill_prompt = llm.call.call_args.args[0][1]["content"]
        assert "reviewed draft" in distill_prompt
        assert "Always cite your sources" in distill_prompt
        assert flow.last_human_feedback.feedback == "Always cite your sources"

    def test_resume_async_stores_lessons(self) -> None:
        import asyncio

        from crewai.flow.human_feedback import DistilledLessons

        class LearnFlow(Flow):
            @start()
            @human_feedback(message="Review:", llm="gpt-4o-mini", learn=True)
            def draft(self):
                return "draft"

        with tempfile.TemporaryDirectory() as tmpdir:
            flow = _pause(tmpdir, LearnFlow, "learn-resume-async")
            llm = _distill_llm(DistilledLessons(lessons=["Keep intros under 50 words"]))
            with patch("crewai.llm.LLM", return_value=llm):
                asyncio.run(flow.resume_async("The intro is too long"))

        flow.memory.remember_many.assert_called_once_with(
            ["Keep intros under 50 words"], source="hitl"
        )

    def test_resume_routes_on_the_reply_and_stores_lessons(self) -> None:
        from crewai.flow.human_feedback import DistilledLessons

        class RoutedFlow(Flow):
            published: str = ""

            @start()
            @human_feedback(
                message="Review:",
                emit=["approved", "needs_revision"],
                llm="gpt-4o-mini",
                learn=True,
            )
            def draft(self):
                return "draft"

            @listen("approved")
            def publish(self):
                self.published = self.last_human_feedback.output

        with tempfile.TemporaryDirectory() as tmpdir:
            flow = _pause(
                tmpdir, RoutedFlow, "learn-resume-emit", emit=["approved", "needs_revision"]
            )
            llm = _distill_llm(DistilledLessons(lessons=["Prefer active voice"]))
            with (
                patch.object(flow, "_collapse_to_outcome", return_value="approved"),
                patch("crewai.llm.LLM", return_value=llm),
            ):
                flow.resume("Approved, but prefer active voice next time")

        assert flow.published == "reviewed draft"
        flow.memory.remember_many.assert_called_once_with(
            ["Prefer active voice"], source="hitl"
        )

    def test_resume_stores_lessons_under_the_configured_source(self) -> None:
        from crewai.flow.human_feedback import DistilledLessons

        class SourcedFlow(Flow):
            @start()
            @human_feedback(
                message="Review:",
                llm="gpt-4o-mini",
                learn=True,
                learn_source="editorial",
            )
            def draft(self):
                return "draft"

        with tempfile.TemporaryDirectory() as tmpdir:
            flow = _pause(tmpdir, SourcedFlow, "learn-resume-source")
            llm = _distill_llm(DistilledLessons(lessons=["Use the house style guide"]))
            with patch("crewai.llm.LLM", return_value=llm):
                flow.resume("Follow the house style")

        assert flow.memory.remember_many.call_args.kwargs == {"source": "editorial"}

    def test_resume_with_empty_reply_stores_nothing(self) -> None:
        class LearnFlow(Flow):
            @start()
            @human_feedback(message="Review:", llm="gpt-4o-mini", learn=True)
            def draft(self):
                return "draft"

        with tempfile.TemporaryDirectory() as tmpdir:
            flow = _pause(tmpdir, LearnFlow, "learn-resume-empty")
            llm = _distill_llm()
            with patch("crewai.llm.LLM", return_value=llm):
                flow.resume("")

        llm.call.assert_not_called()
        flow.memory.remember_many.assert_not_called()

    def test_resume_without_learn_leaves_memory_untouched(self) -> None:
        class PlainFlow(Flow):
            @start()
            @human_feedback(message="Review:", llm="gpt-4o-mini")
            def draft(self):
                return "draft"

        with tempfile.TemporaryDirectory() as tmpdir:
            flow = _pause(tmpdir, PlainFlow, "learn-resume-off")
            llm = _distill_llm()
            with patch("crewai.llm.LLM", return_value=llm):
                flow.resume("Always cite your sources")

        llm.call.assert_not_called()
        flow.memory.remember_many.assert_not_called()

    def test_failed_distillation_still_completes_the_resume(self) -> None:
        class LearnFlow(Flow):
            @start()
            @human_feedback(message="Review:", llm="gpt-4o-mini", learn=True)
            def draft(self):
                return "draft"

        with tempfile.TemporaryDirectory() as tmpdir:
            flow = _pause(tmpdir, LearnFlow, "learn-resume-lenient")
            llm = _distill_llm(RuntimeError("distillation model unavailable"))
            with patch("crewai.llm.LLM", return_value=llm):
                flow.resume("Always cite your sources")

        assert flow.last_human_feedback.feedback == "Always cite your sources"
        flow.memory.remember_many.assert_not_called()

    def test_strict_distillation_failure_can_be_retried_cleanly(self) -> None:
        class StrictFlow(Flow):
            @start()
            @human_feedback(
                message="Review:", llm="gpt-4o-mini", learn=True, learn_strict=True
            )
            def draft(self):
                return "draft"

        from crewai.flow.human_feedback import DistilledLessons

        with tempfile.TemporaryDirectory() as tmpdir:
            flow = _pause(tmpdir, StrictFlow, "learn-resume-strict")
            llm = _distill_llm(
                RuntimeError("distillation model unavailable"),
                DistilledLessons(lessons=["Cite a source for every claim"]),
            )
            with patch("crewai.llm.LLM", return_value=llm):
                with pytest.raises(
                    RuntimeError, match="distillation model unavailable"
                ):
                    flow.resume("Always cite your sources")

                assert (
                    flow.persistence.load_pending_feedback("learn-resume-strict")
                    is not None
                )
                assert flow.human_feedback_history == []
                assert flow.last_human_feedback is None
                flow.memory.remember_many.assert_not_called()

                flow.resume("Always cite your sources")

        assert [r.feedback for r in flow.human_feedback_history] == [
            "Always cite your sources"
        ]
        flow.memory.remember_many.assert_called_once_with(
            ["Cite a source for every claim"], source="hitl"
        )

    def test_retry_after_a_failed_completion_offers_the_lessons_again(self) -> None:
        # Lessons are stored before the review is durably completed, which strict
        # mode needs, so a retry after a later persistence failure stores them again
        # and memory consolidation absorbs the repeat.
        from crewai.flow.human_feedback import DistilledLessons

        class LearnFlow(Flow):
            @start()
            @human_feedback(message="Review:", llm="gpt-4o-mini", learn=True)
            def draft(self):
                return "draft"

        lesson = ["Cite a source for every claim"]
        with tempfile.TemporaryDirectory() as tmpdir:
            flow = _pause(tmpdir, LearnFlow, "learn-resume-retry")
            persistence = flow.persistence
            with (
                patch(
                    "crewai.llm.LLM",
                    return_value=_distill_llm(DistilledLessons(lessons=lesson)),
                ),
                patch.object(
                    SQLiteFlowPersistence,
                    "clear_pending_feedback",
                    side_effect=RuntimeError("database is locked"),
                ),
                pytest.raises(RuntimeError, match="database is locked"),
            ):
                flow.resume("Always cite your sources")

            flow.memory.remember_many.assert_called_once_with(lesson, source="hitl")
            assert persistence.load_pending_feedback("learn-resume-retry") is not None

            retried = LearnFlow.from_pending("learn-resume-retry", persistence)
            retried.memory = MagicMock()
            with patch(
                "crewai.llm.LLM",
                return_value=_distill_llm(DistilledLessons(lessons=lesson)),
            ):
                retried.resume("Always cite your sources")

            retried.memory.remember_many.assert_called_once_with(lesson, source="hitl")
            assert persistence.load_pending_feedback("learn-resume-retry") is None

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_resumed_pydantic_output_arrives_as_a_dict(self, mock_emit: MagicMock) -> None:
        # The pending review is persisted as JSON, so the docs and the
        # HumanFeedbackResult.output docstring say a model comes back as a dict.
        class Draft(BaseModel):
            title: str

        with tempfile.TemporaryDirectory() as tmpdir:
            persistence = SQLiteFlowPersistence(os.path.join(tmpdir, "flows.db"))

            class PauseProvider:
                def request_feedback(
                    self, context: PendingFeedbackContext, flow: Flow
                ) -> str:
                    persistence.save_pending_feedback(
                        flow_uuid=context.flow_id,
                        context=context,
                        state_data=flow.state
                        if isinstance(flow.state, dict)
                        else flow.state.model_dump(),
                    )
                    raise HumanFeedbackPending(context=context)

            class DraftFlow(Flow):
                @start()
                @human_feedback(message="Review:", provider=PauseProvider())
                def draft(self):
                    return Draft(title="Launch day")

            pending = DraftFlow(persistence=persistence).kickoff()
            assert isinstance(pending.context.method_output, Draft)

            resumed = DraftFlow.from_pending(pending.context.flow_id, persistence)
            resumed.resume("looks good")

        assert resumed.last_human_feedback.output == {"title": "Launch day"}

    @patch("crewai.flow.runtime.crewai_event_bus.emit")
    def test_reply_after_a_paused_kickoff_is_learned(self, mock_emit: MagicMock) -> None:
        from crewai.flow.human_feedback import DistilledLessons

        with tempfile.TemporaryDirectory() as tmpdir:
            persistence = SQLiteFlowPersistence(os.path.join(tmpdir, "flows.db"))

            class EmailProvider:
                def request_feedback(
                    self, context: PendingFeedbackContext, flow: Flow
                ) -> str:
                    persistence.save_pending_feedback(
                        flow_uuid=context.flow_id,
                        context=context,
                        state_data=flow.state
                        if isinstance(flow.state, dict)
                        else flow.state.model_dump(),
                    )
                    raise HumanFeedbackPending(context=context)

            class ReviewFlow(Flow):
                @start()
                @human_feedback(
                    message="Review:",
                    llm="gpt-4o-mini",
                    learn=True,
                    provider=EmailProvider(),
                )
                def draft(self):
                    return "first draft"

            paused = ReviewFlow(persistence=persistence)
            paused.memory = MagicMock()
            paused.memory.recall.return_value = []
            pending = paused.kickoff()
            assert isinstance(pending, HumanFeedbackPending)
            paused.memory.remember_many.assert_not_called()

            resumed = ReviewFlow.from_pending(pending.context.flow_id, persistence)
            resumed.memory = MagicMock()
            llm = _distill_llm(DistilledLessons(lessons=["Lead with the customer outcome"]))
            with patch("crewai.llm.LLM", return_value=llm):
                resumed.resume("Lead with what the customer gets")

        resumed.memory.remember_many.assert_called_once_with(
            ["Lead with the customer outcome"], source="hitl"
        )
        assert "first draft" in llm.call.call_args.args[0][1]["content"]


# Resuming a routed review dispatches the reviewed method's own completion


_WAIT_SECONDS = 10.0


@dataclass
class _Phase:
    """What ran during one phase of a flow run: the kickoff, or one resume.

    ``seen`` holds, per method, the flow's ``method_outputs`` as each of its runs
    found them on entry; ``method_outputs`` is the flow's list when the phase
    ended, where a helper records it."""

    events: list[tuple[str, str]]
    args: dict[str, list[Any]]
    seen: dict[str, list[list[Any]]] = field(default_factory=dict)
    method_outputs: list[Any] = field(default_factory=list)

    @property
    def counts(self) -> Counter[str]:
        return Counter(name for kind, name in self.events if kind == "start")

    def ends(self, name: str) -> int:
        return sum(1 for kind, n in self.events if kind == "end" and n == name)


class _Trace:
    """Thread-safe record of method bodies that start and end, their arguments,
    and the method outputs they find."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[tuple[str, str]] = []
        self._args: dict[str, list[Any]] = {}
        self._seen: dict[str, list[list[Any]]] = {}

    def enter(self, name: str, *arg: Any) -> None:
        with self._lock:
            self._events.append(("start", name))
            if arg:
                self._args.setdefault(name, []).append(arg[0])

    def leave(self, name: str) -> None:
        with self._lock:
            self._events.append(("end", name))

    def run(self, name: str, *arg: Any) -> None:
        self.enter(name, *arg)
        self.leave(name)

    def saw(self, name: str, method_outputs: list[Any]) -> None:
        with self._lock:
            self._seen.setdefault(name, []).append(list(method_outputs))

    def take(self) -> _Phase:
        with self._lock:
            phase = _Phase(
                list(self._events),
                {k: list(v) for k, v in self._args.items()},
                {k: list(v) for k, v in self._seen.items()},
            )
            self._events.clear()
            self._args.clear()
            self._seen.clear()
        return phase


def _totals(*phases: _Phase) -> Counter[str]:
    total: Counter[str] = Counter()
    for phase in phases:
        total.update(phase.counts)
    return total


def _assert_same_counts(
    names: tuple[str, ...], inline: _Phase, *paused: _Phase
) -> None:
    expected = {name: inline.counts[name] for name in names}
    actual = {name: _totals(*paused)[name] for name in names}
    assert actual == expected, (
        f"runs across pause and resume {actual} differ from the run answered "
        f"without pausing {expected}"
    )


def _outcome_from_reply(feedback: str, outcomes: Any, llm: Any) -> str:
    """Stand-in for the LLM collapse: the reply is the outcome label."""
    return feedback


def _wait_for_outputs(flow: Flow, *outputs: Any) -> None:
    """Wait until the flow has recorded each output: the methods that return them
    have completed, before the review that waits is answered or paused."""
    deadline = time.monotonic() + _WAIT_SECONDS
    while any(output not in flow.method_outputs for output in outputs):
        if time.monotonic() > deadline:
            raise AssertionError(
                f"outputs {outputs} were not recorded while the review was requested"
            )
        time.sleep(0.005)


class _Gate:
    """Lets ``other_start`` and what it triggers complete while the review is
    requested, before it is answered or paused."""

    def __init__(self) -> None:
        self.requested = threading.Event()

    def wait_for_request(self) -> None:
        if not self.requested.wait(_WAIT_SECONDS):
            raise AssertionError("the review was never requested")

    def wait_for_other_start(self, flow: Flow) -> None:
        self.requested.set()
        _wait_for_outputs(flow, "release-out", "or-other-out")


class _ScriptedProvider:
    """Answers a review from a reply queued for its method, or pauses the flow."""

    def __init__(
        self, replies: dict[str, list[str]] | None = None, gate: _Gate | None = None
    ) -> None:
        self._replies = {name: list(queue) for name, queue in (replies or {}).items()}
        self._gate = gate

    def request_feedback(self, context: PendingFeedbackContext, flow: Flow) -> str:
        if self._gate is not None:
            self._gate.wait_for_other_start(flow)
        queue = self._replies.get(context.method_name)
        if queue:
            return queue.pop(0)
        raise HumanFeedbackPending(context=context)


class _WaitingProvider:
    """Once ``ready(flow)`` returns, answers a review with ``reply``, or pauses the
    flow when there is none."""

    def __init__(self, ready: Callable[[Flow], None], reply: str | None = None) -> None:
        self._ready = ready
        self._reply = reply

    def request_feedback(self, context: PendingFeedbackContext, flow: Flow) -> str:
        self._ready(flow)
        if self._reply is not None:
            return self._reply
        raise HumanFeedbackPending(context=context)


class _KeptContextPersistence(FlowPersistence):
    """Keeps each pending context object exactly as the flow saves it."""

    saved: ClassVar[dict[str, tuple[dict[str, Any], PendingFeedbackContext]]] = {}

    def init_db(self) -> None:
        pass

    def save_state(
        self, flow_uuid: str, method_name: str, state_data: dict[str, Any] | BaseModel
    ) -> None:
        pass

    def load_state(self, flow_uuid: str) -> dict[str, Any] | None:
        return None

    def save_pending_feedback(
        self,
        flow_uuid: str,
        context: PendingFeedbackContext,
        state_data: dict[str, Any] | BaseModel,
    ) -> None:
        data = state_data if isinstance(state_data, dict) else state_data.model_dump()
        _KeptContextPersistence.saved[flow_uuid] = (dict(data), context)

    def load_pending_feedback(
        self, flow_uuid: str
    ) -> tuple[dict[str, Any], PendingFeedbackContext] | None:
        return _KeptContextPersistence.saved.get(flow_uuid)

    def clear_pending_feedback(self, flow_uuid: str) -> None:
        _KeptContextPersistence.saved.pop(flow_uuid, None)


def _review(provider: _ScriptedProvider | _WaitingProvider, *emit: str) -> Any:
    return human_feedback(
        message="Review:", emit=list(emit), llm="gpt-4o-mini", provider=provider
    )


# What the completion of the reviewed method `draft` triggers, and what its outcome
# label "approved" triggers, in the flow built by `_wide_review_flow`.
_DRAFT_SIDE = (
    "audit",
    "audit_child",
    "triage",
    "after_triage",
    "or_m_never",
    "combine",
)
_OUTCOME_SIDE = ("publish", "and_m_outcome", "and_other_outcome")
# Listeners and joins on the reviewed method's side that also record the method
# outputs they find.
_OUTPUT_READERS = ("audit", "audit_child", "triage", "after_triage", "combine")
# What `seed`, in the listener shape, returns: a JSON map.
_SEED_OUTPUT: dict[str, Any] = {"seed": [1, "two", None]}


def _wide_review_flow(
    shape: str, provider: _ScriptedProvider, gate: _Gate, trace: _Trace
) -> type[Flow]:
    """A routed review `draft`, a `@start` or a `@listen(seed)`, whose completion
    triggers a listener chain, a router, `or_` and `and_` joins; `other_start`
    and its listeners complete while `draft` is being reviewed. Joins below the
    outcome label, and joins with a member that never completes, run or wait as
    on any other run."""
    review = _review(provider, "approved", "rejected")

    class WideReviewFlow(Flow):
        if shape == "start":

            @start()
            @review
            def draft(self) -> str:
                trace.run("draft")
                return "draft-out"

        else:

            @start()
            def seed(self) -> dict[str, Any]:
                trace.run("seed")
                return dict(_SEED_OUTPUT)

            @listen(seed)
            @review
            def draft(self) -> str:
                trace.run("draft")
                return "draft-out"

        @start()
        def other_start(self) -> str:
            trace.enter("other_start")
            gate.wait_for_request()
            trace.leave("other_start")
            return "other-out"

        @listen(other_start)
        def release(self) -> str:
            trace.run("release")
            return "release-out"

        @listen(draft)
        def audit(self, result: Any) -> str:
            trace.saw("audit", self.method_outputs)
            trace.run("audit", result)
            return "audit-out"

        @listen(audit)
        def audit_child(self) -> str:
            trace.saw("audit_child", self.method_outputs)
            trace.run("audit_child")
            return "audit-child-out"

        @router(draft)
        def triage(self, result: Any) -> str:
            trace.saw("triage", self.method_outputs)
            trace.run("triage", result)
            return "triaged"

        @listen("triaged")
        def after_triage(self) -> str:
            trace.saw("after_triage", self.method_outputs)
            trace.run("after_triage")
            return "after-triage-out"

        @listen(or_(draft, "never"))
        def or_m_never(self, result: Any) -> str:
            trace.run("or_m_never", result)
            return "or-never-out"

        @listen(or_(draft, other_start))
        def or_m_other(self) -> str:
            trace.run("or_m_other")
            return "or-other-out"

        @listen(and_(draft, other_start))
        def combine(self) -> str:
            trace.saw("combine", self.method_outputs)
            trace.run("combine")
            return "combine-out"

        @listen(and_(draft, "approved"))
        def and_m_outcome(self) -> str:
            trace.run("and_m_outcome")
            return "and-m-out"

        @listen(and_(other_start, "approved"))
        def and_other_outcome(self) -> str:
            trace.run("and_other_outcome")
            return "and-other-out"

        @listen("approved")
        def publish(self, result: Any) -> str:
            trace.run("publish", result)
            return "publish-out"

        @listen(publish)
        def post(self) -> str:
            trace.run("post")
            return "post-out"

        @listen(and_("approved", publish))
        def j_lbl_down(self) -> str:
            trace.run("j_lbl_down")
            return "j-lbl-down-out"

        @listen(and_(publish, post))
        def j_down(self) -> str:
            trace.run("j_down")
            return "j-down-out"

        @listen(and_(draft, "rejected"))
        def j_no_m(self) -> str:
            trace.run("j_no_m")
            return "j-no-m-out"

        @listen(and_("approved", "never"))
        def j_no_lbl(self) -> str:
            trace.run("j_no_lbl")
            return "j-no-lbl-out"

    return WideReviewFlow


def _wide_review_inline(shape: str) -> _Phase:
    trace, gate = _Trace(), _Gate()
    provider = _ScriptedProvider({"draft": ["approved"]}, gate)
    flow = _wide_review_flow(shape, provider, gate, trace)()
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        flow.kickoff()
    return trace.take()


def _wide_review_restored(shape: str, mode: str, db_path: str) -> tuple[_Phase, _Phase]:
    """Pause at `draft`, restore from SQLite and resume; the kickoff phase also
    holds the kickoff instance's method outputs when it returned the pause."""
    trace, gate = _Trace(), _Gate()
    flow_cls = _wide_review_flow(shape, _ScriptedProvider(gate=gate), gate, trace)
    persistence = SQLiteFlowPersistence(db_path)
    kickoff_flow = flow_cls(persistence=persistence)
    pending = kickoff_flow.kickoff()
    assert isinstance(pending, HumanFeedbackPending)
    kickoff = trace.take()
    kickoff.method_outputs = kickoff_flow.method_outputs

    flow = flow_cls.from_pending(pending.context.flow_id, persistence)
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        if mode == "resume":
            flow.resume("approved")
        else:
            asyncio.run(flow.resume_async("approved"))
    return kickoff, trace.take()


@pytest.mark.parametrize("mode", ["resume", "resume_async"])
@pytest.mark.parametrize("shape", ["start", "listener"])
class TestRoutedReviewResumeDispatch:
    """A restored routed review completes the reviewed method as an answer
    given without pausing does."""

    def test_reviewed_method_listeners_run_on_resume(
        self, shape: str, mode: str, tmp_path: Any
    ) -> None:
        """The reviewed method's listeners, routers and or_ listeners run on resume."""
        inline = _wide_review_inline(shape)
        kickoff, resumed = _wide_review_restored(shape, mode, str(tmp_path / "f.db"))

        _assert_same_counts(
            ("audit", "audit_child", "triage", "after_triage", "or_m_never"),
            inline,
            kickoff,
            resumed,
        )

    def test_outcome_listeners_still_run_on_resume(
        self, shape: str, mode: str, tmp_path: Any
    ) -> None:
        """The outcome label's listeners run on resume, as without pausing."""
        inline = _wide_review_inline(shape)
        kickoff, resumed = _wide_review_restored(shape, mode, str(tmp_path / "f.db"))

        assert kickoff.counts["publish"] == 0
        assert resumed.counts["publish"] == inline.counts["publish"] == 1

    def test_joins_count_members_completed_before_the_pause(
        self, shape: str, mode: str, tmp_path: Any
    ) -> None:
        """Joins count the method, its outcome and members done before the pause."""
        inline = _wide_review_inline(shape)
        kickoff, resumed = _wide_review_restored(shape, mode, str(tmp_path / "f.db"))

        assert kickoff.counts["other_start"] == 1
        _assert_same_counts(
            ("combine", "and_m_outcome", "and_other_outcome"), inline, kickoff, resumed
        )

    def test_joins_below_the_outcome_label_run_as_without_pausing(
        self, shape: str, mode: str, tmp_path: Any
    ) -> None:
        """Joins on the outcome label and its listeners run once, as without
        pausing."""
        inline = _wide_review_inline(shape)
        kickoff, resumed = _wide_review_restored(shape, mode, str(tmp_path / "f.db"))

        assert inline.counts["j_lbl_down"] == inline.counts["j_down"] == 1
        _assert_same_counts(("j_lbl_down", "j_down"), inline, kickoff, resumed)

    def test_joins_with_a_member_that_never_completes_do_not_run(
        self, shape: str, mode: str, tmp_path: Any
    ) -> None:
        """A join waiting on an outcome that was not chosen, or on an event that
        never occurs, does not run, with or without pausing."""
        inline = _wide_review_inline(shape)
        kickoff, resumed = _wide_review_restored(shape, mode, str(tmp_path / "f.db"))

        for name in ("j_no_m", "j_no_lbl"):
            ran = (inline.counts[name], kickoff.counts[name], resumed.counts[name])
            assert ran == (0, 0, 0), name

    def test_or_listener_fired_before_the_pause_does_not_fire_again(
        self, shape: str, mode: str, tmp_path: Any
    ) -> None:
        """An or_ listener that fired before the pause does not fire again on resume."""
        inline = _wide_review_inline(shape)
        kickoff, resumed = _wide_review_restored(shape, mode, str(tmp_path / "f.db"))

        assert kickoff.counts["or_m_other"] == 1
        _assert_same_counts(("or_m_other",), inline, kickoff, resumed)

    def test_reviewed_method_is_not_run_again(
        self, shape: str, mode: str, tmp_path: Any
    ) -> None:
        """Resuming completes the review without running the reviewed method again."""
        inline = _wide_review_inline(shape)
        kickoff, resumed = _wide_review_restored(shape, mode, str(tmp_path / "f.db"))

        assert inline.counts["draft"] == kickoff.counts["draft"] == 1
        assert resumed.counts["draft"] == 0

    def test_listeners_receive_what_they_receive_without_pausing(
        self, shape: str, mode: str, tmp_path: Any
    ) -> None:
        """The method's listeners and routers get the outcome label, as without
        pausing."""
        inline = _wide_review_inline(shape)
        _, resumed = _wide_review_restored(shape, mode, str(tmp_path / "f.db"))

        for name in ("audit", "triage", "or_m_never"):
            assert inline.args[name] == ["approved"]
            assert resumed.args.get(name) == inline.args[name], name

    def test_outcome_listeners_receive_the_feedback_result(
        self, shape: str, mode: str, tmp_path: Any
    ) -> None:
        """The outcome label's listeners get the feedback result, with or without
        pausing."""
        inline = _wide_review_inline(shape)
        _, resumed = _wide_review_restored(shape, mode, str(tmp_path / "f.db"))

        for phase in (inline, resumed):
            (published,) = phase.args["publish"]
            assert isinstance(published, HumanFeedbackResult)
            assert published.outcome == "approved"

    def test_listeners_read_outputs_of_methods_completed_before_the_pause(
        self, shape: str, mode: str, tmp_path: Any
    ) -> None:
        """The method's listeners, routers and joins read the outputs of methods
        that completed before the pause, as without pausing."""
        inline = _wide_review_inline(shape)
        kickoff, resumed = _wide_review_restored(shape, mode, str(tmp_path / "f.db"))

        earlier = kickoff.method_outputs
        assert "release-out" in earlier and "other-out" in earlier, earlier
        assert shape == "start" or _SEED_OUTPUT in earlier, earlier
        for name in _OUTPUT_READERS:
            assert inline.seen.get(name), f"{name} did not run without pausing"
            assert resumed.seen.get(name), f"{name} did not run on resume"
            for output in earlier:
                assert all(output in seen for seen in inline.seen[name])
                for seen in resumed.seen[name]:
                    assert output in seen, (
                        f"{name} did not find the output {output!r} of a method "
                        f"completed before the pause: {seen}"
                    )

    def test_reviewed_method_chain_finishes_before_outcome_listeners_start(
        self, shape: str, mode: str, tmp_path: Any
    ) -> None:
        """What the method triggers finishes before the outcome's listeners start."""
        _, resumed = _wide_review_restored(shape, mode, str(tmp_path / "f.db"))

        own = {"audit", "triage", "or_m_never"}
        missing = own - set(resumed.counts)
        assert not missing, f"listeners of the reviewed method did not run: {missing}"
        assert resumed.counts["publish"] == 1
        draft_side_ends = [
            i
            for i, (kind, name) in enumerate(resumed.events)
            if kind == "end" and name in _DRAFT_SIDE
        ]
        outcome_side_starts = [
            i
            for i, (kind, name) in enumerate(resumed.events)
            if kind == "start" and name in _OUTCOME_SIDE
        ]
        assert max(draft_side_ends) < min(outcome_side_starts), resumed.events


def test_pending_context_progress_survives_a_plain_json_roundtrip() -> None:
    """Saved execution progress survives to_dict, plain JSON and from_dict."""
    trace, gate = _Trace(), _Gate()
    flow_cls = _wide_review_flow("start", _ScriptedProvider(gate=gate), gate, trace)
    pending = flow_cls(persistence=_KeptContextPersistence()).kickoff()
    assert isinstance(pending, HumanFeedbackPending)
    _, saved = _KeptContextPersistence.saved[pending.context.flow_id]

    assert saved.execution_progress is not None
    restored = PendingFeedbackContext.from_dict(json.loads(json.dumps(saved.to_dict())))
    assert restored.execution_progress == saved.execution_progress


def test_pending_context_with_progress_round_trips_through_a_pydantic_model() -> None:
    """A pydantic model can hold a PendingFeedbackContext that carries execution
    progress, on every supported Python: pydantic accepts a typing.TypedDict only
    from Python 3.12 on."""

    class PausedReview(BaseModel):
        context: PendingFeedbackContext

    context = PendingFeedbackContext(
        flow_id="flow-1",
        flow_class="myapp.flows.ReviewFlow",
        method_name="draft",
        method_output="draft-out",
        message="Review:",
        emit=["approved", "rejected"],
        execution_progress={
            "pending_events": {"combine": ["other_start"]},
            "fired_or_listeners": ["or_m_other"],
            "completed_methods": ["other_start"],
        },
    )

    restored = PausedReview.model_validate_json(
        PausedReview(context=context).model_dump_json()
    )

    assert restored.context == context
    assert TypeAdapter(PendingFeedbackContext).validate_python(context) == context


class _Point(BaseModel):
    x: int = 1


class _Opaque:
    """A method output that is neither a JSON value nor a pydantic model."""


def _object_outputs_flow(provider: _ScriptedProvider) -> type[Flow]:
    """Methods returning a pydantic model and a plain object complete before the
    routed review `review` pauses."""

    class ObjectOutputsFlow(Flow):
        @start()
        def make_model(self) -> _Point:
            return _Point()

        @listen(make_model)
        def make_thing(self) -> _Opaque:
            return _Opaque()

        @listen(make_thing)
        @_review(provider, "approved", "rejected")
        def review(self) -> str:
            return "review-out"

        @listen("approved")
        def publish(self) -> str:
            return "published"

    return ObjectOutputsFlow


def test_pending_context_earlier_outputs_survive_a_plain_json_roundtrip() -> None:
    """The outputs saved with the pause, objects among them, and how the review
    was reached survive to_dict, plain JSON and from_dict."""
    flow_cls = _object_outputs_flow(_ScriptedProvider())
    pending = flow_cls(persistence=_KeptContextPersistence()).kickoff()
    assert isinstance(pending, HumanFeedbackPending)
    _, saved = _KeptContextPersistence.saved[pending.context.flow_id]

    assert saved.earlier_outputs is not None
    methods = [entry["method"] for entry in saved.earlier_outputs]
    assert methods == ["make_model", "make_thing"], saved.earlier_outputs
    assert saved.reached_as_start is not None
    restored = PendingFeedbackContext.from_dict(json.loads(json.dumps(saved.to_dict())))
    assert restored.earlier_outputs == saved.earlier_outputs
    assert restored.reached_as_start == saved.reached_as_start


def test_pending_context_saved_without_earlier_outputs_reads_none() -> None:
    """A record saved before earlier outputs and how the review was reached were
    stored reads None for both."""
    data = PendingFeedbackContext(
        flow_id="flow-1",
        flow_class="myapp.flows.ReviewFlow",
        method_name="draft",
        method_output="draft-out",
        message="Review:",
        emit=["approved", "rejected"],
    ).to_dict()
    data.pop("earlier_outputs", None)
    data.pop("reached_as_start", None)

    context = PendingFeedbackContext.from_dict(data)

    assert context.earlier_outputs is None
    assert context.reached_as_start is None


def test_earlier_outputs_that_are_not_json_values_still_pause_and_resume(
    tmp_path: Any,
) -> None:
    """Methods that return objects before a routed review do not stop its pause
    from being saved, read back and resumed."""
    flow_cls = _object_outputs_flow(_ScriptedProvider())
    persistence = SQLiteFlowPersistence(str(tmp_path / "f.db"))
    pending = flow_cls(persistence=persistence).kickoff()
    assert isinstance(pending, HumanFeedbackPending)
    json.dumps(pending.context.to_dict())
    loaded = persistence.load_pending_feedback(pending.context.flow_id)
    assert loaded is not None
    json.dumps(loaded[1].to_dict())

    flow = flow_cls.from_pending(pending.context.flow_id, persistence)
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        assert flow.resume("approved") == "published"


class _ReprRaisingOutput:
    """A method output whose repr raises."""

    def __repr__(self) -> str:
        raise RuntimeError("representation unavailable")


def test_earlier_output_whose_repr_raises_still_saves_the_kickoff_pause(
    tmp_path: Any,
) -> None:
    """`seed` returns an output whose repr raises before the routed review `draft`
    pauses at kickoff. The pause is still saved, and the restored review resumes:
    the outcome's listener runs."""
    trace = _Trace()

    class ReprRaisingSeedFlow(Flow):
        @start()
        def seed(self) -> _ReprRaisingOutput:
            trace.run("seed")
            return _ReprRaisingOutput()

        @listen(seed)
        @_review(_ScriptedProvider(), "approved", "rejected")
        def draft(self) -> str:
            trace.run("draft")
            return "draft-out"

        @listen("approved")
        def publish(self) -> str:
            trace.run("publish")
            return "published"

    persistence = SQLiteFlowPersistence(str(tmp_path / "f.db"))
    pending = ReprRaisingSeedFlow(persistence=persistence).kickoff()
    assert isinstance(pending, HumanFeedbackPending)
    assert pending.context.method_name == "draft"
    assert persistence.load_pending_feedback(pending.context.flow_id) is not None
    trace.take()

    flow = ReprRaisingSeedFlow.from_pending(pending.context.flow_id, persistence)
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        flow.resume("approved")
    resumed = trace.take()

    assert resumed.counts["publish"] == 1


def test_earlier_output_whose_repr_raises_still_saves_a_pause_during_resume(
    tmp_path: Any,
) -> None:
    """The review `first` is restored and resumed, which clears its record. In that
    resume `seed` returns an output whose repr raises before the routed review
    `draft` pauses. The second pause is still saved, and the restored review
    resumes: the outcome's listener runs."""
    trace = _Trace()

    class ReprRaisingInResumeFlow(Flow):
        @start()
        @_review(_ScriptedProvider(), "prepare", "hold")
        def first(self) -> str:
            trace.run("first")
            return "first-out"

        @listen("prepare")
        def seed(self) -> _ReprRaisingOutput:
            trace.run("seed")
            return _ReprRaisingOutput()

        @listen(seed)
        @_review(_ScriptedProvider(), "approved", "rejected")
        def draft(self) -> str:
            trace.run("draft")
            return "draft-out"

        @listen("approved")
        def publish(self) -> str:
            trace.run("publish")
            return "published"

    persistence = SQLiteFlowPersistence(str(tmp_path / "f.db"))
    first = ReprRaisingInResumeFlow(persistence=persistence).kickoff()
    assert isinstance(first, HumanFeedbackPending)
    assert first.context.method_name == "first"

    flow = ReprRaisingInResumeFlow.from_pending(first.context.flow_id, persistence)
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        second = flow.resume("prepare")
    assert isinstance(second, HumanFeedbackPending)
    assert second.context.method_name == "draft"
    assert persistence.load_pending_feedback(second.context.flow_id) is not None
    trace.take()

    flow = ReprRaisingInResumeFlow.from_pending(second.context.flow_id, persistence)
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        flow.resume("approved")
    resumed = trace.take()

    assert resumed.counts["publish"] == 1


# An int with more than 4300 digits: it converts unchanged, but CPython by default
# refuses to turn it into a string, so it cannot be JSON-encoded.
_TOO_LONG_INT = 10**5000


def test_earlier_output_that_cannot_be_json_encoded_still_saves_the_kickoff_pause(
    tmp_path: Any,
) -> None:
    """`seed` returns an int too long to JSON-encode before the routed review
    `draft` pauses at kickoff. The pause is still saved, and the restored review
    resumes: the outcome's listener runs."""
    trace = _Trace()

    class TooLongIntSeedFlow(Flow):
        @start()
        def seed(self) -> int:
            trace.run("seed")
            return _TOO_LONG_INT

        @listen(seed)
        @_review(_ScriptedProvider(), "approved", "rejected")
        def draft(self) -> str:
            trace.run("draft")
            return "draft-out"

        @listen("approved")
        def publish(self) -> str:
            trace.run("publish")
            return "published"

    persistence = SQLiteFlowPersistence(str(tmp_path / "f.db"))
    pending = TooLongIntSeedFlow(persistence=persistence).kickoff()
    assert isinstance(pending, HumanFeedbackPending)
    assert pending.context.method_name == "draft"
    assert persistence.load_pending_feedback(pending.context.flow_id) is not None
    trace.take()

    flow = TooLongIntSeedFlow.from_pending(pending.context.flow_id, persistence)
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        flow.resume("approved")
    resumed = trace.take()

    assert resumed.counts["publish"] == 1


def test_earlier_output_that_cannot_be_json_encoded_still_saves_a_pause_during_resume(
    tmp_path: Any,
) -> None:
    """The review `first` is restored and resumed, which clears its record. In that
    resume `seed` returns an int too long to JSON-encode before the routed review
    `draft` pauses. The second pause is still saved, and the restored review
    resumes: the outcome's listener runs."""
    trace = _Trace()

    class TooLongIntInResumeFlow(Flow):
        @start()
        @_review(_ScriptedProvider(), "prepare", "hold")
        def first(self) -> str:
            trace.run("first")
            return "first-out"

        @listen("prepare")
        def seed(self) -> int:
            trace.run("seed")
            return _TOO_LONG_INT

        @listen(seed)
        @_review(_ScriptedProvider(), "approved", "rejected")
        def draft(self) -> str:
            trace.run("draft")
            return "draft-out"

        @listen("approved")
        def publish(self) -> str:
            trace.run("publish")
            return "published"

    persistence = SQLiteFlowPersistence(str(tmp_path / "f.db"))
    first = TooLongIntInResumeFlow(persistence=persistence).kickoff()
    assert isinstance(first, HumanFeedbackPending)
    assert first.context.method_name == "first"

    flow = TooLongIntInResumeFlow.from_pending(first.context.flow_id, persistence)
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        second = flow.resume("prepare")
    assert isinstance(second, HumanFeedbackPending)
    assert second.context.method_name == "draft"
    assert persistence.load_pending_feedback(second.context.flow_id) is not None
    trace.take()

    flow = TooLongIntInResumeFlow.from_pending(second.context.flow_id, persistence)
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        flow.resume("approved")
    resumed = trace.take()

    assert resumed.counts["publish"] == 1


class _StrictJsonPersistence(SQLiteFlowPersistence):
    """A backend that stores strict JSON only: it refuses a pending record whose
    context holds NaN, as a user-written backend may."""

    def save_pending_feedback(
        self,
        flow_uuid: str,
        context: PendingFeedbackContext,
        state_data: dict[str, Any] | BaseModel,
    ) -> None:
        json.dumps(context.to_dict(), allow_nan=False)
        super().save_pending_feedback(flow_uuid, context, state_data)


def _length_limited_connect(limit: int) -> Callable[..., sqlite3.Connection]:
    """`sqlite3.connect` whose connections refuse a string or blob longer than
    `limit` characters or bytes: a store too small for some pending records."""
    connect = sqlite3.connect

    def limited_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        connection = connect(*args, **kwargs)
        connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, limit)
        return connection

    return limited_connect


class _NamelessType(type):
    """The names of its classes cannot be read while `names_readable` is False.
    It is True outside a flow run, so that pytest, which reads the type name of
    an argument whose repr raises, can report a failure."""

    names_readable = True

    @property
    def __name__(cls) -> str:  # type: ignore[override]
        if not _NamelessType.names_readable:
            raise RuntimeError("type name unavailable")
        return type.__dict__["__name__"].__get__(cls)


class _NamelessOutput(metaclass=_NamelessType):
    """A method output whose repr raises and whose type's name cannot be read."""

    def __repr__(self) -> str:
        raise RuntimeError("representation unavailable")


# Per value an earlier method returns: how to make it, the persistence that saves
# the pause, and what holds while the flow runs.
_EARLIER_VALUES: dict[
    str,
    tuple[
        Callable[[], Any],
        type[SQLiteFlowPersistence],
        Callable[[], AbstractContextManager[Any]],
    ],
] = {
    # Longer than the store accepts: SQLite's length limit is lowered from its
    # default of 1,000,000,000 so that the test need not build such a string.
    "store_size": (
        lambda: "x" * 2_000_000,
        SQLiteFlowPersistence,
        lambda: patch.object(sqlite3, "connect", _length_limited_connect(1_000_000)),
    ),
    # A number a strict-JSON backend refuses.
    "strict_backend_nan": (lambda: float("nan"), _StrictJsonPersistence, nullcontext),
    # Neither converts nor names its type.
    "type_name_raises": (
        _NamelessOutput,
        SQLiteFlowPersistence,
        lambda: patch.object(_NamelessType, "names_readable", False),
    ),
}


def _earlier_value_flows(
    make: Callable[[], Any], trace: _Trace
) -> dict[str, type[Flow]]:
    """Flows in which `make()` is returned before the review `draft` pauses, and
    `publish` runs once `draft` is answered:
    K: `seed` returns it, then the routed review `draft` pauses at kickoff.
    R: the routed review `first` pauses at kickoff; its resume runs `seed`, which
    returns it, then `draft` pauses.
    F: the routed review `r1`, answered without pausing, returns it, so its
    feedback result carries it too; then `draft` pauses at kickoff.
    UR: R with reviews without `emit`."""

    class SeedThenReviewFlow(Flow):
        @start()
        def seed(self) -> Any:
            trace.run("seed")
            return make()

        @listen(seed)
        @_review(_ScriptedProvider(), "approved", "rejected")
        def draft(self) -> str:
            trace.run("draft")
            return "draft-out"

        @listen("approved")
        def publish(self) -> None:
            trace.run("publish")

    class ReviewThenSeedFlow(Flow):
        @start()
        @_review(_ScriptedProvider(), "prepare", "hold")
        def first(self) -> str:
            trace.run("first")
            return "first-out"

        @listen("prepare")
        def seed(self) -> Any:
            trace.run("seed")
            return make()

        @listen(seed)
        @_review(_ScriptedProvider(), "approved", "rejected")
        def draft(self) -> str:
            trace.run("draft")
            return "draft-out"

        @listen("approved")
        def publish(self) -> None:
            trace.run("publish")

    class AnsweredReviewThenReviewFlow(Flow):
        @start()
        @_review(_ScriptedProvider({"r1": ["go"]}), "go", "stop")
        def r1(self) -> Any:
            trace.run("r1")
            return make()

        @listen("go")
        @_review(_ScriptedProvider(), "approved", "rejected")
        def draft(self) -> str:
            trace.run("draft")
            return "draft-out"

        @listen("approved")
        def publish(self) -> None:
            trace.run("publish")

    class UnroutedReviewThenSeedFlow(Flow):
        @start()
        @human_feedback(message="Review:", provider=_ScriptedProvider())
        def first(self) -> str:
            trace.run("first")
            return "first-out"

        @listen(first)
        def seed(self) -> Any:
            trace.run("seed")
            return make()

        @listen(seed)
        @human_feedback(message="Review:", provider=_ScriptedProvider())
        def draft(self) -> str:
            trace.run("draft")
            return "draft-out"

        @listen(draft)
        def publish(self) -> None:
            trace.run("publish")

    return {
        "K": SeedThenReviewFlow,
        "R": ReviewThenSeedFlow,
        "F": AnsweredReviewThenReviewFlow,
        "UR": UnroutedReviewThenSeedFlow,
    }


@pytest.mark.parametrize("arrangement", ["K", "R", "F", "UR"])
@pytest.mark.parametrize("value", list(_EARLIER_VALUES))
def test_pause_is_saved_whatever_earlier_methods_returned(
    value: str, arrangement: str, tmp_path: Any
) -> None:
    """A method that completes before a review pauses returns a value that the
    store refuses in the pending record, or one that neither converts nor names
    its type. Each pause, at kickoff or during a resume, at a routed or an
    unrouted review, is still saved, and the restored review resumes: the last
    listener runs."""
    make, persistence_cls, conditions = _EARLIER_VALUES[value]
    trace = _Trace()
    flow_cls = _earlier_value_flows(make, trace)[arrangement]
    routed = arrangement != "UR"

    with conditions():
        persistence = persistence_cls(str(tmp_path / "f.db"))
        flow = flow_cls(persistence=persistence)
        with patch.object(
            flow, "_collapse_to_outcome", side_effect=_outcome_from_reply
        ):
            pending = flow.kickoff()
        assert isinstance(pending, HumanFeedbackPending)
        assert persistence.load_pending_feedback(pending.context.flow_id) is not None

        if arrangement in ("R", "UR"):
            assert pending.context.method_name == "first"
            flow = flow_cls.from_pending(pending.context.flow_id, persistence)
            with patch.object(
                flow, "_collapse_to_outcome", side_effect=_outcome_from_reply
            ):
                pending = flow.resume("prepare" if routed else "looks fine")
            assert isinstance(pending, HumanFeedbackPending)
            assert (
                persistence.load_pending_feedback(pending.context.flow_id) is not None
            )

        assert pending.context.method_name == "draft"
        trace.take()

        flow = flow_cls.from_pending(pending.context.flow_id, persistence)
        with patch.object(
            flow, "_collapse_to_outcome", side_effect=_outcome_from_reply
        ):
            flow.resume("approved" if routed else "looks fine")
    resumed = trace.take()

    assert resumed.counts["publish"] == 1


def test_reviewed_methods_own_output_the_store_refuses_still_fails_the_pause(
    tmp_path: Any,
) -> None:
    """After `seed` completes, the routed review `draft` itself returns NaN, which
    a strict-JSON backend refuses. Leaving the earlier outputs out of the pending
    record does not help, so `kickoff` raises the backend's error and no pending
    record is left."""

    class OwnRefusedOutputFlow(Flow):
        @start()
        def seed(self) -> str:
            return "seed-out"

        @listen(seed)
        @_review(_ScriptedProvider(), "approved", "rejected")
        def draft(self) -> float:
            return float("nan")

    db_path = str(tmp_path / "f.db")
    flow = OwnRefusedOutputFlow(persistence=_StrictJsonPersistence(db_path))
    with pytest.raises(ValueError, match="Out of range float"):
        flow.kickoff()

    with closing(sqlite3.connect(db_path)) as connection:
        (records,) = connection.execute(
            "SELECT COUNT(*) FROM pending_feedback"
        ).fetchone()
    assert records == 0


@dataclass
class _BusyStore:
    """Makes the `fail_at`-th save of a pending record fail once for a cause that
    is not what the record holds, as a store shared with other writers can:
    "lock_timeout", the store's lock is not acquired in time; "database_locked",
    SQLite reports the database locked by another connection. Every other save
    goes through."""

    cause: str
    fail_at: int
    saves: int = 0
    failures: int = 0
    lock_times_out: bool = False

    @property
    def error(self) -> type[Exception]:
        """What the store raises for that cause."""
        if self.cause == "lock_timeout":
            return portalocker.exceptions.LockException
        return sqlite3.OperationalError

    @contextmanager
    def lock(self, name: str, *, timeout: float) -> Iterator[None]:
        """Lock backend: when armed, times out as the built-in file lock does when
        another process holds the lock; otherwise holds nothing, as the test runs
        in one thread."""
        if self.lock_times_out:
            self.lock_times_out = False
            self.failures += 1
            raise portalocker.exceptions.LockException(
                f"Failed to acquire lock '{name}' (timeout={timeout}s)"
            )
        yield

    def before_save(self) -> None:
        self.saves += 1
        if self.saves != self.fail_at:
            return
        if self.cause == "lock_timeout":
            self.lock_times_out = True
            return
        self.failures += 1
        raise sqlite3.OperationalError("database is locked")


def _busy_store_persistence(busy: _BusyStore) -> type[SQLiteFlowPersistence]:
    class BusyStorePersistence(SQLiteFlowPersistence):
        def save_pending_feedback(
            self,
            flow_uuid: str,
            context: PendingFeedbackContext,
            state_data: dict[str, Any] | BaseModel,
        ) -> None:
            busy.before_save()
            super().save_pending_feedback(flow_uuid, context, state_data)

    return BusyStorePersistence


def _busy_store_flow(
    arrangement: str, provider: _ScriptedProvider, trace: _Trace
) -> type[Flow]:
    """K: `seed`, then the routed review `draft`, which pauses at kickoff.
    R: the routed review `first` pauses at kickoff; its resume runs `seed`, then
    `draft` pauses. In both, `audit` listens to `draft` and records the method
    outputs it finds."""

    class SeedThenReviewFlow(Flow):
        @start()
        def seed(self) -> str:
            trace.run("seed")
            return "seed-out"

        @listen(seed)
        @_review(provider, "approved", "rejected")
        def draft(self) -> str:
            trace.run("draft")
            return "draft-out"

        @listen(draft)
        def audit(self) -> None:
            trace.saw("audit", self.method_outputs)
            trace.run("audit")

    class ReviewThenSeedFlow(Flow):
        @start()
        @_review(provider, "prepare", "hold")
        def first(self) -> str:
            trace.run("first")
            return "first-out"

        @listen("prepare")
        def seed(self) -> str:
            trace.run("seed")
            return "seed-out"

        @listen(seed)
        @_review(provider, "approved", "rejected")
        def draft(self) -> str:
            trace.run("draft")
            return "draft-out"

        @listen(draft)
        def audit(self) -> None:
            trace.saw("audit", self.method_outputs)
            trace.run("audit")

    return SeedThenReviewFlow if arrangement == "K" else ReviewThenSeedFlow


@pytest.mark.parametrize("arrangement", ["K", "R"])
@pytest.mark.parametrize("cause", ["lock_timeout", "database_locked"])
def test_store_busy_once_at_a_pause_does_not_drop_the_earlier_outputs(
    cause: str, arrangement: str, tmp_path: Any
) -> None:
    """The first save of the pause at the routed review `draft`, at kickoff (K) or
    during a resume (R), fails once because the store is busy, not because of
    what the record holds; then the store saves again. That failure does not
    drop the outputs of the methods completed before the pause: when the pause
    is saved, `draft`'s listener `audit` reads them after the restore and resume,
    as without pausing. When the pause is not saved, the store's error reaches
    the caller, as before earlier outputs were saved with a pause."""
    trace = _Trace()
    inline = _kickoff_answered(
        _busy_store_flow(
            arrangement,
            _ScriptedProvider({"first": ["prepare"], "draft": ["approved"]}),
            trace,
        ),
        trace,
    )
    earlier = ("seed-out",) if arrangement == "K" else ("first-out", "seed-out")
    (inline_seen,) = inline.seen["audit"]
    assert all(output in inline_seen for output in earlier), inline_seen

    flow_cls = _busy_store_flow(arrangement, _ScriptedProvider(), trace)
    # K: the pause at `draft` is the first save; R: the second, after `first`'s.
    busy = _BusyStore(cause, fail_at=1 if arrangement == "K" else 2)
    persistence = _busy_store_persistence(busy)(str(tmp_path / "f.db"))
    lock_store.set_lock_backend(busy.lock)
    try:
        flow = flow_cls(persistence=persistence)
        if arrangement == "R":
            with patch.object(
                flow, "_collapse_to_outcome", side_effect=_outcome_from_reply
            ):
                first = flow.kickoff()
            assert isinstance(first, HumanFeedbackPending)
            assert first.context.method_name == "first"
            flow = flow_cls.from_pending(first.context.flow_id, persistence)

        outcome: Any
        try:
            with patch.object(
                flow, "_collapse_to_outcome", side_effect=_outcome_from_reply
            ):
                if arrangement == "R":
                    outcome = flow.resume("prepare")
                else:
                    outcome = flow.kickoff()
        except busy.error as store_error:
            outcome = store_error
        assert busy.failures == 1, "the store did not fail at the pause"
        trace.take()

        saved = persistence.load_pending_feedback(flow.flow_id)
        if saved is None:
            assert isinstance(outcome, busy.error), (
                f"no pending record was saved, but the pause returned {outcome!r}"
            )
        else:
            assert saved[1].method_name == "draft"
            flow = flow_cls.from_pending(flow.flow_id, persistence)
            with patch.object(
                flow, "_collapse_to_outcome", side_effect=_outcome_from_reply
            ):
                flow.resume("approved")
    finally:
        lock_store.set_lock_backend(None)
    resumed = trace.take()

    if saved is not None:
        assert resumed.seen.get("audit"), "audit did not run on resume"
        for seen in resumed.seen["audit"]:
            missing = [output for output in earlier if output not in seen]
            assert not missing, (
                f"audit did not find the outputs {missing} of methods completed "
                f"before the pause: {seen}"
            )


def _chained_review_flow(provider: _ScriptedProvider, trace: _Trace) -> type[Flow]:
    """Review `r1` routes to `approved`, which triggers a second review `r2`."""

    class ChainedReviewFlow(Flow):
        @start()
        @_review(provider, "approved", "rejected")
        def r1(self) -> str:
            trace.run("r1")
            return "r1-out"

        @listen(r1)
        def prep(self) -> str:
            trace.run("prep")
            return "prep-out"

        @listen("approved")
        @_review(provider, "ok", "no")
        def r2(self) -> str:
            trace.run("r2")
            return "r2-out"

        @listen(r2)
        def final_audit(self, result: Any) -> str:
            trace.run("final_audit", result)
            return "final-audit-out"

        @listen(and_(r2, "ok"))
        def and_r2_ok(self) -> str:
            trace.run("and_r2_ok")
            return "and-r2-ok-out"

        @listen(and_(prep, "ok"))
        def join_prep_ok(self) -> str:
            trace.run("join_prep_ok")
            return "join-prep-ok-out"

        @listen("ok")
        def ship(self) -> str:
            trace.run("ship")
            return "ship-out"

    return ChainedReviewFlow


def _chained_review_inline() -> _Phase:
    trace = _Trace()
    provider = _ScriptedProvider({"r1": ["approved"], "r2": ["ok"]})
    flow = _chained_review_flow(provider, trace)()
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        flow.kickoff()
    return trace.take()


def _chained_review_paused(how: str, db_path: str) -> tuple[_Phase, _Phase, _Phase]:
    """Pause at `r1`, resume it from storage (pausing at `r2`), then resume `r2`
    on the same instance or from storage."""
    trace = _Trace()
    flow_cls = _chained_review_flow(_ScriptedProvider(), trace)
    persistence = SQLiteFlowPersistence(db_path)
    first = flow_cls(persistence=persistence).kickoff()
    assert isinstance(first, HumanFeedbackPending)
    assert first.context.method_name == "r1"
    kickoff = trace.take()

    flow = flow_cls.from_pending(first.context.flow_id, persistence)
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        second = flow.resume("approved")
    first_resume = trace.take()
    assert isinstance(second, HumanFeedbackPending)
    assert second.context.method_name == "r2"

    if how == "restored":
        flow = flow_cls.from_pending(second.context.flow_id, persistence)
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        flow.resume("ok")
    return kickoff, first_resume, trace.take()


@pytest.mark.parametrize("how", ["same_instance", "restored"])
class TestReviewReachedDuringResume:
    """A review that pauses during a resume completes, when resumed, as an
    answer given without pausing does."""

    def test_reviewed_method_listeners_run(self, how: str, tmp_path: Any) -> None:
        """The listeners of both reviews run as without pausing."""
        inline = _chained_review_inline()
        phases = _chained_review_paused(how, str(tmp_path / "f.db"))

        _assert_same_counts(("prep", "final_audit"), inline, *phases)

    def test_reviews_do_not_run_again_in_their_own_resume(
        self, how: str, tmp_path: Any
    ) -> None:
        """Neither review runs again in the resume that completes it."""
        _, first_resume, second_resume = _chained_review_paused(
            how, str(tmp_path / "f.db")
        )

        assert first_resume.counts["r1"] == 0
        assert second_resume.counts["r2"] == 0

    def test_reviewed_method_listener_receives_the_outcome_label(
        self, how: str, tmp_path: Any
    ) -> None:
        """The second review's listener receives its outcome label."""
        inline = _chained_review_inline()
        _, _, second_resume = _chained_review_paused(how, str(tmp_path / "f.db"))

        assert inline.args["final_audit"] == ["ok"]
        assert second_resume.args.get("final_audit") == inline.args["final_audit"]


def test_joins_span_a_pause_saved_during_resume(tmp_path: Any) -> None:
    """Joins count members that completed before a pause saved during a resume."""
    inline = _chained_review_inline()
    phases = _chained_review_paused("restored", str(tmp_path / "f.db"))

    _assert_same_counts(("join_prep_ok", "and_r2_ok"), inline, *phases)


def _second_review_flow(provider: _ScriptedProvider, trace: _Trace) -> type[Flow]:
    """`seed`, then review `r1`; its outcome "ok" leads through `middle` to a
    second review `r2`, whose listener `audit2` records the method outputs."""

    class SecondReviewFlow(Flow):
        @start()
        def seed(self) -> str:
            trace.run("seed")
            return "seed-out"

        @listen(seed)
        @_review(provider, "ok", "hold")
        def r1(self) -> str:
            trace.run("r1")
            return "r1-out"

        @listen("ok")
        def middle(self) -> str:
            trace.run("middle")
            return "middle-out"

        @listen(middle)
        @_review(provider, "ship", "hold")
        def r2(self) -> str:
            trace.run("r2")
            return "r2-out"

        @listen(r2)
        def audit2(self, result: Any) -> str:
            trace.saw("audit2", self.method_outputs)
            trace.run("audit2", result)
            return "audit2-out"

        @listen("ship")
        def do_ship(self) -> str:
            trace.run("do_ship")
            return "shipped"

    return SecondReviewFlow


@pytest.mark.parametrize("how", ["same_instance", "restored"])
def test_later_resume_reads_outputs_from_before_the_restore(
    how: str, tmp_path: Any
) -> None:
    """Restored at `r1`, resumed until `r2` pauses, then resumed again on the same
    instance or after a second restore: `r2`'s listener reads the outputs of the
    methods completed before, as without pausing."""
    trace = _Trace()
    inline = _kickoff_answered(
        _second_review_flow(_ScriptedProvider({"r1": ["ok"], "r2": ["ship"]}), trace),
        trace,
    )
    flow_cls = _second_review_flow(_ScriptedProvider(), trace)
    persistence = SQLiteFlowPersistence(str(tmp_path / "f.db"))
    first = flow_cls(persistence=persistence).kickoff()
    assert isinstance(first, HumanFeedbackPending)
    assert first.context.method_name == "r1"

    flow = flow_cls.from_pending(first.context.flow_id, persistence)
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        second = flow.resume("ok")
    assert isinstance(second, HumanFeedbackPending)
    assert second.context.method_name == "r2"
    trace.take()

    if how == "restored":
        flow = flow_cls.from_pending(second.context.flow_id, persistence)
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        flow.resume("ship")
    resumed = trace.take()

    earlier = ("seed-out", "r1-out", "middle-out")
    (inline_seen,) = inline.seen["audit2"]
    assert all(output in inline_seen for output in earlier), inline_seen
    assert resumed.seen.get("audit2"), "audit2 did not run on resume"
    for seen in resumed.seen["audit2"]:
        missing = [output for output in earlier if output not in seen]
        assert not missing, f"audit2 did not find the outputs {missing}: {seen}"


def _restore_each_pause(
    flow_cls: type[Flow], replies: list[str], db_path: str, trace: _Trace
) -> tuple[_Phase, list[_Phase]]:
    """Kick off until the first pause, then answer each pause from storage."""
    persistence = SQLiteFlowPersistence(db_path)
    first = flow_cls(persistence=persistence)
    with patch.object(first, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        outcome: Any = first.kickoff()
    kickoff = trace.take()
    resumes = []
    for reply in replies:
        assert isinstance(outcome, HumanFeedbackPending), (
            f"expected a pause before reply {reply!r}, the flow returned {outcome!r}"
        )
        flow = flow_cls.from_pending(outcome.context.flow_id, persistence)
        with patch.object(
            flow, "_collapse_to_outcome", side_effect=_outcome_from_reply
        ):
            outcome = flow.resume(reply)
        resumes.append(trace.take())
    assert not isinstance(outcome, HumanFeedbackPending), outcome
    return kickoff, resumes


def _kickoff_answered(flow_cls: type[Flow], trace: _Trace) -> _Phase:
    flow = flow_cls()
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        flow.kickoff()
    return trace.take()


def _self_loop_flow(provider: _ScriptedProvider, trace: _Trace) -> type[Flow]:
    """The documented revise loop: `review` listens to its own outcome."""

    class SelfLoopFlow(Flow):
        @start()
        def generate(self) -> str:
            trace.run("generate")
            return "content"

        @listen(or_(generate, "revise"))
        @_review(provider, "approved", "revise")
        def review(self) -> str:
            trace.run("review")
            return "reviewed"

        @listen(review)
        def audit(self, result: Any) -> str:
            trace.run("audit", result)
            return "audit-out"

        @listen(or_(review, "never"))
        def or_review_never(self) -> str:
            trace.run("or_review_never")
            return "or-review-out"

        @listen("approved")
        def publish(self) -> str:
            trace.run("publish")
            return "publish-out"

    return SelfLoopFlow


class TestSelfLoopResume:
    """Each resume of a review that loops on its own outcome completes it as an
    answer given without pausing does."""

    replies: ClassVar[list[str]] = ["revise", "approved"]

    def _runs(self, db_path: str) -> tuple[_Phase, _Phase, list[_Phase]]:
        trace = _Trace()
        inline = _kickoff_answered(
            _self_loop_flow(_ScriptedProvider({"review": list(self.replies)}), trace),
            trace,
        )
        kickoff, resumes = _restore_each_pause(
            _self_loop_flow(_ScriptedProvider(), trace), self.replies, db_path, trace
        )
        return inline, kickoff, resumes

    def test_reviewed_method_listeners_run_in_every_cycle(self, tmp_path: Any) -> None:
        """The review's listeners run for each completion, across the revise cycle."""
        inline, kickoff, resumes = self._runs(str(tmp_path / "f.db"))

        _assert_same_counts(("audit", "or_review_never"), inline, kickoff, *resumes)

    def test_review_runs_again_only_after_a_revise_reply(self, tmp_path: Any) -> None:
        """The review runs again only when its revise outcome triggers it."""
        inline, kickoff, resumes = self._runs(str(tmp_path / "f.db"))

        _assert_same_counts(("review", "publish"), inline, kickoff, *resumes)
        assert [phase.counts["review"] for phase in resumes] == [1, 0]


def _or_loop_flow(provider: _ScriptedProvider, trace: _Trace) -> type[Flow]:
    """A listener-shaped review whose outcome loops back through `or_` listeners."""

    class OrLoopFlow(Flow):
        @start()
        def gen(self) -> str:
            trace.run("gen")
            return "g"

        @listen(or_(gen, "loop"))
        def x(self) -> str:
            trace.run("x")
            return "x"

        @listen(or_(x, "zzz"))
        def step(self) -> str:
            trace.run("step")
            return "step"

        @listen(step)
        @_review(provider, "loop", "done")
        def m(self) -> str:
            trace.run("m")
            return "m"

        @listen("done")
        def publish(self) -> str:
            trace.run("publish")
            return "publish-out"

    return OrLoopFlow


def test_loop_through_or_listeners_continues_after_restore(tmp_path: Any) -> None:
    """A loop through or_ listeners to a listener-shaped review survives restore."""
    trace = _Trace()
    replies = ["loop", "done"]
    inline = _kickoff_answered(
        _or_loop_flow(_ScriptedProvider({"m": list(replies)}), trace), trace
    )
    kickoff, resumes = _restore_each_pause(
        _or_loop_flow(_ScriptedProvider(), trace),
        replies,
        str(tmp_path / "f.db"),
        trace,
    )

    assert {n: inline.counts[n] for n in ("x", "step", "m", "publish")} == {
        "x": 2,
        "step": 2,
        "m": 2,
        "publish": 1,
    }
    _assert_same_counts(("x", "step", "m", "publish"), inline, kickoff, *resumes)


def _pause_in_chain_flow(provider: _ScriptedProvider, trace: _Trace) -> type[Flow]:
    """A listener of the reviewed method `draft` is itself a review that pauses."""

    class PauseInChainFlow(Flow):
        @start()
        @_review(provider, "approved", "rejected")
        def draft(self) -> str:
            trace.run("draft")
            return "draft-out"

        @listen(draft)
        @_review(provider, "ok", "no")
        def r2(self) -> str:
            trace.run("r2")
            return "r2-out"

        @listen("ok")
        def after_ok(self) -> str:
            trace.run("after_ok")
            return "after-ok-out"

        @listen("approved")
        def publish(self) -> str:
            trace.run("publish")
            return "publish-out"

    return PauseInChainFlow


def test_pause_in_reviewed_method_chain_is_saved_and_outcome_listeners_do_not_run(
    tmp_path: Any,
) -> None:
    """A review in the method's chain pauses and is saved; the outcome label's
    listeners do not run in that resume, or after it, as when the method's review
    is answered without pausing."""
    trace = _Trace()
    reference_cls = _pause_in_chain_flow(
        _ScriptedProvider({"draft": ["approved"]}), trace
    )
    reference_kickoff, reference_resumes = _restore_each_pause(
        reference_cls, ["ok"], str(tmp_path / "reference.db"), trace
    )

    flow_cls = _pause_in_chain_flow(_ScriptedProvider(), trace)
    persistence = SQLiteFlowPersistence(str(tmp_path / "f.db"))
    first = flow_cls(persistence=persistence).kickoff()
    assert isinstance(first, HumanFeedbackPending)
    kickoff = trace.take()

    flow = flow_cls.from_pending(first.context.flow_id, persistence)
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        second = flow.resume("approved")
    first_resume = trace.take()
    assert isinstance(second, HumanFeedbackPending), second
    assert second.context.method_name == "r2"
    assert first_resume.counts["publish"] == 0

    flow = flow_cls.from_pending(second.context.flow_id, persistence)
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        flow.resume("ok")
    second_resume = trace.take()

    expected = _totals(reference_kickoff, *reference_resumes)
    assert expected["after_ok"] == 1
    assert expected["publish"] == 0
    actual = _totals(kickoff, first_resume, second_resume)
    assert (actual["after_ok"], actual["publish"]) == (1, 0)


def test_reviewed_method_listener_runs_for_a_record_saved_without_progress(
    tmp_path: Any,
) -> None:
    """A pending record without execution progress still runs the method's listeners."""
    trace = _Trace()

    class SavedBeforeProgressFlow(Flow):
        @start()
        @human_feedback(
            message="Approve?", emit=["approved", "rejected"], llm="gpt-4o-mini"
        )
        def review(self) -> str:
            trace.run("review")
            return "content"

        @listen(review)
        def audit(self) -> str:
            trace.run("audit")
            return "audit-out"

        @listen("approved")
        def publish(self) -> str:
            trace.run("publish")
            return "publish-out"

    persistence = SQLiteFlowPersistence(str(tmp_path / "f.db"))
    persistence.save_pending_feedback(
        flow_uuid="saved-before-progress",
        context=PendingFeedbackContext(
            flow_id="saved-before-progress",
            flow_class="test.SavedBeforeProgressFlow",
            method_name="review",
            method_output="content",
            message="Approve?",
            emit=["approved", "rejected"],
            llm="gpt-4o-mini",
        ),
        state_data={"id": "saved-before-progress"},
    )

    flow = SavedBeforeProgressFlow.from_pending("saved-before-progress", persistence)
    with patch.object(flow, "_collapse_to_outcome", return_value="approved"):
        flow.resume("yes")
    resumed = trace.take()

    assert resumed.counts["audit"] == 1
    assert resumed.counts["publish"] == 1


class _CounterState(BaseModel):
    x: int = 0


def _stored_state_x(db_path: str) -> int:
    with closing(sqlite3.connect(db_path)) as connection:
        (state_json,) = connection.execute(
            "SELECT state_json FROM pending_feedback"
        ).fetchone()
    return json.loads(state_json)["x"]


class TestPauseSnapshotMatchesSavedState:
    """A join restored on resume never runs on a saved state that lacks a
    member's write: a member that completes while the pause is being saved is
    not counted."""

    def test_kickoff_save(self, tmp_path: Any) -> None:
        """A start done while the kickoff pause is saved is not counted for a join."""
        go, done = threading.Event(), threading.Event()
        seen_x: list[int] = []

        class KickoffWindowFlow(Flow[_CounterState]):
            @start()
            @_review(_ScriptedProvider(), "approved", "rejected")
            def draft(self) -> str:
                return "draft-out"

            @start()
            def other_start(self) -> str:
                if not go.wait(_WAIT_SECONDS):
                    raise AssertionError("the flow did not pause")
                self.state.x = 1
                return "other-out"

            @listen(other_start)
            def after_other(self) -> None:
                done.set()

            @listen(and_(draft, other_start))
            def combine(self) -> None:
                seen_x.append(self.state.x)

            @listen("approved")
            def publish(self) -> str:
                return "publish-out"

        def on_paused(source: Any, event: FlowPausedEvent) -> None:
            if event.method_name == "draft":
                go.set()
                done.wait(_WAIT_SECONDS)

        db_path = str(tmp_path / "f.db")
        persistence = SQLiteFlowPersistence(db_path)
        with crewai_event_bus.scoped_handlers():
            crewai_event_bus.on(FlowPausedEvent)(on_paused)
            pending = KickoffWindowFlow(persistence=persistence).kickoff()
        assert isinstance(pending, HumanFeedbackPending)
        assert done.is_set()
        assert _stored_state_x(db_path) == 0

        flow = KickoffWindowFlow.from_pending(pending.context.flow_id, persistence)
        with patch.object(flow, "_collapse_to_outcome", return_value="approved"):
            flow.resume("approved")

        assert 0 not in seen_x, (
            f"join ran on a state without its member's write: {seen_x}"
        )

    def test_resume_save(self, tmp_path: Any) -> None:
        """A listener done while a resume pause is saved is not counted for a join."""
        go, done = threading.Event(), threading.Event()
        seen_x: list[int] = []

        class ResumeWindowFlow(Flow[_CounterState]):
            @start()
            @_review(_ScriptedProvider(), "approved", "rejected")
            def r1(self) -> str:
                return "r1-out"

            @listen("approved")
            def step(self) -> str:
                return "step-out"

            # A routed review is a router, and routers on a trigger run before its
            # plain listeners: `r2` sits one step below the label so that `sib`
            # is running when `r2` pauses.
            @listen(step)
            @_review(_ScriptedProvider(), "ok", "no")
            def r2(self) -> str:
                return "r2-out"

            @listen("approved")
            def sib(self) -> str:
                if not go.wait(_WAIT_SECONDS):
                    raise AssertionError("the flow did not pause")
                self.state.x = 1
                return "sib-out"

            @listen(sib)
            def after_sib(self) -> None:
                done.set()

            @listen(and_(r2, sib))
            def join(self) -> None:
                seen_x.append(self.state.x)

        def on_paused(source: Any, event: FlowPausedEvent) -> None:
            if event.method_name == "r2":
                go.set()
                done.wait(_WAIT_SECONDS)

        db_path = str(tmp_path / "f.db")
        persistence = SQLiteFlowPersistence(db_path)
        with crewai_event_bus.scoped_handlers():
            crewai_event_bus.on(FlowPausedEvent)(on_paused)
            first = ResumeWindowFlow(persistence=persistence).kickoff()
            assert isinstance(first, HumanFeedbackPending)
            flow = ResumeWindowFlow.from_pending(first.context.flow_id, persistence)
            with patch.object(flow, "_collapse_to_outcome", return_value="approved"):
                second = flow.resume("approved")
        assert isinstance(second, HumanFeedbackPending)
        assert second.context.method_name == "r2"
        assert done.is_set()
        assert _stored_state_x(db_path) == 0

        flow = ResumeWindowFlow.from_pending(second.context.flow_id, persistence)
        with patch.object(flow, "_collapse_to_outcome", return_value="ok"):
            flow.resume("ok")

        assert 0 not in seen_x, (
            f"join ran on a state without its member's write: {seen_x}"
        )


class _ContextKeepingProvider(_ScriptedProvider):
    """Pauses every review, as `_ScriptedProvider` without replies, and keeps the
    context each request was given."""

    def __init__(self) -> None:
        super().__init__()
        self.contexts: list[PendingFeedbackContext] = []

    def request_feedback(self, context: PendingFeedbackContext, flow: Flow) -> str:
        self.contexts.append(context)
        return super().request_feedback(context, flow)


def _progress_saved_at(site: str, db_path: str, *, tamper: bool) -> Any:
    """Pause at `r1` (kickoff site) or at `r2` while `r1` is resumed (resume site)
    and return the execution progress stored with that pause. With `tamper`, a
    FlowPausedEvent handler empties or replaces the pending context's progress."""
    provider = _ContextKeepingProvider()

    class TwoReviewFlow(Flow):
        @start()
        def seed(self) -> str:
            return "seed-out"

        # A routed review is a router, and routers on a trigger run before its
        # plain listeners: with `step` between them, `join_seed_ok` has seen
        # `seed` when `r1` pauses.
        @listen(seed)
        def step(self) -> str:
            return "step-out"

        @listen(step)
        @_review(provider, "approved", "rejected")
        def r1(self) -> str:
            return "r1-out"

        @listen(r1)
        def prep(self) -> str:
            return "prep-out"

        @listen("approved")
        @_review(provider, "ok", "no")
        def r2(self) -> str:
            return "r2-out"

        @listen(and_(seed, "ok"))
        def join_seed_ok(self) -> str:
            return "join-seed-ok-out"

        @listen(and_(prep, "ok"))
        def join_prep_ok(self) -> str:
            return "join-prep-ok-out"

    paused_method = "r1" if site == "kickoff" else "r2"
    tampered: list[str] = []

    def on_paused(source: Any, event: FlowPausedEvent) -> None:
        if not tamper or event.method_name != paused_method:
            return
        context = provider.contexts[-1]
        if site == "resume":
            assert source.pending_feedback is context
        progress = context.execution_progress
        if progress is not None:
            progress["pending_events"].clear()
            progress["completed_methods"].clear()
            tampered.append("emptied")
        else:
            context.execution_progress = {
                "pending_events": {},
                "fired_or_listeners": [],
                "completed_methods": [],
            }
            tampered.append("replaced")

    persistence = SQLiteFlowPersistence(db_path)
    with crewai_event_bus.scoped_handlers():
        crewai_event_bus.on(FlowPausedEvent)(on_paused)
        pending = TwoReviewFlow(persistence=persistence).kickoff()
        assert isinstance(pending, HumanFeedbackPending)
        assert pending.context.method_name == "r1"
        if site == "resume":
            flow = TwoReviewFlow.from_pending(pending.context.flow_id, persistence)
            with patch.object(flow, "_collapse_to_outcome", return_value="approved"):
                pending = flow.resume("approved")
            assert isinstance(pending, HumanFeedbackPending)
            assert pending.context.method_name == "r2"

    assert bool(tampered) == tamper
    loaded = persistence.load_pending_feedback(pending.context.flow_id)
    assert loaded is not None
    return loaded[1].execution_progress


@pytest.mark.parametrize("site", ["kickoff", "resume"])
def test_paused_event_handler_cannot_change_the_saved_progress(
    site: str, tmp_path: Any
) -> None:
    """What a FlowPausedEvent handler does to the pending context's progress
    does not reach the progress saved with the pause."""
    reference = _progress_saved_at(site, str(tmp_path / "ref.db"), tamper=False)
    tampered = _progress_saved_at(site, str(tmp_path / "tampered.db"), tamper=True)

    assert reference is not None
    assert reference["pending_events"] and reference["completed_methods"], reference
    assert tampered == reference


def _reached_as_start_saved_at(
    site: str, shape: str, db_path: str, *, tamper: bool
) -> tuple[list[bool | None], bool | None]:
    """Pause at `r1` (kickoff site) or at `r2` while `r1` is resumed (resume site),
    with the paused review reached as a start method or as a listener. Return
    what a FlowPausedEvent handler found in the pending context's
    `reached_as_start` and the value stored with that pause. With `tamper`, the
    handler writes the opposite value there."""
    provider = _ContextKeepingProvider()
    r1_trigger = (
        listen("seed") if site == "kickoff" and shape == "listener" else start()
    )
    # At the resume site `route` turns r1's "go" into "next", on which `r2` runs
    # through the start path (a conditional start method) or as a listener.
    r2_trigger = start("next") if shape == "start" else listen("next")

    class ReachedReviewFlow(Flow):
        @start()
        def seed(self) -> str:
            return "seed-out"

        @r1_trigger
        @_review(provider, "go", "stop")
        def r1(self) -> str:
            return "r1-out"

        @router("go")
        def route(self) -> str:
            return "next"

        @r2_trigger
        @_review(provider, "approved", "rejected")
        def r2(self) -> str:
            return "r2-out"

    paused_method = "r1" if site == "kickoff" else "r2"
    seen: list[bool | None] = []

    def on_paused(source: Any, event: FlowPausedEvent) -> None:
        if event.method_name != paused_method:
            return
        context = provider.contexts[-1]
        if site == "resume":
            assert source.pending_feedback is context
        seen.append(context.reached_as_start)
        if tamper:
            context.reached_as_start = shape != "start"

    persistence = SQLiteFlowPersistence(db_path)
    with crewai_event_bus.scoped_handlers():
        crewai_event_bus.on(FlowPausedEvent)(on_paused)
        pending = ReachedReviewFlow(persistence=persistence).kickoff()
        assert isinstance(pending, HumanFeedbackPending)
        assert pending.context.method_name == "r1"
        if site == "resume":
            flow = ReachedReviewFlow.from_pending(pending.context.flow_id, persistence)
            with patch.object(flow, "_collapse_to_outcome", return_value="go"):
                pending = flow.resume("go")
            assert isinstance(pending, HumanFeedbackPending)
            assert pending.context.method_name == "r2"

    loaded = persistence.load_pending_feedback(pending.context.flow_id)
    assert loaded is not None
    return seen, loaded[1].reached_as_start


@pytest.mark.parametrize("shape", ["start", "listener"])
@pytest.mark.parametrize("site", ["kickoff", "resume"])
def test_paused_event_handler_cannot_change_how_the_saved_review_was_reached(
    site: str, shape: str, tmp_path: Any
) -> None:
    """As for the progress, a FlowPausedEvent handler finds no `reached_as_start`
    in the pending context yet, and what it writes there does not reach the
    value saved with the pause: True for a review reached as a start method,
    False for one reached as a listener."""
    ref_seen, ref_saved = _reached_as_start_saved_at(
        site, shape, str(tmp_path / "ref.db"), tamper=False
    )
    seen, saved = _reached_as_start_saved_at(
        site, shape, str(tmp_path / "tampered.db"), tamper=True
    )

    assert ref_saved is (shape == "start")
    assert ref_seen == [None]
    assert seen == [None]
    assert saved is ref_saved


def test_router_text_is_not_in_the_stored_execution_progress(tmp_path: Any) -> None:
    """The execution progress stored with the pause keeps only names a listener's
    own condition names: no router text. The router's output itself is stored in
    the record's `earlier_outputs`, which this test does not check."""
    text = "free text a router returned 4242"

    class RouterTextFlow(Flow):
        @start()
        def seed(self) -> str:
            return "seed-out"

        @router(seed)
        def classify(self) -> str:
            return text

        @listen(text)
        @_review(_ScriptedProvider(), "approved", "rejected")
        def m(self) -> str:
            return "m-out"

        @listen("approved")
        def publish(self) -> str:
            return "publish-out"

        @listen(and_(m, "approved"))
        def join_m_approved(self) -> str:
            return "join-out"

    db_path = str(tmp_path / "f.db")
    pending = RouterTextFlow(persistence=SQLiteFlowPersistence(db_path)).kickoff()
    assert isinstance(pending, HumanFeedbackPending)
    with closing(sqlite3.connect(db_path)) as connection:
        (context_json,) = connection.execute(
            "SELECT context_json FROM pending_feedback"
        ).fetchone()
    progress = json.loads(context_json).get("execution_progress")

    assert text not in json.dumps(progress)


def _unrouted_review_flow(
    provider: Any, trace: _Trace, or_am_done: threading.Event
) -> type[Flow]:
    """`m` is a review without `emit`, listening to the start `a`; `join_am` and
    `or_am` wait on both."""

    class UnroutedReviewFlow(Flow):
        @start()
        def a(self) -> str:
            trace.run("a")
            return "a-out"

        @listen(a)
        @human_feedback(message="Review:", provider=provider)
        def m(self) -> str:
            trace.run("m")
            return "m-out"

        @listen(and_(a, m))
        def join_am(self) -> None:
            trace.run("join_am")

        @listen(or_(a, m))
        def or_am(self) -> None:
            trace.run("or_am")
            or_am_done.set()

    return UnroutedReviewFlow


class _AfterOrProvider:
    """Answers or pauses the review only once `or_am`, which fires on `a` with
    `m`, has run."""

    def __init__(self, reply: str | None, or_am_done: threading.Event) -> None:
        self._reply = reply
        self._or_am_done = or_am_done

    def request_feedback(self, context: PendingFeedbackContext, flow: Flow) -> str:
        if not self._or_am_done.wait(_WAIT_SECONDS):
            raise AssertionError("or_am did not run while the review was requested")
        if self._reply is not None:
            return self._reply
        raise HumanFeedbackPending(context=context)


def _unrouted_review_runs(db_path: str) -> tuple[_Phase, _Phase, _Phase]:
    """The flow answered without pausing, then paused, restored and resumed."""
    trace = _Trace()
    answered = threading.Event()
    provider = _AfterOrProvider("looks good", answered)
    _unrouted_review_flow(provider, trace, answered)().kickoff()
    inline = trace.take()

    paused = threading.Event()
    flow_cls = _unrouted_review_flow(_AfterOrProvider(None, paused), trace, paused)
    persistence = SQLiteFlowPersistence(db_path)
    pending = flow_cls(persistence=persistence).kickoff()
    assert isinstance(pending, HumanFeedbackPending)
    kickoff = trace.take()

    flow_cls.from_pending(pending.context.flow_id, persistence).resume("looks good")
    return inline, kickoff, trace.take()


class TestUnroutedReviewRestore:
    """A review without `emit` restored with `from_pending` keeps the join
    progress and the `or_` fire-once record of the run that paused."""

    def test_join_with_a_member_completed_before_the_pause_runs_once(
        self, tmp_path: Any
    ) -> None:
        inline, kickoff, resumed = _unrouted_review_runs(str(tmp_path / "f.db"))

        assert inline.counts["join_am"] == 1
        _assert_same_counts(("join_am",), inline, kickoff, resumed)

    def test_or_listener_fired_before_the_pause_fires_once(self, tmp_path: Any) -> None:
        inline, kickoff, resumed = _unrouted_review_runs(str(tmp_path / "f.db"))

        assert kickoff.counts["or_am"] == 1
        _assert_same_counts(("or_am",), inline, kickoff, resumed)


def _interrupted_or_flow(
    provider: _WaitingProvider,
    trace: _Trace,
    started: dict[str, threading.Event],
    hold: float,
) -> type[Flow]:
    """`review` and `side` are starts. The async `or_` listeners `save_report`, on
    `side` and the outcome label, and `notify`, on `side` and `review`, fire on
    `side` and are still running, for `hold` seconds, when the review is answered
    or paused."""

    class InterruptedOrFlow(Flow):
        @start()
        @_review(provider, "approved", "rejected")
        def review(self) -> str:
            trace.run("review")
            return "review-out"

        @start()
        def side(self) -> str:
            trace.run("side")
            return "side-out"

        @listen(or_(side, "approved"))
        async def save_report(self, result: Any) -> str:
            trace.enter("save_report", result)
            if result == "side-out":
                started["save_report"].set()
                await asyncio.sleep(hold)
            trace.leave("save_report")
            return "report-saved"

        @listen(or_(review, side))
        async def notify(self, result: Any) -> str:
            trace.enter("notify", result)
            if result == "side-out":
                started["notify"].set()
                await asyncio.sleep(hold)
            trace.leave("notify")
            return "notified"

    return InterruptedOrFlow


def _when_started(started: dict[str, threading.Event]) -> Callable[[Flow], None]:
    def ready(flow: Flow) -> None:
        for name, event in started.items():
            if not event.wait(_WAIT_SECONDS):
                raise AssertionError(f"{name} did not start during the review")

    return ready


def _interrupted_or_runs(db_path: str) -> tuple[_Phase, _Phase, _Phase]:
    """The flow answered without pausing; then paused while both listeners run
    (the synchronous kickoff cancels them when it returns), restored and
    resumed."""
    trace = _Trace()
    started = {"save_report": threading.Event(), "notify": threading.Event()}
    provider = _WaitingProvider(_when_started(started), "approved")
    inline = _kickoff_answered(
        _interrupted_or_flow(provider, trace, started, hold=0.05), trace
    )

    started = {"save_report": threading.Event(), "notify": threading.Event()}
    provider = _WaitingProvider(_when_started(started))
    flow_cls = _interrupted_or_flow(provider, trace, started, hold=_WAIT_SECONDS)
    persistence = SQLiteFlowPersistence(db_path)
    pending = flow_cls(persistence=persistence).kickoff()
    assert isinstance(pending, HumanFeedbackPending)
    kickoff = trace.take()

    flow = flow_cls.from_pending(pending.context.flow_id, persistence)
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        flow.resume("approved")
    return inline, kickoff, trace.take()


class TestOrListenerInterruptedByThePause:
    """`or_` listeners still running when the flow pauses, and so cancelled by a
    synchronous kickoff, after the flow is restored with `from_pending`."""

    def test_listener_on_the_outcome_label_completes_once(self, tmp_path: Any) -> None:
        """An or_ listener on the outcome label interrupted by the pause runs on
        resume, so it completes once, as without pausing."""
        inline, kickoff, resumed = _interrupted_or_runs(str(tmp_path / "f.db"))

        assert inline.ends("save_report") == 1
        assert kickoff.counts["save_report"] == 1
        assert kickoff.ends("save_report") == 0
        assert resumed.ends("save_report") == 1

    def test_listener_on_the_reviewed_method_does_not_start_again(
        self, tmp_path: Any
    ) -> None:
        """An or_ listener on the reviewed method interrupted by the pause had
        fired, so the method's completion on resume does not start it again, as
        without pausing."""
        inline, kickoff, resumed = _interrupted_or_runs(str(tmp_path / "f.db"))

        assert inline.counts["notify"] == 1
        assert kickoff.counts["notify"] == 1
        assert kickoff.ends("notify") == 0
        assert resumed.counts["notify"] == 0


def _start_review_outcome_or_flow(
    provider: _WaitingProvider, trace: _Trace
) -> type[Flow]:
    """The routed review `draft` is a `@start`; `note`, an `or_` listener on the
    start `pre` and on the outcome label, completes on `pre` before the review is
    answered or paused."""

    class StartReviewOutcomeOrFlow(Flow):
        @start()
        def pre(self) -> str:
            trace.run("pre")
            return "pre-out"

        @start()
        @_review(provider, "approved", "rejected")
        def draft(self) -> str:
            trace.run("draft")
            return "draft-out"

        @listen(or_(pre, "approved"))
        def note(self) -> str:
            trace.run("note")
            return "note-out"

    return StartReviewOutcomeOrFlow


def _after_note(flow: Flow) -> None:
    _wait_for_outputs(flow, "note-out")


@pytest.mark.parametrize("mode", ["resume", "resume_async"])
def test_outcome_or_listener_of_a_reviewed_start_method_runs_as_without_pausing(
    mode: str, tmp_path: Any
) -> None:
    """An or_ listener on the outcome of a reviewed @start method that fired
    before the pause is not fired again by the outcome after from_pending: the
    outcome of a review reached as a start method re-arms no listener, with or
    without pausing."""
    trace = _Trace()
    inline = _kickoff_answered(
        _start_review_outcome_or_flow(_WaitingProvider(_after_note, "approved"), trace),
        trace,
    )
    flow_cls = _start_review_outcome_or_flow(_WaitingProvider(_after_note), trace)
    persistence = SQLiteFlowPersistence(str(tmp_path / "f.db"))
    pending = flow_cls(persistence=persistence).kickoff()
    assert isinstance(pending, HumanFeedbackPending)
    kickoff = trace.take()

    flow = flow_cls.from_pending(pending.context.flow_id, persistence)
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        if mode == "resume":
            flow.resume("approved")
        else:
            asyncio.run(flow.resume_async("approved"))
    resumed = trace.take()

    assert inline.counts["note"] == kickoff.counts["note"] == 1
    _assert_same_counts(("note",), inline, kickoff, resumed)


def _after_notify(flow: Flow) -> None:
    _wait_for_outputs(flow, "notify-out")


def test_restore_into_a_flow_without_a_fired_or_listener_runs_the_outcome_listeners(
    tmp_path: Any,
) -> None:
    """A pause saved after the or_ listener `notify` fired, restored with
    from_pending into a flow class that no longer declares `notify` (as after a
    deploy that removed it), resumes: the outcome's listeners run and nothing
    raises. `draft`, a routed review and so dispatched as a router, follows the
    plain listener `mid`, which runs alongside `notify`."""
    trace = _Trace()

    class NotifyingReviewFlow(Flow):
        @start()
        def seed(self) -> str:
            trace.run("seed")
            return "seed-out"

        @listen(seed)
        def mid(self) -> str:
            trace.run("mid")
            return "mid-out"

        @listen(mid)
        @_review(_WaitingProvider(_after_notify), "approved", "rejected")
        def draft(self) -> str:
            trace.run("draft")
            return "draft-out"

        @listen(or_(seed, draft))
        def notify(self) -> str:
            trace.run("notify")
            return "notify-out"

        @listen("approved")
        def publish(self) -> str:
            trace.run("publish")
            return "publish-out"

    class ReviewFlowWithoutNotify(Flow):
        @start()
        def seed(self) -> str:
            trace.run("seed")
            return "seed-out"

        @listen(seed)
        def mid(self) -> str:
            trace.run("mid")
            return "mid-out"

        @listen(mid)
        @_review(_ScriptedProvider(), "approved", "rejected")
        def draft(self) -> str:
            trace.run("draft")
            return "draft-out"

        @listen("approved")
        def publish(self) -> str:
            trace.run("publish")
            return "publish-out"

    persistence = SQLiteFlowPersistence(str(tmp_path / "f.db"))
    pending = NotifyingReviewFlow(persistence=persistence).kickoff()
    assert isinstance(pending, HumanFeedbackPending)
    kickoff = trace.take()

    flow = ReviewFlowWithoutNotify.from_pending(pending.context.flow_id, persistence)
    with patch.object(flow, "_collapse_to_outcome", side_effect=_outcome_from_reply):
        flow.resume("approved")
    resumed = trace.take()

    assert kickoff.counts["notify"] == 1
    assert kickoff.counts["publish"] == 0
    assert resumed.counts["publish"] == 1
