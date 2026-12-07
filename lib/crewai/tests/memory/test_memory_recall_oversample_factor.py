"""Regression tests for Munsik-Park/crewAI#5: recall ignores ``recall_oversample_factor``.

Each test drives the public ``Memory`` (or a ``MemorySlice`` bound to one) against a
recording fake ``StorageBackend`` and checks the ``limit`` every storage search is
asked for. No LanceDB, network, real LLM or real embedder is used.

- V1: deep and shallow ``Memory.recall`` (criteria 1, 2, 3 and the keyword of 4).
- V2: ``MemorySlice.recall`` at depth ``shallow`` and ``deep`` (criteria 1 and 2).
- V4: a factor below 1 is rejected when the ``Memory`` is constructed (criterion 4).
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

from pydantic import ValidationError
import pytest

from crewai.memory.types import MemoryRecord


LIMIT = 4


class _RecordingStorage:
    """Fake storage backend that records every search ``limit``.

    ``list_scopes`` returns a real empty list, so deep recall searches the scope
    prefix instead of skipping the search. Each search returns as many distinct
    records as it is asked for.
    """

    def __init__(self) -> None:
        self.limits: list[int] = []
        self._pool = [
            MemoryRecord(content=f"record {i}", embedding=[1.0, 0.0])
            for i in range(200)
        ]

    def search(
        self,
        query_embedding: list[float],
        scope_prefix: str | None = None,
        categories: list[str] | None = None,
        metadata_filter: dict[str, Any] | None = None,
        limit: int = 10,
        min_score: float = 0.0,
    ) -> list[tuple[MemoryRecord, float]]:
        self.limits.append(limit)
        return [(record, 0.0) for record in self._pool[:limit]]

    def list_scopes(self, parent: str = "/") -> list[str]:
        return []

    def get_scope_info(self, scope: str) -> None:
        return None

    def touch_records(self, record_ids: list[str]) -> None:
        return None


def _embed(texts: list[str]) -> list[list[float]]:
    return [[1.0, 0.0] for _ in texts]


def _memory(factor: int | None, **settings: Any) -> tuple[Any, _RecordingStorage]:
    from crewai.memory.unified_memory import Memory

    storage = _RecordingStorage()
    if factor is not None:
        settings["recall_oversample_factor"] = factor
    memory = Memory(storage=storage, llm=MagicMock(), embedder=_embed, **settings)
    return memory, storage


@pytest.mark.parametrize(
    ("depth", "factor", "expected_limits"),
    [
        pytest.param("deep", None, [LIMIT * 2, LIMIT * 2], id="deep-unset"),
        pytest.param("deep", 1, [LIMIT * 1, LIMIT * 1], id="deep-factor-1"),
        pytest.param("deep", 3, [LIMIT * 3, LIMIT * 3], id="deep-factor-3"),
        pytest.param("shallow", 3, [LIMIT], id="shallow-factor-3"),
    ],
)
def test_v1_memory_recall_asks_storage_for_limit_times_factor(
    depth: str, factor: int | None, expected_limits: list[int]
) -> None:
    """Deep recall over-fetches by the configured factor; shallow asks for ``limit``.

    Thresholds of 1.0 force exactly one exploration round (confidence cannot reach
    1.0 here), so deep recall makes the initial search and one re-search.
    """
    memory, storage = _memory(
        factor, confidence_threshold_low=1.0, confidence_threshold_high=1.0
    )

    results = memory.recall("short query", limit=LIMIT, depth=depth)

    assert storage.limits == expected_limits
    assert len(results) == LIMIT


@pytest.mark.parametrize(
    ("depth", "expected_limits"),
    [
        pytest.param("shallow", [LIMIT * 3, LIMIT * 3], id="shallow"),
        pytest.param("deep", [LIMIT * 3 * 3, LIMIT * 3 * 3], id="deep"),
    ],
)
def test_v2_memory_slice_asks_each_scope_for_limit_times_factor(
    depth: str, expected_limits: list[int]
) -> None:
    """A slice asks each scope for ``limit * factor``; deep recall multiplies again."""
    from crewai.memory.memory_scope import MemorySlice

    memory, storage = _memory(3, exploration_budget=0)
    memory_slice = MemorySlice(memory=memory, scopes=["/a", "/b"])

    results = memory_slice.recall("short query", limit=LIMIT, depth=depth)

    assert storage.limits == expected_limits
    assert len(results) <= LIMIT


def test_v4_factor_below_one_is_rejected_at_construction() -> None:
    """A factor below 1 raises a ValidationError naming the field."""
    with pytest.raises(ValidationError) as exc_info:
        _memory(0)

    assert any(
        error["type"] == "greater_than_equal"
        and error["loc"][-1] == "recall_oversample_factor"
        for error in exc_info.value.errors()
    )
