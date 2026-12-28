from __future__ import annotations

from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock

import pytest

from bracc_etl.base import Pipeline, calculate_dynamic_chunksize


class DummyPipeline(Pipeline):
    name = "dummy"
    source_id = "test"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(driver=MagicMock(), data_dir="./data", **kwargs)
        self.events: list[Any] = []
        self.loaded: list[Any] = []

    def extract(self) -> str:
        self.events.append("extract")
        return "raw"

    def transform(self, data: str) -> str:
        self.events.append(("transform", data))
        return f"transformed:{data}"

    def load(self, data: str) -> None:
        self.events.append(("load", data))
        self.loaded.append(data)


class ChunkedDummyPipeline(DummyPipeline):
    def iter_extract(self) -> Iterator[int]:
        self.events.append("extract:1")
        yield 1
        self.events.append("extract:2")
        yield 2

    def finalize(self) -> None:
        self.events.append("finalize")


def test_pipeline_run_preserves_default_single_extract_contract() -> None:
    pipeline = DummyPipeline()

    pipeline.run()

    assert pipeline.loaded == ["transformed:raw"]
    assert pipeline.events[:3] == [
        "extract",
        ("transform", "raw"),
        ("load", "transformed:raw"),
    ]


def test_pipeline_run_processes_chunks_sequentially_and_finalizes() -> None:
    pipeline = ChunkedDummyPipeline()

    pipeline.run()

    assert pipeline.loaded == ["transformed:1", "transformed:2"]
    assert pipeline.events == [
        "extract:1",
        ("transform", 1),
        ("load", "transformed:1"),
        "extract:2",
        ("transform", 2),
        ("load", "transformed:2"),
        "finalize",
    ]
    session = pipeline.driver.session.return_value.__enter__.return_value
    assert session.run.call_args_list[-1].args[1]["status"] == "loaded"


class EmptyChunkedPipeline(ChunkedDummyPipeline):
    def iter_extract(self) -> Iterator[int]:
        if False:
            yield 0

    def finalize(self) -> None:
        self.events.append("finalize")


def test_pipeline_finalizes_when_extraction_has_no_chunks() -> None:
    pipeline = EmptyChunkedPipeline()

    pipeline.run()

    assert pipeline.events == ["finalize"]
    assert pipeline.loaded == []


def test_pipeline_run_marks_failure_and_reraises() -> None:
    pipeline = DummyPipeline()
    pipeline.transform = MagicMock(  # type: ignore[method-assign]
        side_effect=ValueError("bad input")
    )

    with pytest.raises(ValueError, match="bad input"):
        pipeline.run()

    session = pipeline.driver.session.return_value.__enter__.return_value
    statuses = [call.args[1]["status"] for call in session.run.call_args_list]
    assert statuses == ["running", "quality_fail"]
    assert session.run.call_args_list[-1].args[1]["error"] == "bad input"


def test_explicit_chunk_size_is_kept() -> None:
    pipeline = DummyPipeline(chunk_size=123)

    assert pipeline.chunk_size == 123


def test_calculate_dynamic_chunksize_falls_back_without_memory_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("bracc_etl.base._available_memory_bytes", lambda: None)

    assert calculate_dynamic_chunksize() == 50_000


def test_calculate_dynamic_chunksize_uses_available_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "bracc_etl.base._available_memory_bytes", lambda: 100 * 1024 * 1024
    )

    assert calculate_dynamic_chunksize() == 5_120


@pytest.mark.parametrize("available_bytes", [0, 1, 1024])
def test_calculate_dynamic_chunksize_has_minimum_of_one(
    monkeypatch: pytest.MonkeyPatch,
    available_bytes: int,
) -> None:
    monkeypatch.setattr(
        "bracc_etl.base._available_memory_bytes", lambda: available_bytes
    )

    assert calculate_dynamic_chunksize() == 1


def test_calculate_dynamic_chunksize_has_maximum_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "bracc_etl.base._available_memory_bytes", lambda: 100 * 1024**3
    )

    assert calculate_dynamic_chunksize() == 100_000


@pytest.mark.parametrize(
    ("row_size_estimate_kb", "target_memory_fraction"),
    [(0, 0.1), (-1, 0.1), (2, 0), (2, 1.1)],
)
def test_calculate_dynamic_chunksize_rejects_invalid_parameters(
    row_size_estimate_kb: int,
    target_memory_fraction: float,
) -> None:
    with pytest.raises(ValueError):
        calculate_dynamic_chunksize(row_size_estimate_kb, target_memory_fraction)
