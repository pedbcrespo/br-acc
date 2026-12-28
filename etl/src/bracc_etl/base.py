from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from neo4j import Driver

logger = logging.getLogger(__name__)

_DEFAULT_CHUNK_SIZE = 50_000
_MAX_CHUNK_SIZE = 100_000
_CGROUP_MEMORY_FILES = (
    (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
    (
        Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
    ),
)


def _available_memory_bytes() -> int | None:
    """Return memory available to this process, preferring container limits."""
    for limit_path, usage_path in _CGROUP_MEMORY_FILES:
        try:
            limit_text = limit_path.read_text(encoding="ascii").strip()
            if limit_text == "max":
                continue
            limit = int(limit_text)
            usage = int(usage_path.read_text(encoding="ascii").strip())
            # cgroup v1 uses a very large number to represent no effective limit.
            if limit > 1 << 60:
                continue
            return max(0, limit - usage)
        except (OSError, ValueError):
            continue

    # Linux hosts without a cgroup memory limit.
    try:
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass

    # Portable fallback where sysconf exposes physical memory. It is only used
    # when neither cgroup limits nor Linux's MemAvailable value are available.
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        available_pages = os.sysconf("SC_AVPHYS_PAGES")
        return int(page_size * available_pages)
    except (AttributeError, OSError, ValueError):
        return None


def calculate_dynamic_chunksize(
    row_size_estimate_kb: int = 2,
    target_memory_fraction: float = 0.1,
) -> int:
    """Estimate a conservative row count using memory visible to the process.

    In containers this uses the remaining cgroup memory rather than the host's
    total RAM. The estimate is only a default; callers can still choose an
    explicit chunk size for unusually wide or narrow records.
    """
    if row_size_estimate_kb <= 0:
        raise ValueError("row_size_estimate_kb must be greater than zero")
    if not 0 < target_memory_fraction <= 1:
        raise ValueError("target_memory_fraction must be in (0, 1]")

    available_bytes = _available_memory_bytes()
    if available_bytes is None:
        logger.info("Could not detect available memory; using %d rows", _DEFAULT_CHUNK_SIZE)
        return _DEFAULT_CHUNK_SIZE

    target_bytes = available_bytes * target_memory_fraction
    estimated_row_bytes = row_size_estimate_kb * 1024
    return max(1, min(int(target_bytes // estimated_row_bytes), _MAX_CHUNK_SIZE))


class Pipeline(ABC):
    """Base class for ETL pipelines, with chunk-oriented lifecycle hooks.

    Existing pipelines can keep implementing ``extract``, ``transform`` and
    ``load``. To stream large sources, override ``iter_extract`` to yield one
    bounded input chunk at a time. Each chunk is transformed and loaded before
    the next one is requested.
    """

    name: str
    source_id: str

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        chunk_size: int | None = None,
        neo4j_database: str | None = None,
        history: bool = False,
    ) -> None:
        self.driver = driver
        self.data_dir = data_dir
        self.limit = limit
        self.chunk_size = chunk_size if chunk_size is not None else calculate_dynamic_chunksize()
        self.neo4j_database = neo4j_database or os.getenv("NEO4J_DATABASE", "neo4j")
        self.history = history
        self.rows_in = 0
        self.rows_loaded = 0
        source_key = getattr(self, "source_id", getattr(self, "name", "unknown_source"))
        self.run_id = f"{source_key}_{datetime.now(tz=UTC).strftime('%Y%m%d%H%M%S')}"

    @abstractmethod
    def extract(self) -> pd.DataFrame | list[Any] | dict[str, Any]:
        """Extract input data for a pipeline run."""

    @abstractmethod
    def transform(self, data: Any) -> Any:
        """Normalize and prepare extracted data for loading."""

    @abstractmethod
    def load(self, data: Any) -> None:
        """Load transformed data into Neo4j."""

    def iter_extract(self) -> Iterator[Any]:
        """Yield extracted input units; override this to stream source chunks.

        The default preserves the existing pipeline contract by yielding the
        complete result from ``extract`` once.
        """
        yield self.extract()

    def transform_chunk(self, data: Any) -> Any:
        """Transform one input unit. Override for chunk-specific behavior."""
        return self.transform(data)

    def load_chunk(self, data: Any) -> None:
        """Load one transformed unit. Override for chunk-specific behavior."""
        self.load(data)

    def finalize(self) -> None:
        """Run once after the last chunk and before marking the pipeline loaded."""

    def run(self) -> None:
        """Execute extraction, transformation and loading one unit at a time."""
        started_at = datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._upsert_ingestion_run(status="running", started_at=started_at)
        try:
            logger.info("[%s] Starting chunk-oriented ETL...", self.name)
            chunks_processed = 0
            for chunks_processed, raw_chunk in enumerate(self.iter_extract(), start=1):
                logger.info("[%s] Transforming chunk %d...", self.name, chunks_processed)
                transformed_chunk = self.transform_chunk(raw_chunk)
                # Drop the raw reference before Neo4j writes so the peak does
                # not include both full representations of this chunk.
                del raw_chunk

                logger.info("[%s] Loading chunk %d...", self.name, chunks_processed)
                self.load_chunk(transformed_chunk)
                del transformed_chunk

            self.finalize()
            finished_at = datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            self._upsert_ingestion_run(
                status="loaded",
                started_at=started_at,
                finished_at=finished_at,
            )
            logger.info("[%s] Pipeline complete (%d chunks).", self.name, chunks_processed)
        except Exception as exc:
            finished_at = datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            self._upsert_ingestion_run(
                status="quality_fail",
                started_at=started_at,
                finished_at=finished_at,
                error=str(exc)[:1000],
            )
            raise

    def _upsert_ingestion_run(
        self,
        *,
        status: str,
        started_at: str | None = None,
        finished_at: str | None = None,
        error: str | None = None,
    ) -> None:
        """Persist ingestion run state for operational traceability."""
        source_id = getattr(self, "source_id", getattr(self, "name", "unknown_source"))
        query = (
            "MERGE (r:IngestionRun {run_id: $run_id}) "
            "SET r.source_id = $source_id, "
            "    r.status = $status, "
            "    r.started_at = coalesce($started_at, r.started_at), "
            "    r.finished_at = coalesce($finished_at, r.finished_at), "
            "    r.error = coalesce($error, r.error), "
            "    r.rows_in = $rows_in, "
            "    r.rows_loaded = $rows_loaded"
        )
        run_id = getattr(self, "run_id", f"{source_id}_manual")
        params = {
            "run_id": run_id,
            "source_id": source_id,
            "status": status,
            "started_at": started_at,
            "finished_at": finished_at,
            "error": error,
            "rows_in": self.rows_in,
            "rows_loaded": self.rows_loaded,
        }
        try:
            with self.driver.session(database=self.neo4j_database) as session:
                session.run(query, params)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[%s] failed to persist IngestionRun: %s", self.name, exc)
