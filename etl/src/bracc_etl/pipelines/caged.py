from __future__ import annotations

import hashlib
import logging
import sqlite3
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from bracc_etl.base import Pipeline
from bracc_etl.loader import Neo4jBatchLoader

if TYPE_CHECKING:
    from neo4j import Driver

logger = logging.getLogger(__name__)

# CAGED tipo_movimentacao: 1 = admission, 2 = dismissal.
_MOVEMENT_TYPES: dict[str, str] = {
    "1": "admissao",
    "2": "desligamento",
    "3": "desligamento",
}

_REQUIRED_COLUMNS = (
    "ano",
    "mes",
    "sigla_uf",
    "id_municipio",
    "cnae_2_subclasse",
    "cbo_2002",
    "tipo_movimentacao",
    "salario_mensal",
)


def _generate_stats_id(
    year: str,
    month: str,
    uf: str,
    municipality_code: str,
    cnae_subclass: str,
    cbo_code: str,
    movement_type: str,
) -> str:
    """Deterministic id for aggregate CAGED buckets."""
    raw = "|".join([
        year,
        month.zfill(2),
        uf,
        municipality_code,
        cnae_subclass,
        cbo_code,
        movement_type,
    ])
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _build_movement_date(year: str, month: str) -> str:
    """Build YYYY-MM date string from year and month columns."""
    return f"{year}-{month.zfill(2)}"


def _parse_salary(raw: str) -> float | None:
    """Parse salary value to float. Handles both dot-decimal and comma-decimal."""
    cleaned = raw.strip().replace("\u2212", "-")
    if not cleaned or cleaned == "-":
        return None
    if "," in cleaned and "." in cleaned:
        cleaned = cleaned.replace(".", "").replace(",", ".")
    elif "," in cleaned:
        cleaned = cleaned.replace(",", ".")
    try:
        value = float(cleaned)
        return value if value >= 0 else None
    except ValueError:
        return None


class CagedPipeline(Pipeline):
    """ETL pipeline for CAGED labor movement data (aggregate-only mode).

    Input chunks are grouped in memory and merged into a temporary SQLite table
    on disk. This combines identical aggregate keys across chunks without
    retaining the complete source or all aggregate rows in process memory.
    """

    name = "caged"
    source_id = "caged"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)
        self._aggregation_temp: tempfile.TemporaryDirectory[str] | None = None
        self._aggregation_db: sqlite3.Connection | None = None

    def _open_aggregation_store(self) -> None:
        self._close_aggregation_store()
        self._aggregation_temp = tempfile.TemporaryDirectory(prefix="bracc-caged-")
        db_path = Path(self._aggregation_temp.name) / "aggregates.sqlite3"
        self._aggregation_db = sqlite3.connect(db_path)
        self._aggregation_db.execute("PRAGMA temp_store = FILE")
        self._aggregation_db.execute(
            "CREATE TABLE aggregates ("
            "stats_id TEXT PRIMARY KEY, "
            "year TEXT NOT NULL, month TEXT NOT NULL, movement_type TEXT NOT NULL, "
            "uf TEXT NOT NULL, municipality_code TEXT NOT NULL, "
            "cnae_subclass TEXT NOT NULL, cbo_code TEXT NOT NULL, "
            "total_movements INTEGER NOT NULL, admissions INTEGER NOT NULL, "
            "dismissals INTEGER NOT NULL, salary_sum REAL NOT NULL, "
            "salary_count INTEGER NOT NULL"
            ")"
        )

    def _close_aggregation_store(self) -> None:
        if self._aggregation_db is not None:
            self._aggregation_db.close()
            self._aggregation_db = None
        if self._aggregation_temp is not None:
            self._aggregation_temp.cleanup()
            self._aggregation_temp = None

    def extract(self) -> list[Path]:
        """List source files; contents are read incrementally in ``iter_extract``."""
        caged_dir = Path(self.data_dir) / "caged"
        csv_files = sorted(caged_dir.glob("caged_*.csv"))
        if not csv_files:
            logger.warning("No caged_*.csv files found in %s", caged_dir)
        return csv_files

    def iter_extract(self) -> Iterator[pd.DataFrame]:
        """Yield bounded CSV chunks and enforce ``limit`` across all files."""
        csv_files = self.extract()
        if not csv_files:
            return

        self._open_aggregation_store()
        remaining = self.limit
        for csv_file in csv_files:
            if remaining is not None and remaining <= 0:
                break

            logger.info("[caged] Reading %s", csv_file.name)
            read_options: dict[str, Any] = {
                "dtype": str,
                "keep_default_na": False,
                "chunksize": self.chunk_size,
                "usecols": lambda column: column in _REQUIRED_COLUMNS,
            }
            if remaining is not None:
                read_options["nrows"] = remaining

            reader = pd.read_csv(csv_file, **read_options)
            try:
                for chunk in reader:
                    yield chunk
                    if remaining is not None:
                        remaining -= len(chunk)
                        if remaining <= 0:
                            break
            finally:
                reader.close()

    def transform(self, data: pd.DataFrame) -> list[dict[str, Any]]:
        """Transform one chunk into compact partial aggregates."""
        self.rows_in += len(data)
        return self._transform_chunk(data)

    def _transform_chunk(self, data: pd.DataFrame) -> list[dict[str, Any]]:
        """Group only the required columns and avoid copying unrelated input."""
        if data.empty:
            return []

        work = pd.DataFrame(index=data.index)
        for column in _REQUIRED_COLUMNS:
            if column in data.columns:
                work[column] = data[column].astype("string").str.strip()
            else:
                work[column] = pd.Series("", index=data.index, dtype="string")

        work = work[(work["ano"] != "") & (work["mes"] != "")]
        if work.empty:
            return []

        raw_movement_types = work["tipo_movimentacao"]
        work["movement_type"] = raw_movement_types.map(_MOVEMENT_TYPES).fillna(
            raw_movement_types
        )
        work["salary"] = work["salario_mensal"].map(_parse_salary)
        group_columns = [
            "ano",
            "mes",
            "sigla_uf",
            "id_municipio",
            "cnae_2_subclasse",
            "cbo_2002",
            "movement_type",
        ]
        grouped = (
            work.groupby(group_columns, dropna=False, sort=False)
            .agg(
                total_movements=("movement_type", "size"),
                salary_sum=("salary", "sum"),
                salary_count=("salary", "count"),
            )
            .reset_index()
        )

        rows: list[dict[str, Any]] = []
        for values in grouped.itertuples(index=False, name=None):
            year, month, uf, municipality_code, cnae_subclass, cbo_code, movement_type = (
                str(value).strip() for value in values[:7]
            )
            total_movements = int(values[7])
            salary_sum = float(values[8] or 0.0)
            salary_count = int(values[9])
            stats_id = _generate_stats_id(
                year,
                month,
                uf,
                municipality_code,
                cnae_subclass,
                cbo_code,
                movement_type,
            )
            admissions = total_movements if movement_type == "admissao" else 0
            dismissals = total_movements if movement_type == "desligamento" else 0
            item: dict[str, Any] = {
                "stats_id": stats_id,
                "year": year,
                "month": month.zfill(2),
                "movement_date": _build_movement_date(year, month),
                "movement_type": movement_type,
                "uf": uf,
                "municipality_code": municipality_code,
                "cnae_subclass": cnae_subclass,
                "cbo_code": cbo_code,
                "total_movements": total_movements,
                "admissions": admissions,
                "dismissals": dismissals,
                "net_balance": admissions - dismissals,
                "salary_sum": salary_sum,
                "salary_count": salary_count,
                "identity_quality": "aggregate",
                "source": "caged",
            }
            if salary_count:
                item["avg_salary"] = salary_sum / salary_count
            rows.append(item)

        return rows

    def load(self, data: list[dict[str, Any]]) -> None:
        """Merge chunk aggregates into a disk-backed accumulator."""
        if not data:
            return
        if self._aggregation_db is None:
            raise RuntimeError("CAGED aggregation store was not initialized")

        query = (
            "INSERT INTO aggregates (stats_id, year, month, movement_type, uf, "
            "municipality_code, cnae_subclass, cbo_code, total_movements, admissions, "
            "dismissals, salary_sum, salary_count) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(stats_id) DO UPDATE SET "
            "total_movements = aggregates.total_movements + excluded.total_movements, "
            "admissions = aggregates.admissions + excluded.admissions, "
            "dismissals = aggregates.dismissals + excluded.dismissals, "
            "salary_sum = aggregates.salary_sum + excluded.salary_sum, "
            "salary_count = aggregates.salary_count + excluded.salary_count"
        )
        self._aggregation_db.executemany(
            query,
            (
                (
                    row["stats_id"],
                    row["year"],
                    row["month"],
                    row["movement_type"],
                    row["uf"],
                    row["municipality_code"],
                    row["cnae_subclass"],
                    row["cbo_code"],
                    row["total_movements"],
                    row["admissions"],
                    row["dismissals"],
                    row["salary_sum"],
                    row["salary_count"],
                )
                for row in data
            ),
        )
        self._aggregation_db.commit()

    def finalize(self) -> None:
        """Write globally combined aggregates to Neo4j in bounded batches."""
        if self._aggregation_db is None:
            return

        loader = Neo4jBatchLoader(self.driver)
        cursor = self._aggregation_db.execute(
            "SELECT stats_id, year, month, movement_type, uf, municipality_code, "
            "cnae_subclass, cbo_code, total_movements, admissions, dismissals, "
            "salary_sum, salary_count FROM aggregates ORDER BY stats_id"
        )
        fetch_size = max(1, min(self.chunk_size, 10_000))
        total_loaded = 0
        while rows := cursor.fetchmany(fetch_size):
            stats_rows: list[dict[str, Any]] = []
            for row in rows:
                (
                    stats_id,
                    year,
                    month,
                    movement_type,
                    uf,
                    municipality_code,
                    cnae_subclass,
                    cbo_code,
                    total_movements,
                    admissions,
                    dismissals,
                    salary_sum,
                    salary_count,
                ) = row
                item: dict[str, Any] = {
                    "stats_id": stats_id,
                    "year": year,
                    "month": month,
                    "movement_date": _build_movement_date(year, month),
                    "movement_type": movement_type,
                    "uf": uf,
                    "municipality_code": municipality_code,
                    "cnae_subclass": cnae_subclass,
                    "cbo_code": cbo_code,
                    "total_movements": total_movements,
                    "admissions": admissions,
                    "dismissals": dismissals,
                    "net_balance": admissions - dismissals,
                    "identity_quality": "aggregate",
                    "source": "caged",
                }
                if salary_count:
                    item["avg_salary"] = salary_sum / salary_count
                stats_rows.append(item)

            total_loaded += loader.load_nodes(
                "LaborStats",
                stats_rows,
                key_field="stats_id",
            )

        self.rows_loaded += total_loaded
        logger.info("[caged] Loaded %d globally aggregated LaborStats nodes", total_loaded)

    def run(self) -> None:
        """Ensure the temporary on-disk aggregate store is removed on failure too."""
        try:
            super().run()
        finally:
            self._close_aggregation_store()
