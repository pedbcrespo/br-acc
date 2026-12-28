from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from bracc_etl.base import Pipeline

if TYPE_CHECKING:
    from neo4j import Driver
from bracc_etl.loader import Neo4jBatchLoader
from bracc_etl.transforms import (
    deduplicate_rows,
    normalize_name,
)

logger = logging.getLogger(__name__)


def _make_debarment_id(firm_name: str, country: str, from_date: str) -> str:
    """Deterministic ID from firm name + country + from_date."""
    raw = f"{firm_name}|{country}|{from_date}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


class WorldBankPipeline(Pipeline):
    """ETL pipeline for World Bank Debarred Firms & Individuals.

    Data source: World Bank Group sanctions list (CSV).
    Loads InternationalSanction nodes with source_list='WORLD_BANK'.
    """

    name = "world_bank"
    source_id = "world_bank"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)
        self._seen_sanction_ids: set[str] = set()

    def extract(self) -> pd.DataFrame:
        """Compatibility extraction for callers requesting the full CSV."""
        chunks = list(self.iter_extract())
        if not chunks:
            return pd.DataFrame()
        return pd.concat(chunks, ignore_index=True)

    def iter_extract(self) -> Iterator[pd.DataFrame]:
        """Yield World Bank debarment records in bounded chunks."""
        self._seen_sanction_ids.clear()
        wb_dir = Path(self.data_dir) / "world_bank"
        csv_path = wb_dir / "debarred.csv"
        if not csv_path.exists():
            logger.warning("[world_bank] debarred.csv not found at %s", csv_path)
            return

        columns = {
            "Firm Name", "SUPP_NAME", "Country", "COUNTRY_NAME", "From Date",
            "DEBAR_FROM_DATE", "To Date", "DEBAR_TO_DATE", "Grounds", "DEBAR_REASON",
        }
        remaining = self.limit if self.limit else None
        total = 0
        for chunk in pd.read_csv(
            csv_path,
            dtype=str,
            keep_default_na=False,
            chunksize=self.chunk_size,
            usecols=lambda column: column in columns,
        ):
            if remaining is not None:
                if remaining <= 0:
                    return
                chunk = chunk.head(remaining)
                remaining -= len(chunk)
            if not chunk.empty:
                total += len(chunk)
                yield chunk
        logger.info("[world_bank] Extracted %d rows", total)

    def transform_chunk(
        self, data: pd.DataFrame
    ) -> dict[str, list[dict[str, Any]]]:
        result = self.transform(data)
        new_rows = [
            sanction for sanction in result["sanctions"]
            if sanction["sanction_id"] not in self._seen_sanction_ids
        ]
        self._seen_sanction_ids.update(row["sanction_id"] for row in new_rows)
        result["sanctions"] = new_rows
        return result

    def transform(self, data: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
        sanctions: list[dict[str, Any]] = []
        indexes = {name: idx for idx, name in enumerate(data.columns)}

        def value(row: tuple[Any, ...], *columns: str) -> str:
            for column in columns:
                index = indexes.get(column)
                if index is not None and str(row[index]).strip():
                    return str(row[index]).strip()
            return ""

        for row in data.itertuples(index=False, name=None):
            # Support both old column names (Firm Name) and new API format (SUPP_NAME)
            firm_name_raw = value(row, "Firm Name", "SUPP_NAME")
            if not firm_name_raw:
                continue

            country = value(row, "Country", "COUNTRY_NAME")
            from_date = value(row, "From Date", "DEBAR_FROM_DATE")
            to_date = value(row, "To Date", "DEBAR_TO_DATE")
            grounds = value(row, "Grounds", "DEBAR_REASON")

            sanction_id = _make_debarment_id(firm_name_raw, country, from_date)

            sanctions.append({
                "sanction_id": sanction_id,
                "name": normalize_name(firm_name_raw),
                "original_name": firm_name_raw,
                "country": country,
                "from_date": from_date,
                "to_date": to_date,
                "grounds": grounds,
                "source": "world_bank",
                "source_list": "WORLD_BANK",
            })

        sanctions = deduplicate_rows(sanctions, ["sanction_id"])
        logger.info(
            "[world_bank] Transformed %d InternationalSanction nodes",
            len(sanctions),
        )
        return {"sanctions": sanctions}

    def load(self, dict_result: dict[str, list[dict[str, Any]]]) -> None:
        loader = Neo4jBatchLoader(self.driver)

        if dict_result["sanctions"]:
            loaded = loader.load_nodes(
                "InternationalSanction",
                dict_result["sanctions"],
                key_field="sanction_id",
            )
            logger.info("[world_bank] Loaded %d InternationalSanction nodes", loaded)
