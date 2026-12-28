from __future__ import annotations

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
    format_cnpj,
    strip_document,
)

logger = logging.getLogger(__name__)


class HoldingsPipeline(Pipeline):
    """ETL pipeline for Brasil.IO company-company ownership (holdings) data.

    Creates HOLDING_DE relationships between existing Company nodes.
    A HOLDING_DE relationship means Company A holds shares in Company B
    (Company A is a corporate shareholder of Company B).
    """

    name = "holdings"
    source_id = "brasil_io_holdings"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)

    def iter_extract(self) -> Iterator[pd.DataFrame]:
        """Yield holding records in bounded CSV chunks."""
        holdings_dir = Path(self.data_dir) / "holdings"
        # Try gzipped CSV first, then plain CSV
        gz_path = holdings_dir / "holding.csv.gz"
        csv_path = holdings_dir / "holding.csv"

        read_opts: dict[str, Any] = {
            "dtype": str,
            "keep_default_na": False,
            "chunksize": self.chunk_size,
        }

        if gz_path.exists():
            logger.info("[holdings] Reading %s", gz_path)
            chunks = pd.read_csv(gz_path, compression="gzip", **read_opts)
        elif csv_path.exists():
            logger.info("[holdings] Reading %s", csv_path)
            chunks = pd.read_csv(csv_path, **read_opts)
        else:
            logger.warning(
                "[holdings] No holding.csv or holding.csv.gz found at %s", holdings_dir
            )
            return

        remaining = self.limit if self.limit else None
        for chunk in chunks:
            if remaining is not None:
                if remaining <= 0:
                    return
                chunk = chunk.head(remaining)
                remaining -= len(chunk)
            if not chunk.empty:
                yield chunk

    def extract(self) -> pd.DataFrame:
        """Compatibility extraction for callers requesting all records."""
        chunks = list(self.iter_extract())
        if not chunks:
            return pd.DataFrame()
        return pd.concat(chunks, ignore_index=True)

    def transform(self, data: pd.DataFrame) -> list[dict[str, Any]]:
        if data is None or data.empty:
            return []

        rels: list[dict[str, Any]] = []
        indexes = {name: idx for idx, name in enumerate(data.columns)}

        def value(values: tuple[Any, ...], *names: str) -> str:
            for name in names:
                index = indexes.get(name)
                if index is not None:
                    result = str(values[index]).strip()
                    if result:
                        return result
            return ""

        for values in data.itertuples(index=False, name=None):
            # Support both column naming conventions
            cnpj_empresa_raw = value(values, "cnpj_empresa", "cnpj")
            cnpj_socia_raw = value(values, "cnpj_socia", "holding_cnpj")

            # Validate both CNPJs have exactly 14 digits
            digits_empresa = strip_document(cnpj_empresa_raw)
            digits_socia = strip_document(cnpj_socia_raw)

            if len(digits_empresa) != 14 or len(digits_socia) != 14:
                continue

            cnpj_empresa = format_cnpj(digits_empresa)
            cnpj_socia = format_cnpj(digits_socia)

            # Skip self-holding (company owns itself)
            if cnpj_empresa == cnpj_socia:
                continue

            rels.append({
                "source_key": cnpj_socia,
                "target_key": cnpj_empresa,
            })

        holding_rels = deduplicate_rows(rels, ["source_key", "target_key"])

        logger.info(
            "[holdings] Transformed %d HOLDING_DE relationships",
            len(holding_rels),
        )
        return holding_rels

    def load(self, data: list[dict[str, Any]]) -> None:
        loader = Neo4jBatchLoader(self.driver)

        if data:
            query = (
                "UNWIND $rows AS row "
                "MATCH (holder:Company {cnpj: row.source_key}) "
                "MATCH (held:Company {cnpj: row.target_key}) "
                "MERGE (holder)-[:HOLDING_DE]->(held)"
            )
            loaded = loader.run_query_with_retry(query, data)
            logger.info("[holdings] Loaded %d HOLDING_DE relationships", loaded)
