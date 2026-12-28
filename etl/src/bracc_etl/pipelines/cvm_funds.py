"""ETL pipeline for CVM fund registry data (Fundos de Investimento).

Ingests fund registration data from CVM Dados Abertos (cad_fi.csv).
Creates Fund nodes linked to Company nodes via ADMINISTRA and GERE relationships.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from bracc_etl.base import Pipeline
from bracc_etl.loader import Neo4jBatchLoader
from bracc_etl.transforms import (
    deduplicate_rows,
    format_cnpj,
    normalize_name,
    strip_document,
)

if TYPE_CHECKING:
    from neo4j import Driver

logger = logging.getLogger(__name__)

# Keep all fund statuses — historical data valuable for connection analysis.
# Status is stored on each Fund node for downstream filtering.
_EXCLUDED_STATUSES: frozenset[str] = frozenset()


class CvmFundsPipeline(Pipeline):
    """ETL pipeline for CVM fund registry (cad_fi.csv)."""

    name = "cvm_funds"
    source_id = "cvm_funds"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        chunk_size: int = 50_000,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, chunk_size=chunk_size, **kwargs)
        self._processed_funds = 0

    def iter_extract(self) -> Iterator[pd.DataFrame]:
        """Read the CVM registry incrementally and yield bounded DataFrames."""
        cvm_funds_dir = Path(self.data_dir) / "cvm_funds"
        csv_path = cvm_funds_dir / "cad_fi.csv"

        if not csv_path.exists():
            msg = f"CVM fund registry file not found: {csv_path}"
            raise FileNotFoundError(msg)

        self._processed_funds = 0
        chunks = pd.read_csv(
            csv_path,
            sep=";",
            dtype=str,
            keep_default_na=False,
            encoding="latin-1",
            chunksize=self.chunk_size,
        )

        for chunk in chunks:
            if self.limit and self._processed_funds >= self.limit:
                return
            yield chunk

    def extract(self) -> pd.DataFrame:
        """Compatibility extraction for callers requesting a complete DataFrame."""
        chunks = list(self.iter_extract())
        if not chunks:
            return pd.DataFrame()
        return pd.concat(chunks, ignore_index=True)

    def transform(self, data: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
        if data is None or data.empty:
            return {"funds": [], "admin_rels": [], "manager_rels": []}

        funds: list[dict[str, Any]] = []
        column_indexes = {name: index for index, name in enumerate(data.columns)}

        def value(values: tuple[Any, ...], column: str) -> str:
            index = column_indexes.get(column)
            return str(values[index]) if index is not None else ""

        for values in data.itertuples(index=False, name=None):
            fund_digits = strip_document(value(values, "CNPJ_FUNDO").strip())
            if len(fund_digits) != 14:
                continue

            status = value(values, "SIT").strip().upper()
            if status in _EXCLUDED_STATUSES:
                continue

            admin_digits = strip_document(value(values, "CNPJ_ADMIN").strip())
            admin_cnpj = format_cnpj(admin_digits) if len(admin_digits) == 14 else ""

            # Manager CNPJ (can be PF or PJ — only use PJ)
            manager_digits = strip_document(value(values, "CPF_CNPJ_GESTOR").strip())
            manager_cnpj = ""
            if value(values, "PF_PJ_GESTOR").strip().upper() == "PJ" and len(manager_digits) == 14:
                manager_cnpj = format_cnpj(manager_digits)

            funds.append({
                "fund_cnpj": format_cnpj(fund_digits),
                "fund_name": normalize_name(value(values, "DENOM_SOCIAL")),
                "fund_type": value(values, "CLASSE").strip(),
                "administrator_cnpj": admin_cnpj,
                "administrator_name": normalize_name(value(values, "ADMIN")),
                "manager_cnpj": manager_cnpj,
                "manager_name": normalize_name(value(values, "GESTOR")),
                "status": status,
                "source": "cvm_funds",
            })

        selected_funds = deduplicate_rows(funds, ["fund_cnpj"])
        if self.limit:
            remaining = max(0, self.limit - self._processed_funds)
            selected_funds = selected_funds[:remaining]
            self._processed_funds += len(selected_funds)

        admin_rels = deduplicate_rows(
            [
                {
                    "source_key": fund["administrator_cnpj"],
                    "target_key": fund["fund_cnpj"],
                    "admin_name": fund["administrator_name"],
                }
                for fund in selected_funds if fund["administrator_cnpj"]
            ],
            ["source_key", "target_key"],
        )
        manager_rels = deduplicate_rows(
            [
                {
                    "source_key": fund["manager_cnpj"],
                    "target_key": fund["fund_cnpj"],
                    "manager_name": fund["manager_name"],
                }
                for fund in selected_funds if fund["manager_cnpj"]
            ],
            ["source_key", "target_key"],
        )
        dict_result = {
            "funds": selected_funds,
            "admin_rels": admin_rels,
            "manager_rels": manager_rels,
        }

        logger.info(
            "[cvm_funds] Transformed: %d funds, %d ADMINISTRA rels, %d GERE rels",
            len(dict_result["funds"]),
            len(dict_result["admin_rels"]),
            len(dict_result["manager_rels"]),
        )

        return dict_result

    def load(self, data: dict[str, list[dict[str, Any]]]) -> None:
        loader = Neo4jBatchLoader(self.driver)

        if data["funds"]:
            loaded = loader.load_nodes("Fund", data["funds"], key_field="fund_cnpj")
            logger.info("[cvm_funds] Loaded %d Fund nodes", loaded)

        if data["admin_rels"]:
            query = (
                "UNWIND $rows AS row "
                "MERGE (c:Company {cnpj: row.source_key}) "
                "ON CREATE SET c.razao_social = row.admin_name, c.name = row.admin_name "
                "WITH c, row "
                "MATCH (f:Fund {fund_cnpj: row.target_key}) "
                "MERGE (c)-[:ADMINISTRA]->(f)"
            )
            loaded = loader.run_query_with_retry(query, data["admin_rels"], batch_size=500)
            logger.info("[cvm_funds] Loaded %d ADMINISTRA relationships", loaded)

        if data["manager_rels"]:
            query = (
                "UNWIND $rows AS row "
                "MERGE (c:Company {cnpj: row.source_key}) "
                "ON CREATE SET c.razao_social = row.manager_name, c.name = row.manager_name "
                "WITH c, row "
                "MATCH (f:Fund {fund_cnpj: row.target_key}) "
                "MERGE (c)-[:GERE]->(f)"
            )
            loaded = loader.run_query_with_retry(query, data["manager_rels"], batch_size=500)
            logger.info("[cvm_funds] Loaded %d GERE relationships", loaded)
