from __future__ import annotations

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
    normalize_name,
    parse_date,
    strip_document,
)


class LeniencyPipeline(Pipeline):
    """ETL pipeline for Acordos de Leniencia (CGU leniency agreements)."""

    name = "leniency"
    source_id = "cgu_leniencia"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)

    def iter_extract(self) -> Iterator[pd.DataFrame]:
        """Yield bounded leniency CSV chunks for the base pipeline lifecycle."""
        leniency_dir = Path(self.data_dir) / "leniency"
        csv_path = leniency_dir / "leniencia.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Leniency data not found at {csv_path}")

        remaining = self.limit if self.limit else None
        for chunk in pd.read_csv(
            csv_path,
            dtype=str,
            encoding="latin-1",
            keep_default_na=False,
            chunksize=self.chunk_size,
        ):
            if remaining is not None:
                if remaining <= 0:
                    return
                chunk = chunk.head(remaining)
                remaining -= len(chunk)
            if not chunk.empty:
                yield chunk

    def extract(self) -> pd.DataFrame:
        """Compatibility extraction for callers requesting the full CSV."""
        leniency_dir = Path(self.data_dir) / "leniency"
        csv_path = leniency_dir / "leniencia.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Leniency data not found at {csv_path}")
        raw = pd.read_csv(csv_path, dtype=str, encoding="latin-1", keep_default_na=False)
        return raw.head(self.limit) if self.limit else raw

    def transform(self, data: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
        if data is None or data.empty:
            return {"agreements": [], "company_rels": []}

        agreements: list[dict[str, Any]] = []
        company_rels: list[dict[str, Any]] = []
        indexes = {name: idx for idx, name in enumerate(data.columns)}

        def value(values: tuple[Any, ...], column: str) -> str:
            index = indexes.get(column)
            return str(values[index]) if index is not None else ""

        for values in data.itertuples(index=False, name=None):
            cnpj_raw = value(values, "cnpj")
            digits = strip_document(cnpj_raw)

            if len(digits) != 14:
                continue

            cnpj_formatted = format_cnpj(cnpj_raw)
            nome = normalize_name(value(values, "razao_social"))
            start_date = parse_date(value(values, "data_inicio"))
            end_date_raw = parse_date(value(values, "data_fim"))
            end_date = end_date_raw if end_date_raw else None
            status = value(values, "situacao").strip()
            responsible_agency = value(values, "orgao_responsavel").strip()
            proceedings_raw = value(values, "qtd_processos").strip()
            proceedings_count = int(proceedings_raw) if proceedings_raw.isdigit() else 0

            leniency_id = f"leniencia_{digits}"

            agreements.append({
                "leniency_id": leniency_id,
                "cnpj": cnpj_formatted,
                "name": nome,
                "start_date": start_date,
                "end_date": end_date,
                "status": status,
                "responsible_agency": responsible_agency,
                "proceedings_count": proceedings_count,
                "source": "cgu_leniencia",
            })

            company_rels.append({
                "source_key": cnpj_formatted,
                "target_key": leniency_id,
                "company_name": nome,
            })

        return {
            "agreements": deduplicate_rows(agreements, ["leniency_id"]),
            "company_rels": deduplicate_rows(
                company_rels, ["source_key", "target_key"],
            ),
        }

    def load(self, data: dict[str, list[dict[str, Any]]]) -> None:
        loader = Neo4jBatchLoader(self.driver)

        if data["agreements"]:
            loader.load_nodes(
                "LeniencyAgreement", data["agreements"], key_field="leniency_id",
            )

        # Merge each company once per chunk instead of issuing one call per row.
        company_rows = deduplicate_rows(
            [
                {
                    "cnpj": rel["source_key"],
                    "name": rel["company_name"],
                    "razao_social": rel["company_name"],
                }
                for rel in data["company_rels"]
            ],
            ["cnpj"],
        )
        if company_rows:
            loader.load_nodes(
                "Company",
                company_rows,
                key_field="cnpj",
            )

        if data["company_rels"]:
            query = (
                "UNWIND $rows AS row "
                "MATCH (c:Company {cnpj: row.source_key}) "
                "MATCH (l:LeniencyAgreement {leniency_id: row.target_key}) "
                "MERGE (c)-[:FIRMOU_LENIENCIA]->(l)"
            )
            loader.run_query_with_retry(query, data["company_rels"])
