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
from bracc_etl.transforms import deduplicate_rows, normalize_name

logger = logging.getLogger(__name__)


def _generate_case_id(case_class: str, case_number: str, year: str) -> str:
    """Deterministic ID from case class + number + year."""
    raw = f"{case_class}:{case_number}:{year}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


class StfPipeline(Pipeline):
    """ETL pipeline for STF (Supremo Tribunal Federal) decisions.

    Data source: BigQuery table basedosdados.br_stf_corte_aberta.decisoes,
    pre-exported to CSV via download script.
    """

    name = "stf"
    source_id = "stf"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)

    def extract(self) -> pd.DataFrame:
        """Compatibility extraction for callers requesting the complete file."""
        chunks = list(self.iter_extract())
        if not chunks:
            return pd.DataFrame()
        return pd.concat(chunks, ignore_index=True)

    def iter_extract(self) -> Iterator[pd.DataFrame]:
        """Yield decision rows from the source CSV in bounded chunks."""
        stf_dir = Path(self.data_dir) / "stf"
        csv_path = stf_dir / "decisoes.csv"
        if not csv_path.exists():
            logger.warning("STF decisions file not found: %s", csv_path)
            return

        columns = {
            "classe", "numero", "ano", "relator", "tipo_decisao", "andamento",
            "data_decisao", "assunto", "assunto_processo", "procedencia", "ramo_direito",
        }
        remaining = self.limit if self.limit else None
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
                yield chunk

    def transform(self, data: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
        cases: list[dict[str, Any]] = []
        rapporteur_rels: list[dict[str, Any]] = []
        indexes = {name: idx for idx, name in enumerate(data.columns)}

        def value(row: tuple[Any, ...], *columns: str) -> str:
            for column in columns:
                index = indexes.get(column)
                if index is not None and str(row[index]).strip():
                    return str(row[index]).strip()
            return ""

        for row in data.itertuples(index=False, name=None):
            case_class = value(row, "classe")
            case_number = value(row, "numero")
            year = value(row, "ano")

            if not case_class or not case_number or not year:
                continue

            case_id = _generate_case_id(case_class, case_number, year)
            rapporteur = normalize_name(value(row, "relator"))
            decision_type = value(row, "tipo_decisao", "andamento")
            decision_date = value(row, "data_decisao")
            subject = value(row, "assunto", "assunto_processo")
            origin = value(row, "procedencia", "ramo_direito")

            case: dict[str, Any] = {
                "case_id": case_id,
                "case_class": case_class,
                "case_number": case_number,
                "year": year,
                "rapporteur": rapporteur,
                "decision_type": decision_type,
                "decision_date": decision_date,
                "subject": subject,
                "origin": origin,
                "source": "stf",
            }
            cases.append(case)

            if rapporteur:
                rapporteur_rels.append(
                    {
                        "source_key": rapporteur,
                        "target_key": case_id,
                    }
                )

        return {
            "cases": deduplicate_rows(cases, ["case_id"]),
            "rapporteur_rels": deduplicate_rows(
                rapporteur_rels, ["source_key", "target_key"]
            ),
        }

    def load(self, data: dict[str, list[dict[str, Any]]]) -> None:
        loader = Neo4jBatchLoader(self.driver)

        if data.get("cases"):
            loader.load_nodes("LegalCase", data["cases"], key_field="case_id")

        if data.get("rapporteur_rels"):
            query = (
                "UNWIND $rows AS row "
                "MATCH (p:Person {name: row.source_key}) "
                "MATCH (lc:LegalCase {case_id: row.target_key}) "
                "MERGE (p)-[:RELATOR_DE]->(lc)"
            )
            loader.run_query_with_retry(query, data["rapporteur_rels"])
