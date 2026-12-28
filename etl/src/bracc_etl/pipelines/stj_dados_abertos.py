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


def _generate_case_id(
    case_class: str, case_number: str, year: str,
) -> str:
    """Deterministic ID from case class + number + year."""
    raw = f"stj:{case_class}:{case_number}:{year}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


class StjPipeline(Pipeline):
    """ETL pipeline for STJ (Superior Tribunal de Justiça) decisions.

    Data source: dadosabertos.stj.jus.br — CSV export of
    Superior Court decisions and proceedings.
    """

    name = "stj_dados_abertos"
    source_id = "stj_dados_abertos"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)

    def extract(self) -> pd.DataFrame:
        """Compatibility extraction for callers that need the full DataFrame."""
        chunks = list(self.iter_extract())
        if not chunks:
            return pd.DataFrame()
        return pd.concat(chunks, ignore_index=True)

    def iter_extract(self) -> Iterator[pd.DataFrame]:
        """Yield decision records from the CSV in bounded chunks."""
        src_dir = Path(self.data_dir) / "stj_dados_abertos"
        csv_path = src_dir / "decisoes.csv"
        if not csv_path.exists():
            msg = f"STJ CSV not found: {csv_path}"
            raise FileNotFoundError(msg)

        columns = {
            "classe", "numero", "ano", "relator", "tipo_decisao",
            "data_decisao", "assunto", "uf_origem",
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
        logger.info("[stj] Extracted %d case records", total)

    def transform(self, data: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
        cases: list[dict[str, Any]] = []
        rapporteur_rels: list[dict[str, Any]] = []
        indexes = {name: idx for idx, name in enumerate(data.columns)}

        def value(row: tuple[Any, ...], column: str) -> str:
            index = indexes.get(column)
            return str(row[index]).strip() if index is not None else ""

        for row in data.itertuples(index=False, name=None):
            case_class = value(row, "classe")
            case_number = value(row, "numero")
            year = value(row, "ano")

            if not case_class or not case_number:
                continue

            case_id = _generate_case_id(
                case_class, case_number, year,
            )
            rapporteur = normalize_name(value(row, "relator"))
            decision_type = value(row, "tipo_decisao")
            decision_date = value(row, "data_decisao")
            subject = value(row, "assunto")
            origin_state = value(row, "uf_origem")

            cases.append({
                "case_id": case_id,
                "case_class": case_class,
                "case_number": case_number,
                "year": year,
                "rapporteur": rapporteur,
                "decision_type": decision_type,
                "decision_date": decision_date,
                "subject": subject,
                "origin_state": origin_state,
                "court": "STJ",
                "source": self.source_id,
            })

            if rapporteur:
                rapporteur_rels.append({
                    "source_key": rapporteur,
                    "target_key": case_id,
                })

        cases = deduplicate_rows(cases, ["case_id"])
        rapporteur_rels = deduplicate_rows(
            rapporteur_rels, ["source_key", "target_key"]
        )
        logger.info(
            "[stj] Transformed %d cases", len(cases),
        )
        return {"cases": cases, "rapporteur_rels": rapporteur_rels}

    def load(self, data: dict[str, list[dict[str, Any]]]) -> None:
        loader = Neo4jBatchLoader(self.driver)

        if data.get("cases"):
            loader.load_nodes(
                "LegalCase", data["cases"], key_field="case_id",
            )

        if data.get("rapporteur_rels"):
            query = (
                "UNWIND $rows AS row "
                "MERGE (p:Person {name: row.source_key}) "
                "WITH p, row "
                "MATCH (lc:LegalCase {case_id: row.target_key}) "
                "MERGE (p)-[:RELATOR_DE]->(lc)"
            )
            loader.run_query_with_retry(
                query, data["rapporteur_rels"],
            )
