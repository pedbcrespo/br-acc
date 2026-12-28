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
    format_cpf,
    normalize_name,
    parse_date,
    strip_document,
)

logger = logging.getLogger(__name__)


class SanctionsPipeline(Pipeline):
    """ETL pipeline for CEIS/CNEP sanctions data."""

    name = "sanctions"
    source_id = "ceis_cnep"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)

    def iter_extract(self) -> Iterator[tuple[str, int, pd.DataFrame]]:
        """Yield CEIS and CNEP records in chunks with stable row offsets."""
        sanctions_dir = Path(self.data_dir) / "sanctions"
        if not sanctions_dir.exists():
            logger.warning("[%s] Data directory not found: %s", self.name, sanctions_dir)
            return
        ceis_path = sanctions_dir / "ceis.csv"
        cnep_path = sanctions_dir / "cnep.csv"
        if not ceis_path.exists() or not cnep_path.exists():
            logger.warning("[%s] Required CSV files not found in %s", self.name, sanctions_dir)
            return
        for sanction_type, path in (("CEIS", ceis_path), ("CNEP", cnep_path)):
            remaining = self.limit if self.limit else None
            offset = 0
            for chunk in pd.read_csv(
                path,
                dtype=str,
                encoding="latin-1",
                keep_default_na=False,
                chunksize=self.chunk_size,
                usecols=["cpf_cnpj", "nome", "data_inicio", "data_fim", "motivo"],
            ):
                if remaining is not None:
                    if remaining <= 0:
                        break
                    chunk = chunk.head(remaining)
                    remaining -= len(chunk)
                yield sanction_type, offset, chunk
                offset += len(chunk)

    def extract(self) -> dict[str, pd.DataFrame]:
        """Compatibility extraction for callers requesting complete DataFrames."""
        sanctions_dir = Path(self.data_dir) / "sanctions"
        return {
            "raw_ceis": pd.read_csv(
                sanctions_dir / "ceis.csv", dtype=str, encoding="latin-1", keep_default_na=False,
            ) if (sanctions_dir / "ceis.csv").exists() else pd.DataFrame(),
            "raw_cnep": pd.read_csv(
                sanctions_dir / "cnep.csv", dtype=str, encoding="latin-1", keep_default_na=False,
            ) if (sanctions_dir / "cnep.csv").exists() else pd.DataFrame(),
        }

    def _process_rows(
        self, df: pd.DataFrame, sanction_type: str, row_offset: int = 0,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        sanctions: list[dict[str, Any]] = []
        entities: list[dict[str, Any]] = []
        if df.empty:
            return sanctions, entities

        indexes = {name: idx for idx, name in enumerate(df.columns)}
        doc_idx = indexes["cpf_cnpj"]
        name_idx = indexes["nome"]
        start_idx = indexes["data_inicio"]
        end_idx = indexes["data_fim"]
        reason_idx = indexes["motivo"]
        for idx, values in enumerate(df.itertuples(index=False, name=None)):
            doc_raw = str(values[doc_idx])
            digits = strip_document(doc_raw)
            nome = normalize_name(str(values[name_idx]))
            is_company = len(digits) == 14

            if is_company:
                doc_formatted = format_cnpj(doc_raw)
            elif len(digits) == 11:
                doc_formatted = format_cpf(doc_raw)
            else:
                doc_formatted = digits

            sanction_id = f"{sanction_type}_{digits}_{row_offset + idx}"
            date_start = parse_date(str(values[start_idx]))
            date_end_raw = parse_date(str(values[end_idx]))
            date_end = date_end_raw if date_end_raw else None

            sanctions.append({
                "sanction_id": sanction_id,
                "type": sanction_type,
                "date_start": date_start,
                "date_end": date_end,
                "reason": str(values[reason_idx]).strip(),
                "source": sanction_type,
            })

            entity_label = "Company" if is_company else "Person"
            entity_key_field = "cnpj" if is_company else "cpf"

            entities.append({
                "source_key": doc_formatted,
                "target_key": sanction_id,
                "entity_label": entity_label,
                "entity_key_field": entity_key_field,
                "entity_name": nome,
                "entity_doc": doc_formatted,
            })

        return sanctions, entities

    def transform(
        self, data: tuple[str, int, pd.DataFrame] | dict[str, pd.DataFrame],
    ) -> dict[str, list[dict[str, Any]]]:
        if isinstance(data, tuple):
            sanction_type, offset, chunk = data
            sanctions, entities = self._process_rows(chunk, sanction_type, offset)
            return {
                "sanctions": deduplicate_rows(sanctions, ["sanction_id"]),
                "entities": entities,
            }

        raw_ceis = data.get("raw_ceis", pd.DataFrame())
        raw_cnep = data.get("raw_cnep", pd.DataFrame())
        ceis_sanctions, ceis_entities = self._process_rows(raw_ceis, "CEIS")
        cnep_sanctions, cnep_entities = self._process_rows(raw_cnep, "CNEP")

        all_sanctions = ceis_sanctions + cnep_sanctions
        all_entities = ceis_entities + cnep_entities

        return {
            "sanctions": deduplicate_rows(all_sanctions, ["sanction_id"]), 
            "entities": all_entities
        }

    def load(self, data: dict[str, list[dict[str, Any]]]) -> None:
        loader = Neo4jBatchLoader(self.driver)
        sanctions = data.get("sanctions", [])
        entities = data.get("entities", [])

        if sanctions:
            loader.load_nodes("Sanction", sanctions, key_field="sanction_id")

        company_nodes = deduplicate_rows(
            [
                {
                    "cnpj": entity["entity_doc"],
                    "name": entity["entity_name"],
                    "razao_social": entity["entity_name"],
                }
                for entity in entities if entity["entity_label"] == "Company"
            ],
            ["cnpj"],
        )
        person_nodes = deduplicate_rows(
            [
                {"cpf": entity["entity_doc"], "name": entity["entity_name"]}
                for entity in entities if entity["entity_label"] == "Person"
            ],
            ["cpf"],
        )
        if company_nodes:
            loader.load_nodes("Company", company_nodes, key_field="cnpj")
        if person_nodes:
            loader.load_nodes("Person", person_nodes, key_field="cpf")

        if entities:
            rel_rows = [
                {"source_key": entity["source_key"], "target_key": entity["target_key"]}
                for entity in entities
            ]

            query = (
                "UNWIND $rows AS row "
                "MATCH (s:Sanction {sanction_id: row.target_key}) "
                "OPTIONAL MATCH (c:Company {cnpj: row.source_key}) "
                "OPTIONAL MATCH (p:Person {cpf: row.source_key}) "
                "WITH s, coalesce(c, p) AS entity "
                "WHERE entity IS NOT NULL "
                "MERGE (entity)-[:SANCIONADA]->(s)"
            )
            loader.run_query_with_retry(query, rel_rows)
