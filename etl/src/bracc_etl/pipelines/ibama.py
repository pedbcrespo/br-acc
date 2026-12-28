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


class IbamaPipeline(Pipeline):
    """ETL pipeline for IBAMA environmental enforcement data.

    Ingests embargoed areas (Termos de Embargo) from IBAMA open data.
    Each record links a person or company to an environmental embargo
    with associated infraction data, biome, area, and location.
    """

    name = "ibama"
    source_id = "ibama"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)

    def _parse_area(self, value: str) -> float:
        """Parse area in hectares (Brazilian decimal format: comma separator)."""
        value = value.strip().replace(",", ".")
        try:
            return float(value)
        except ValueError:
            return 0.0

    def _primary_biome(self, value: str) -> str:
        """Extract the primary biome from a comma-separated list."""
        value = value.strip()
        if not value:
            return ""
        return value.split(",")[0].strip()

    def iter_extract(self) -> Iterator[pd.DataFrame]:
        """Yield embargo records in bounded chunks, skipping the large WKT field."""
        ibama_dir = Path(self.data_dir) / "ibama"
        if not ibama_dir.exists():
            logger.warning("[%s] Data directory not found: %s", self.name, ibama_dir)
            return
        csv_path = ibama_dir / "areas_embargadas.csv"
        if not csv_path.exists():
            logger.warning("[%s] CSV file not found: %s", self.name, csv_path)
            return
        logger.info("[ibama] Reading %s", csv_path)
        remaining = self.limit if self.limit else None
        for chunk in pd.read_csv(
            csv_path,
            sep=";",
            dtype=str,
            encoding="utf-8",
            keep_default_na=False,
            on_bad_lines="skip",
            usecols=lambda c: c != "WKT_GEOM_AREA_EMBARGADA",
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
        """Compatibility extraction for callers requesting a complete DataFrame."""
        ibama_dir = Path(self.data_dir) / "ibama"
        csv_path = ibama_dir / "areas_embargadas.csv"
        if not csv_path.exists():
            return pd.DataFrame()
        raw = pd.read_csv(
            csv_path,
            sep=";",
            dtype=str,
            encoding="utf-8",
            keep_default_na=False,
            on_bad_lines="skip",
            usecols=lambda c: c != "WKT_GEOM_AREA_EMBARGADA",
        )
        return raw.head(self.limit) if self.limit else raw

    def transform(self, data: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
        if data is None or data.empty:
            return {
                "embargoes": [], "companies": [], "persons": [], "embargo_rels": [],
            }

        embargoes: list[dict[str, Any]] = []
        companies: list[dict[str, Any]] = []
        persons: list[dict[str, Any]] = []
        rels: list[dict[str, Any]] = []

        indexes = {name: idx for idx, name in enumerate(data.columns)}

        def value(values: tuple[Any, ...], column: str) -> str:
            index = indexes.get(column)
            return str(values[index]) if index is not None else ""

        for values in data.itertuples(index=False, name=None):
            seq = value(values, "SEQ_TAD").strip()
            if not seq:
                continue

            doc_raw = value(values, "CPF_CNPJ_EMBARGADO").strip()
            digits = strip_document(doc_raw)
            nome = normalize_name(value(values, "NOME_PESSOA_EMBARGADA"))
            is_company = len(digits) == 14
            is_person = len(digits) == 11

            if not is_company and not is_person:
                continue

            doc_formatted = format_cnpj(doc_raw) if is_company else format_cpf(doc_raw)

            embargo_id = f"ibama_embargo_{seq}"
            date_embargo = parse_date(value(values, "DAT_EMBARGO"))
            area_ha = self._parse_area(value(values, "QTD_AREA_EMBARGADA"))
            biome = self._primary_biome(value(values, "DES_TIPO_BIOMA"))
            uf = value(values, "SIG_UF_TAD").strip()
            municipio = value(values, "NOM_MUNICIPIO_TAD").strip()
            infraction_desc = value(values, "DES_INFRACAO").strip()[:500]
            auto_num = value(values, "NUM_AUTO_INFRACAO").strip()
            processo = value(values, "NUM_PROCESSO").strip()

            embargoes.append({
                "embargo_id": embargo_id,
                "date": date_embargo,
                "area_ha": area_ha,
                "biome": biome,
                "uf": uf,
                "municipio": municipio,
                "infraction": infraction_desc,
                "auto_infracao": auto_num,
                "processo": processo,
                "source": "ibama",
            })

            if is_company:
                companies.append({
                    "cnpj": doc_formatted,
                    "razao_social": nome,
                    "name": nome,
                })
            else:
                persons.append({
                    "cpf": doc_formatted,
                    "name": nome,
                })

            rels.append({
                "source_key": doc_formatted,
                "target_key": embargo_id,
                "is_company": is_company,
            })

        embargoes = deduplicate_rows(embargoes, ["embargo_id"])
        companies = deduplicate_rows(companies, ["cnpj"])
        persons = deduplicate_rows(persons, ["cpf"])
        embargo_rels = deduplicate_rows(rels, ["source_key", "target_key"])

        logger.info(
            "[ibama] Transformed: %d embargoes, %d companies, %d persons, %d rels",
            len(embargoes),
            len(companies),
            len(persons),
            len(embargo_rels),
        )

        return {
            "embargoes": embargoes,
            "companies": companies,
            "persons": persons,
            "embargo_rels": embargo_rels,
        }

    def load(self, data: dict[str, list[dict[str, Any]]]) -> None:
        loader = Neo4jBatchLoader(self.driver)

        if data["embargoes"]:
            logger.info("[ibama] Loading %d Embargo nodes...", len(data["embargoes"]))
            loader.load_nodes("Embargo", data["embargoes"], key_field="embargo_id")

        if data["companies"]:
            logger.info("[ibama] MERGEing %d Company nodes...", len(data["companies"]))
            loader.load_nodes("Company", data["companies"], key_field="cnpj")

        if data["persons"]:
            logger.info("[ibama] MERGEing %d Person nodes...", len(data["persons"]))
            loader.load_nodes("Person", data["persons"], key_field="cpf")

        if data["embargo_rels"]:
            logger.info("[ibama] Loading %d EMBARGADA rels...", len(data["embargo_rels"]))
            query = (
                "UNWIND $rows AS row "
                "MATCH (e:Embargo {embargo_id: row.target_key}) "
                "OPTIONAL MATCH (c:Company {cnpj: row.source_key}) "
                "OPTIONAL MATCH (p:Person {cpf: row.source_key}) "
                "WITH e, coalesce(c, p) AS entity "
                "WHERE entity IS NOT NULL "
                "MERGE (entity)-[:EMBARGADA]->(e)"
            )
            loader.run_query(query, data["embargo_rels"])

        logger.info("[ibama] Load complete.")
