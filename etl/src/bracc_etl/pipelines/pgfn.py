from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from bracc_etl.base import Pipeline

if TYPE_CHECKING:
    from neo4j import Driver
from bracc_etl.loader import Neo4jBatchLoader
from bracc_etl.transforms import (
    format_cnpj,
    normalize_name,
    parse_date,
    strip_document,
)

logger = logging.getLogger(__name__)


class PgfnPipeline(Pipeline):
    """ETL pipeline for PGFN active tax debt (divida ativa da Uniao).

    Ingests company-only records (CNPJ). Person CPFs are pre-masked by PGFN
    and cannot be matched to existing Person nodes.
    Only PRINCIPAL debtors are loaded to avoid double-counting.
    """

    name = "pgfn"
    source_id = "pgfn"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)
        self._seen_inscricoes: sqlite3.Connection | None = None
        self._processed_finances = 0

    def _parse_value(self, value: str) -> float:
        """Parse numeric value (may use comma as decimal sep)."""
        if not value or not value.strip():
            return 0.0
        cleaned = value.strip().replace(",", ".")
        try:
            return float(cleaned)
        except ValueError:
            return 0.0

    def extract(self) -> list[Path]:
        pgfn_dir = Path(self.data_dir) / "pgfn"
        csv_files: list[Path] = []
        if not pgfn_dir.exists():
            logger.warning("[%s] Data directory not found: %s", self.name, pgfn_dir)
            return []
        csv_files = sorted(pgfn_dir.glob("arquivo_lai_SIDA_*_*.csv"))
        if not csv_files:
            logger.warning("[%s] No PGFN CSV files found in %s", self.name, pgfn_dir)
            return []
        logger.info("[pgfn] Found %d CSV files to process", len(csv_files))
        return csv_files

    def iter_extract(self) -> Iterator[tuple[Path, pd.DataFrame]]:
        """Yield bounded source chunks while tracking seen inscription IDs on disk."""
        files = self.extract()
        if not files:
            return

        self._processed_finances = 0
        connection = sqlite3.connect("")
        self._seen_inscricoes = connection
        try:
            connection.execute(
                "CREATE TABLE seen_inscricoes (inscricao TEXT PRIMARY KEY)",
            )
            columns = [
                "TIPO_PESSOA", "TIPO_DEVEDOR", "CPF_CNPJ", "NUMERO_INSCRICAO",
                "VALOR_CONSOLIDADO", "DATA_INSCRICAO", "NOME_DEVEDOR",
                "SITUACAO_INSCRICAO", "RECEITA_PRINCIPAL", "INDICADOR_AJUIZADO",
            ]
            for path in files:
                for chunk in pd.read_csv(
                    path,
                    dtype=str,
                    delimiter=";",
                    encoding="latin-1",
                    keep_default_na=False,
                    chunksize=self.chunk_size,
                    usecols=columns,
                ):
                    if self.limit and self._processed_finances >= self.limit:
                        return
                    yield path, chunk
        finally:
            connection.close()
            self._seen_inscricoes = None

    def transform(
        self, data: tuple[Path, pd.DataFrame] | list[Path],
    ) -> dict[str, list[dict[str, Any]]]:
        if isinstance(data, tuple):
            path, chunk = data
            logger.debug("[pgfn] Transforming chunk from %s", path.name)
            return self._transform_chunk(chunk)

        # Compatibility path for direct callers passing the original file list.
        connection = sqlite3.connect("")
        previous_seen = self._seen_inscricoes
        previous_count = self._processed_finances
        self._seen_inscricoes = connection
        self._processed_finances = 0
        connection.execute("CREATE TABLE seen_inscricoes (inscricao TEXT PRIMARY KEY)")
        result = {"finances": [], "relationships": []}
        try:
            for path in data:
                for chunk in pd.read_csv(
                    path,
                    dtype=str,
                    delimiter=";",
                    encoding="latin-1",
                    keep_default_na=False,
                    chunksize=self.chunk_size,
                ):
                    transformed = self._transform_chunk(chunk)
                    result["finances"].extend(transformed["finances"])
                    result["relationships"].extend(transformed["relationships"])
            return result
        finally:
            connection.close()
            self._seen_inscricoes = previous_seen
            self._processed_finances = previous_count

    def _transform_chunk(self, chunk: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
        finances: list[dict[str, Any]] = []
        relationships: list[dict[str, Any]] = []
        if self.limit and self._processed_finances >= self.limit:
            return {"finances": finances, "relationships": relationships}

        skipped_pf = 0
        skipped_corresponsavel = 0
        skipped_bad_cnpj = 0
        mask_pj = chunk["TIPO_PESSOA"].str.contains("jur", case=False, na=False)
        mask_principal = chunk["TIPO_DEVEDOR"] == "PRINCIPAL"
        skipped_pf += int((~mask_pj).sum())
        skipped_corresponsavel += int((mask_pj & ~mask_principal).sum())
        filtered = chunk.loc[mask_pj & mask_principal]

        for row in filtered.itertuples(index=False):
            cnpj_raw = str(getattr(row, "CPF_CNPJ")).strip()
            digits = strip_document(cnpj_raw)
            if len(digits) != 14:
                skipped_bad_cnpj += 1
                continue

            inscricao = str(getattr(row, "NUMERO_INSCRICAO")).strip()
            if not inscricao:
                continue
            if self._seen_inscricoes is not None:
                cursor = self._seen_inscricoes.execute(
                    "INSERT OR IGNORE INTO seen_inscricoes VALUES (?)", (inscricao,),
                )
                if cursor.rowcount == 0:
                    continue

            cnpj_formatted = format_cnpj(cnpj_raw)
            finance_id = f"pgfn_{inscricao}"
            valor = self._parse_value(str(getattr(row, "VALOR_CONSOLIDADO")))
            date = parse_date(str(getattr(row, "DATA_INSCRICAO")))
            nome = normalize_name(str(getattr(row, "NOME_DEVEDOR")))
            situacao = str(getattr(row, "SITUACAO_INSCRICAO")).strip()
            receita = str(getattr(row, "RECEITA_PRINCIPAL")).strip()
            ajuizado = str(getattr(row, "INDICADOR_AJUIZADO")).strip()

            finances.append({
                "finance_id": finance_id,
                "type": "divida_ativa",
                "inscription_number": inscricao,
                "value": valor,
                "date": date,
                "situation": situacao,
                "revenue_type": receita,
                "court_action": ajuizado,
                "source": "pgfn",
            })
            relationships.append({
                "source_key": cnpj_formatted,
                "target_key": finance_id,
                "value": valor,
                "date": date,
                "company_name": nome,
            })
            self._processed_finances += 1
            if self.limit and self._processed_finances >= self.limit:
                break

        dict_result = {
            "finances": finances,
            "relationships": relationships,
        }

        logger.info(
            "[pgfn] Transformed %d Finance nodes, %d relationships",
            len(dict_result["finances"]),
            len(dict_result["relationships"]),
        )
        logger.info(
            "[pgfn] Skipped: %d person (masked CPF), %d co-responsible, %d bad CNPJ",
            skipped_pf,
            skipped_corresponsavel,
            skipped_bad_cnpj,
        )
        return dict_result

    def load(self, data: dict[str, list[dict[str, Any]]]) -> None:
        loader = Neo4jBatchLoader(self.driver)
        finances = data.get("finances", [])
        relationships = data.get("relationships", [])

        if finances:
            loaded = loader.load_nodes("Finance", finances, key_field="finance_id")
            logger.info("[pgfn] Loaded %d Finance nodes", loaded)

        if relationships:
            query = (
                "UNWIND $rows AS row "
                "MERGE (c:Company {cnpj: row.source_key}) "
                "ON CREATE SET c.razao_social = row.company_name, c.name = row.company_name "
                "WITH c, row "
                "MATCH (f:Finance {finance_id: row.target_key}) "
                "MERGE (c)-[r:DEVE]->(f) "
                "SET r.value = row.value, "
                "    r.date = row.date"
            )
            loaded = loader.run_query_with_retry(query, relationships, batch_size=2000)
            logger.info("[pgfn] Loaded %d DEVE relationships", loaded)
