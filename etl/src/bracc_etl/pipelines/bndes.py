from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from bracc_etl.base import Pipeline
from bracc_etl.loader import Neo4jBatchLoader
from bracc_etl.transforms import format_cnpj, normalize_name, strip_document

if TYPE_CHECKING:
    from neo4j import Driver

logger = logging.getLogger(__name__)


class BndesPipeline(Pipeline):
    """ETL pipeline for BNDES financing operations (non-automatic/direct)."""

    name = "bndes"
    source_id = "bndes"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)

    @staticmethod
    def _parse_value(value: str) -> float:
        """Parse Brazilian numeric format (1.234.567,89) to float."""
        value = value.strip()
        if not value:
            return 0.0
        cleaned = value.replace(".", "").replace(",", ".")
        try:
            return float(cleaned)
        except ValueError:
            return 0.0

    def extract(self) -> pd.io.parsers.TextFileReader | pd.DataFrame:
        """Open the BNDES CSV with bounded chunk reads."""
        csv_path = Path(self.data_dir) / "bndes" / "operacoes-nao-automaticas.csv"
        if not csv_path.is_file():
            logger.warning("[%s] CSV file not found: %s", self.name, csv_path)
            return pd.DataFrame()

        read_options: dict[str, Any] = {
            "dtype": str,
            "sep": ";",
            "encoding": "latin-1",
            "keep_default_na": False,
            "chunksize": self.chunk_size,
        }
        if self.limit is not None:
            read_options["nrows"] = self.limit

        return pd.read_csv(csv_path, **read_options)

    def iter_extract(self) -> Iterator[pd.DataFrame]:
        """Yield and close CSV chunks one at a time."""
        extracted = self.extract()
        if isinstance(extracted, pd.DataFrame):
            if not extracted.empty:
                yield extracted
            return

        try:
            yield from extracted
        finally:
            extracted.close()

    def transform(self, data: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
        """Transform one chunk without constructing row dictionaries first."""
        self.rows_in += len(data)
        column_indexes = {str(name): index for index, name in enumerate(data.columns)}

        def value(row: tuple[Any, ...], column: str) -> str:
            index = column_indexes.get(column)
            return str(row[index]) if index is not None else ""

        finances_by_id: dict[str, dict[str, Any]] = {}
        relationships_by_pair: dict[tuple[str, str], dict[str, Any]] = {}

        for row in data.itertuples(index=False, name=None):
            cnpj_raw = value(row, "cnpj").strip()
            digits = strip_document(cnpj_raw)
            if len(digits) != 14:
                continue

            contract = value(row, "numero_do_contrato").strip()
            if not contract:
                continue

            cnpj_formatted = format_cnpj(cnpj_raw)
            finance_id = f"bndes_{contract}"
            value_contracted = self._parse_value(value(row, "valor_contratado_reais"))
            value_disbursed = self._parse_value(value(row, "valor_desembolsado_reais"))
            date = value(row, "data_da_contratacao").strip()
            client_name = normalize_name(value(row, "cliente"))

            finances_by_id.setdefault(
                finance_id,
                {
                    "finance_id": finance_id,
                    "type": "bndes_loan",
                    "contract_number": contract,
                    "value": value_disbursed or value_contracted,
                    "value_contracted": value_contracted,
                    "value_disbursed": value_disbursed,
                    "date": date,
                    "description": value(row, "descricao_do_projeto").strip(),
                    "product": value(row, "produto").strip(),
                    "rate": value(row, "juros").strip(),
                    "uf": value(row, "uf").strip(),
                    "municipio": value(row, "municipio").strip(),
                    "sector": value(row, "setor_bndes").strip(),
                    "client_size": value(row, "porte_do_cliente").strip(),
                    "status": value(row, "situacao_do_contrato").strip(),
                    "source": "bndes",
                },
            )

            pair = (cnpj_formatted, finance_id)
            relationships_by_pair.setdefault(
                pair,
                {
                    "source_key": cnpj_formatted,
                    "target_key": finance_id,
                    "value_contracted": value_contracted,
                    "value_disbursed": value_disbursed,
                    "rate": value(row, "juros").strip(),
                    "date": date,
                    "client_name": client_name,
                },
            )

        finances = list(finances_by_id.values())
        relationships = list(relationships_by_pair.values())
        logger.info(
            "[bndes] Transformed %d input rows into %d Finance nodes and %d relationships",
            len(data),
            len(finances),
            len(relationships),
        )
        return {"finances": finances, "relationships": relationships}

    def load(self, data: dict[str, list[dict[str, Any]]]) -> None:
        """Load one chunk of finance nodes and company relationships."""
        loader = Neo4jBatchLoader(self.driver)
        finances = data.get("finances", [])
        relationships = data.get("relationships", [])

        if finances:
            loaded = loader.load_nodes("Finance", finances, key_field="finance_id")
            self.rows_loaded += loaded
            logger.info("[bndes] Loaded %d Finance nodes", loaded)

        if not relationships:
            return

        query = (
            "UNWIND $rows AS row "
            "MERGE (c:Company {cnpj: row.source_key}) "
            "ON CREATE SET c.razao_social = row.client_name, c.name = row.client_name "
            "WITH c, row "
            "MATCH (f:Finance {finance_id: row.target_key}) "
            "MERGE (c)-[r:RECEBEU_EMPRESTIMO]->(f) "
            "SET r.value_contracted = row.value_contracted, "
            "    r.value_disbursed = row.value_disbursed, "
            "    r.rate = row.rate, "
            "    r.date = row.date"
        )
        loaded = loader.run_query_with_retry(
            query,
            relationships,
            batch_size=min(2_000, len(relationships)),
        )
        self.rows_loaded += loaded
        logger.info("[bndes] Loaded %d RECEBEU_EMPRESTIMO relationships", loaded)
