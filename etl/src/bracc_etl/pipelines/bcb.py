from __future__ import annotations

import hashlib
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


def _generate_penalty_id(cnpj_digits: str, process_number: str, penalty_type: str) -> str:
    """Deterministic ID from CNPJ digits + process number + penalty type."""
    raw = f"{cnpj_digits}:{process_number}:{penalty_type}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _parse_brl_value(raw: str) -> float | None:
    """Parse Brazilian currency string (e.g. '1.500.000,50') to float."""
    cleaned = raw.strip().replace(".", "").replace(",", ".")
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


class BcbPipeline(Pipeline):
    """ETL pipeline for BCB (Banco Central do Brasil) penalties."""

    name = "bcb"
    source_id = "bcb"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)

    def extract(self) -> pd.io.parsers.TextFileReader:
        """Open the BCB CSV as a chunked reader instead of loading it all."""
        csv_path = Path(self.data_dir) / "bcb" / "penalidades.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"BCB penalties CSV not found: {csv_path}")

        read_options: dict[str, Any] = {
            "sep": ";",
            "dtype": str,
            "encoding": "latin-1",
            "keep_default_na": False,
            "chunksize": self.chunk_size,
        }
        if self.limit is not None:
            read_options["nrows"] = self.limit

        return pd.read_csv(csv_path, **read_options)

    def iter_extract(self) -> Iterator[pd.DataFrame]:
        """Yield each CSV chunk so the base lifecycle can load it immediately."""
        reader = self.extract()
        try:
            yield from reader
        finally:
            reader.close()

    def transform(self, data: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
        """Transform one chunk without materializing a second records list."""
        self.rows_in += len(data)
        columns = {str(name): index for index, name in enumerate(data.columns)}

        def value(row: tuple[Any, ...], column: str) -> str:
            index = columns.get(column)
            return str(row[index]) if index is not None else ""

        penalties_by_id: dict[str, dict[str, Any]] = {}
        company_rels_by_id: dict[str, dict[str, str]] = {}

        for row in data.itertuples(index=False, name=None):
            cnpj_raw = value(row, "CNPJ")
            digits = strip_document(cnpj_raw)
            if len(digits) != 14:
                continue

            cnpj_formatted = format_cnpj(cnpj_raw)
            institution_name = normalize_name(value(row, "Nome Instituição"))
            penalty_type = value(row, "Tipo Penalidade").strip()
            process_number = value(row, "Número Processo").strip()
            decision_date = value(row, "Data Decisão").strip()
            penalty_value = _parse_brl_value(value(row, "Valor Penalidade").strip())
            penalty_id = _generate_penalty_id(digits, process_number, penalty_type)

            penalty: dict[str, Any] = {
                "penalty_id": penalty_id,
                "cnpj": cnpj_formatted,
                "institution_name": institution_name,
                "penalty_type": penalty_type,
                "process_number": process_number,
                "decision_date": decision_date,
                "source": "bcb",
            }
            if penalty_value is not None:
                penalty["penalty_value"] = penalty_value

            penalties_by_id.setdefault(penalty_id, penalty)
            company_rels_by_id.setdefault(
                penalty_id,
                {"source_key": cnpj_formatted, "target_key": penalty_id},
            )

        penalties = list(penalties_by_id.values())
        company_rels = list(company_rels_by_id.values())
        logger.info(
            "[bcb] Transformed %d input rows into %d penalties and %d relationships",
            len(data),
            len(penalties),
            len(company_rels),
        )
        return {"penalties": penalties, "company_rels": company_rels}

    def load(self, data: dict[str, list[dict[str, Any]]]) -> None:
        """Load one transformed chunk and release its temporary company rows."""
        loader = Neo4jBatchLoader(self.driver)
        penalties = data.get("penalties", [])
        company_rels = data.get("company_rels", [])

        if penalties:
            loaded = loader.load_nodes("BCBPenalty", penalties, key_field="penalty_id")
            self.rows_loaded += loaded

        if not company_rels:
            return

        company_keys = dict.fromkeys(rel["source_key"] for rel in company_rels)
        companies = [{"cnpj": cnpj} for cnpj in company_keys]
        self.rows_loaded += loader.load_nodes("Company", companies, key_field="cnpj")

        query = (
            "UNWIND $rows AS row "
            "MATCH (c:Company {cnpj: row.source_key}) "
            "MATCH (b:BCBPenalty {penalty_id: row.target_key}) "
            "MERGE (c)-[:BCB_PENALIZADA]->(b)"
        )
        self.rows_loaded += loader.run_query_with_retry(
            query,
            company_rels,
            batch_size=min(2_000, len(company_rels)),
        )
