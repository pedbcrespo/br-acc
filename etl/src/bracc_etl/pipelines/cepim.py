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

_CEPIM_COLUMNS = frozenset({
    "CNPJ ENTIDADE",
    "NOME ENTIDADE",
    "NÚMERO CONVÊNIO",
    "ÓRGÃO CONCEDENTE",
    "MOTIVO IMPEDIMENTO",
    "MOTIVO DO IMPEDIMENTO",
})


def _generate_ngo_id(cnpj_digits: str, agreement_number: str) -> str:
    """Deterministic ID from CNPJ digits + agreement number."""
    raw = f"{cnpj_digits}:{agreement_number}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


class CepimPipeline(Pipeline):
    """ETL pipeline for CEPIM (Cadastro de Entidades Privadas sem Fins Lucrativos Impedidas)."""

    name = "cepim"
    source_id = "cepim"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)

    def extract(self) -> pd.io.parsers.TextFileReader | pd.DataFrame:
        """Open the CEPIM CSV as a chunked reader over required columns."""
        csv_path = Path(self.data_dir) / "cepim" / "cepim.csv"
        if not csv_path.is_file():
            logger.warning("[cepim] CSV file not found: %s", csv_path)
            return pd.DataFrame()

        options: dict[str, Any] = {
            "sep": ";",
            "dtype": str,
            "encoding": "latin-1",
            "keep_default_na": False,
            "chunksize": self.chunk_size,
            "usecols": lambda column: column in _CEPIM_COLUMNS,
        }
        if self.limit is not None:
            options["nrows"] = self.limit
        try:
            return pd.read_csv(csv_path, **options)
        except pd.errors.EmptyDataError:
            logger.info("[cepim] Empty CSV (treated as no data): %s", csv_path.name)
            return pd.DataFrame()

    def iter_extract(self) -> Iterator[pd.DataFrame]:
        """Yield CSV chunks and close the file reader even on failure."""
        extracted = self.extract()
        if isinstance(extracted, pd.DataFrame):
            if not extracted.empty:
                yield extracted
            return

        try:
            yield from extracted
        finally:
            extracted.close()

    def transform(self, data: pd.DataFrame) -> dict[str, Any]:
        """Transform one chunk without building a row-dictionary copy."""
        self.rows_in += len(data)
        indexes = {str(name): index for index, name in enumerate(data.columns)}

        def value(row: tuple[Any, ...], column: str) -> str:
            index = indexes.get(column)
            return str(row[index]).strip() if index is not None else ""

        ngos_by_id: dict[str, dict[str, Any]] = {}
        rels_by_ngo_id: dict[str, dict[str, str]] = {}
        for row in data.itertuples(index=False, name=None):
            cnpj_raw = value(row, "CNPJ ENTIDADE")
            digits = strip_document(cnpj_raw)
            if len(digits) != 14:
                continue

            cnpj_formatted = format_cnpj(cnpj_raw)
            name = normalize_name(value(row, "NOME ENTIDADE"))
            agreement_number = value(row, "NÚMERO CONVÊNIO")
            reason = value(row, "MOTIVO IMPEDIMENTO") or value(row, "MOTIVO DO IMPEDIMENTO")
            ngo_id = _generate_ngo_id(digits, agreement_number)

            ngos_by_id.setdefault(ngo_id, {
                "ngo_id": ngo_id,
                "cnpj": cnpj_formatted,
                "name": name,
                "reason": reason,
                "agreement_number": agreement_number,
                "agency": value(row, "ÓRGÃO CONCEDENTE"),
                "source": "cepim",
            })
            rels_by_ngo_id.setdefault(
                ngo_id,
                {"source_key": cnpj_formatted, "target_key": ngo_id},
            )

        ngos = list(ngos_by_id.values())
        company_rels = list(rels_by_ngo_id.values())
        logger.info(
            "[cepim] Transformed %d rows into %d barred NGOs",
            len(data),
            len(ngos),
        )
        return {"ngos": ngos, "company_rels": company_rels}

    def load(self, data: dict[str, Any]) -> None:
        """Load one chunk and create each Company node only once in that chunk."""
        ngos = data.get("ngos", [])
        company_rels = data.get("company_rels", [])
        if not ngos:
            return

        loader = Neo4jBatchLoader(self.driver)
        self.rows_loaded += loader.load_nodes("BarredNGO", ngos, key_field="ngo_id")

        if not company_rels:
            return

        company_keys = dict.fromkeys(rel["source_key"] for rel in company_rels)
        companies = [{"cnpj": cnpj} for cnpj in company_keys]
        self.rows_loaded += loader.load_nodes("Company", companies, key_field="cnpj")

        query = (
            "UNWIND $rows AS row "
            "MATCH (c:Company {cnpj: row.source_key}) "
            "MATCH (b:BarredNGO {ngo_id: row.target_key}) "
            "MERGE (c)-[:IMPEDIDA]->(b)"
        )
        self.rows_loaded += loader.run_query_with_retry(
            query,
            company_rels,
            batch_size=min(2_000, len(company_rels)),
        )
