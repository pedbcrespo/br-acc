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
from bracc_etl.transforms import (
    deduplicate_rows,
    format_cnpj,
    normalize_name,
    strip_document,
)

logger = logging.getLogger(__name__)


def _parse_brl(value: str) -> float | None:
    """Parse Brazilian currency format: 1.234.567,89 -> 1234567.89."""
    clean = value.strip().replace(".", "").replace(",", ".")
    try:
        return float(clean)
    except (ValueError, TypeError):
        return None


class RenunciasPipeline(Pipeline):
    """ETL pipeline for Renúncias Fiscais (tax waivers/exemptions).

    Data source: Portal da Transparência CSV downloads.
    Loads TaxWaiver nodes linked to Company nodes by CNPJ.
    """

    name = "renuncias"
    source_id = "renuncias"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)

    def iter_extract(self) -> Iterator[pd.DataFrame]:
        """Yield records from relevant Renúncias Fiscais files in chunks."""
        data_dir = Path(self.data_dir) / "renuncias"
        remaining = self.limit if self.limit else None
        # Only process RenúnciasFiscais files (have amounts); skip
        # EmpresasHabilitadas and EmpresasImunesOuIsentas (no values).
        for csv_file in sorted(data_dir.glob("*.csv")):
            fname = csv_file.name
            if ("Ren" not in fname and "ren" not in fname) or "PorBen" in fname:
                continue
            for chunk in pd.read_csv(
                csv_file,
                dtype=str,
                delimiter=";",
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
        """Compatibility extraction for callers requesting a complete DataFrame."""
        chunks = list(self.iter_extract())
        if not chunks:
            return pd.DataFrame()
        return pd.concat(chunks, ignore_index=True)
    
    def transform(self, data: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
        if data is None or data.empty:
            return {"waivers": [], "company_rels": []}

        waivers: list[dict[str, Any]] = []
        company_rels: list[dict[str, Any]] = []
        indexes = {name: idx for idx, name in enumerate(data.columns)}

        def value(values: tuple[Any, ...], *columns: str) -> str:
            for column in columns:
                index = indexes.get(column)
                if index is not None:
                    result = str(values[index]).strip()
                    if result:
                        return result
            return ""

        for values in data.itertuples(index=False, name=None):
            cnpj_raw = value(values, "CNPJ").strip('"')
            digits = strip_document(cnpj_raw)

            if len(digits) != 14:
                continue

            cnpj_formatted = format_cnpj(cnpj_raw)
            name = normalize_name(value(values, "Razão Social", "Raz\xe3o Social"))
            tributo = value(values, "Tributo", "TRIBUTO")
            tipo = value(
                values,
                "Tipo Renúncia", "Tipo Ren\xfancia", "Benefício Fiscal", "Benef\xedcio Fiscal",
            )
            ano = value(values, "Ano-calendário", "Ano-calend\xe1rio", "ANO")
            valor_raw = value(
                values, "Valor Renúncia Fiscal (R$)", "Valor Ren\xfancia Fiscal (R$)",
            ) or "0"
            amount = _parse_brl(valor_raw)
            if amount is None or amount <= 0:
                continue

            id_source = f"{digits}_{ano}_{tributo}_{tipo}"
            waiver_id = hashlib.sha256(id_source.encode()).hexdigest()[:16]

            waivers.append({
                "waiver_id": waiver_id,
                "cnpj": cnpj_formatted,
                "beneficiary_name": name,
                "tax_type": tributo,
                "waiver_type": tipo,
                "year": ano,
                "amount": amount,
                "source": "renuncias_fiscais",
            })

            company_rels.append({
                "cnpj": cnpj_formatted,
                "waiver_id": waiver_id,
                "company_name": name,
            })

        waivers = deduplicate_rows(waivers, ["waiver_id"])
        company_rels = deduplicate_rows(company_rels, ["cnpj", "waiver_id"])
        logger.info(
            "Transformed %d waivers, %d company links",
            len(waivers),
            len(company_rels),
        )
        return {
            "waivers": waivers,
            "company_rels": company_rels,
        }

    def load(self, data: dict[str, list[dict[str, Any]]]) -> None:
        loader = Neo4jBatchLoader(self.driver)

        if data["waivers"]:
            loader.load_nodes("TaxWaiver", data["waivers"], key_field="waiver_id")

        if data["company_rels"]:
            query = (
                "UNWIND $rows AS row "
                "MERGE (c:Company {cnpj: row.cnpj}) "
                "ON CREATE SET c.razao_social = row.company_name "
                "WITH c, row "
                "MATCH (w:TaxWaiver {waiver_id: row.waiver_id}) "
                "MERGE (c)-[:RECEBEU_RENUNCIA]->(w)"
            )
            loader.run_query_with_retry(query, data["company_rels"])
