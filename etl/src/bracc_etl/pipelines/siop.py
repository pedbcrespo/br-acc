from __future__ import annotations

import re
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
    format_cpf,
    normalize_name,
    strip_document,
)


def _parse_brl(value: str | None) -> float:
    """Parse Brazilian monetary string to float (e.g. '1.234.567,89')."""
    if not value:
        return 0.0
    cleaned = str(value).strip()
    cleaned = re.sub(r"[R$\s]", "", cleaned)
    if not cleaned:
        return 0.0
    if "," in cleaned:
        cleaned = cleaned.replace(".", "").replace(",", ".")
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def _classify_amendment_type(raw_type: str) -> str:
    """Normalize amendment type to a canonical category."""
    normalized = raw_type.strip().lower()
    if "individual" in normalized:
        return "individual"
    if "bancada" in normalized:
        return "bancada"
    if "comiss" in normalized:
        return "comissao"
    if "relator" in normalized:
        return "relator"
    return raw_type.strip()


class SiopPipeline(Pipeline):
    """ETL pipeline for SIOP parliamentary amendments detail.

    Source: Portal da Transparencia emendas-parlamentares yearly CSVs.
    Enriches existing Amendment nodes (from TransfereGov) or creates new ones
    with budget execution detail (authorized, committed, paid amounts),
    amendment type classification, program/action codes, and author linkage.
    """

    name = "siop"
    source_id = "siop"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)
        self._amendment_totals: dict[str, dict[str, Any]] = {}

    def extract(self) -> pd.DataFrame:
        """Compatibility extraction for callers that need a full DataFrame."""
        chunks = list(self.iter_extract())
        if not chunks:
            return pd.DataFrame()
        return pd.concat(chunks, ignore_index=True)

    def iter_extract(self) -> Iterator[pd.DataFrame]:
        """Read source CSVs one bounded chunk at a time."""
        self._amendment_totals = {}
        siop_dir = Path(self.data_dir) / "siop"
        csv_files = sorted(siop_dir.glob("*.csv"))
        for csv_path in csv_files:
            for chunk in pd.read_csv(
                csv_path,
                dtype=str,
                encoding="latin-1",
                sep=";",
                keep_default_na=False,
                chunksize=self.chunk_size,
            ):
                yield chunk

    def transform_chunk(self, data: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
        """Aggregate amendment rows across chunks without retaining source frames."""
        self._accumulate(data)
        return {"amendments": [], "authors": [], "author_rels": []}

    def load_chunk(self, data: dict[str, list[dict[str, Any]]]) -> None:
        # Aggregate records are loaded in bounded batches by finalize().
        return

    def finalize(self) -> None:
        """Load completed amendment aggregates after all source files are read."""
        totals = self._amendment_totals
        self._amendment_totals = {}
        batch: list[dict[str, Any]] = []
        for amendment in totals.values():
            batch.append(amendment)
            if len(batch) >= self.chunk_size:
                self.load(self._records_to_result(batch))
                batch = []
        if batch:
            self.load(self._records_to_result(batch))

    def _accumulate(self, data: pd.DataFrame) -> None:
        if data.empty:
            return

        columns = set(data.columns)
        col_code = next(
            (c for c in ("CÓDIGO EMENDA", "Código da Emenda") if c in columns),
            None,
        )
        if col_code is None:
            return

        candidates = {
            "year": ("ANO", "Ano da Emenda"),
            "number": ("NÚMERO EMENDA", "Número da emenda"),
            "type": ("TIPO EMENDA", "Tipo de Emenda"),
            "author": ("AUTOR EMENDA", "Nome do Autor da Emenda"),
            "document": ("CPF/CNPJ AUTOR", "Código do Autor da Emenda"),
            "locality": ("LOCALIDADE", "Localidade de aplicação do recurso"),
            "program": ("NOME PROGRAMA", "Nome Programa"),
            "program_code": ("CÓDIGO PROGRAMA", "Código Programa"),
            "action": ("NOME AÇÃO", "Nome Ação"),
            "action_code": ("CÓDIGO AÇÃO", "Código Ação"),
            "function": ("NOME FUNÇÃO", "Nome Função"),
        }
        positions = {name: index for index, name in enumerate(data.columns)}
        code_index = positions[col_code]
        for values in data.itertuples(index=False, name=None):
            code = str(values[code_index]).strip()
            if not code or code.lower() == "sem informação":
                continue
            amendment_id = f"siop_{code}"
            amendment = self._amendment_totals.get(amendment_id)
            if amendment is None:
                def resolve(*names: str) -> str:
                    for name in names:
                        index = positions.get(name)
                        if index is not None and str(values[index]).strip():
                            return str(values[index]).strip()
                    return ""

                author_name = normalize_name(resolve(*candidates["author"]))
                amendment = {
                    "amendment_id": amendment_id,
                    "amendment_code": code,
                    "amendment_number": resolve(*candidates["number"]),
                    "year": resolve(*candidates["year"]),
                    "amendment_type": _classify_amendment_type(
                        resolve(*candidates["type"])
                    ),
                    "author_name": author_name,
                    "author_doc": resolve(*candidates["document"]),
                    "locality": resolve(*candidates["locality"]),
                    "function": normalize_name(resolve(*candidates["function"])),
                    "program": normalize_name(resolve(*candidates["program"])),
                    "program_code": resolve(*candidates["program_code"]),
                    "action": normalize_name(resolve(*candidates["action"])),
                    "action_code": resolve(*candidates["action_code"]),
                    "amount_committed": 0.0,
                    "amount_settled": 0.0,
                    "amount_paid": 0.0,
                    "source": "siop",
                }
                self._amendment_totals[amendment_id] = amendment
            amendment["amount_committed"] += _parse_brl(
                self._resolve_values(values, positions, "VALOR EMPENHADO", "Valor Empenhado")
            )
            amendment["amount_settled"] += _parse_brl(
                self._resolve_values(values, positions, "VALOR LIQUIDADO", "Valor Liquidado")
            )
            amendment["amount_paid"] += _parse_brl(
                self._resolve_values(values, positions, "VALOR PAGO", "Valor Pago")
            )

    @staticmethod
    def _resolve_values(
        values: tuple[Any, ...], positions: dict[str, int], *candidates: str
    ) -> str:
        for name in candidates:
            index = positions.get(name)
            if index is not None and str(values[index]).strip():
                return str(values[index]).strip()
        return ""

    def _records_to_result(
        self, amendments: list[dict[str, Any]]
    ) -> dict[str, list[dict[str, Any]]]:
        authors: list[dict[str, Any]] = []
        author_rels: list[dict[str, Any]] = []
        output: list[dict[str, Any]] = []
        for source in amendments:
            amendment = {key: value for key, value in source.items() if key != "author_doc"}
            output.append(amendment)
            author_doc = str(source.get("author_doc", ""))
            author_name = str(source.get("author_name", ""))
            if len(strip_document(author_doc)) == 11 and author_name:
                cpf = format_cpf(author_doc)
                authors.append({"cpf": cpf, "name": author_name})
                author_rels.append({
                    "source_key": cpf,
                    "target_key": source["amendment_id"],
                })
        return {
            "amendments": output,
            "authors": deduplicate_rows(authors, ["cpf"]),
            "author_rels": deduplicate_rows(author_rels, ["source_key", "target_key"]),
        }

    @staticmethod
    def _resolve_col(row: Any, *candidates: str) -> str:
        """Return the first non-empty value found among column name candidates."""
        for c in candidates:
            val = row.get(c)
            if val is not None and str(val).strip():
                return str(val).strip()
        return ""

    def transform(self, data: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
        previous = self._amendment_totals
        self._amendment_totals = {}
        self._accumulate(data)
        result = self._records_to_result(list(self._amendment_totals.values()))
        self._amendment_totals = previous
        return result

    def load(self, data: dict[str, list[dict[str, Any]]]) -> None:
        loader = Neo4jBatchLoader(self.driver)

        # 1. Amendment nodes
        if data.get("amendments"):
            loader.load_nodes("Amendment", data["amendments"], key_field="amendment_id")

        # 2. Person nodes for authors with CPF
        if data.get("authors"):
            loader.load_nodes("Person", data["authors"], key_field="cpf")

        # 3. Person -[:AUTOR_EMENDA]-> Amendment
        if data.get("author_rels"):
            query = (
                "UNWIND $rows AS row "
                "MATCH (p:Person {cpf: row.source_key}) "
                "MATCH (a:Amendment {amendment_id: row.target_key}) "
                "MERGE (p)-[:AUTOR_EMENDA]->(a)"
            )
            loader.run_query_with_retry(query, data["author_rels"])
