"""ETL pipeline for Camara dos Deputados CEAP expense data.

Ingests CEAP (Cota para o Exercicio da Atividade Parlamentar) expenses.
Creates Expense nodes linked to Person (deputy) via GASTOU
and to Company/Person (supplier) via FORNECEU.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from bracc_etl.base import Pipeline
from bracc_etl.loader import Neo4jBatchLoader
from bracc_etl.transforms import (
    format_cnpj,
    format_cpf,
    normalize_name,
    parse_date,
    strip_document,
)

if TYPE_CHECKING:
    from neo4j import Driver

logger = logging.getLogger(__name__)

_CEAP_COLUMNS = frozenset({
    "txNomeParlamentar",
    "cpf",
    "nuDeputadoId",
    "sgUF",
    "sgPartido",
    "txtCNPJCPF",
    "txtFornecedor",
    "txtDescricao",
    "datEmissao",
    "vlrLiquido",
})


def _parse_brl_value(value: str) -> float:
    """Parse Brazilian numeric format (1.234,56) to float."""
    value = value.strip()
    if not value:
        return 0.0
    cleaned = value.replace(".", "").replace(",", ".")
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def _make_expense_id(deputy_id: str, date: str, supplier_doc: str, value: str) -> str:
    """Generate a stable expense ID from key fields."""
    raw = f"camara_{deputy_id}_{date}_{supplier_doc}_{value}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


class CamaraPipeline(Pipeline):
    """ETL pipeline for Camara dos Deputados CEAP expenses."""

    name = "camara"
    source_id = "camara"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)

    def extract(self) -> list[Path]:
        """List source CSVs without loading their contents."""
        camara_dir = Path(self.data_dir) / "camara"
        csv_files = sorted(camara_dir.glob("*.csv"))
        if not csv_files:
            logger.warning("No CSV files found in %s", camara_dir)
        return csv_files

    def iter_extract(self) -> Iterator[pd.DataFrame]:
        """Yield only required columns from bounded CSV chunks."""
        remaining = self.limit
        for csv_file in self.extract():
            if remaining is not None and remaining <= 0:
                break

            options: dict[str, Any] = {
                "sep": ";",
                "dtype": str,
                "encoding": "utf-8-sig",
                "keep_default_na": False,
                "chunksize": self.chunk_size,
                "usecols": lambda column: column in _CEAP_COLUMNS,
            }
            if remaining is not None:
                options["nrows"] = remaining

            try:
                reader = pd.read_csv(csv_file, **options)
            except pd.errors.EmptyDataError:
                logger.info("[camara] Empty CSV (skipped): %s", csv_file.name)
                continue
            logger.info("[camara] Reading %s", csv_file.name)
            try:
                while True:
                    try:
                        chunk = next(reader)
                    except StopIteration:
                        break
                    yield chunk
                    if remaining is not None:
                        remaining -= len(chunk)
                        if remaining <= 0:
                            break
                    del chunk
            finally:
                reader.close()

    @staticmethod
    def _get(row: tuple[Any, ...], indexes: dict[str, int], column: str) -> str:
        index = indexes.get(column)
        return str(row[index]).strip() if index is not None else ""

    def transform(self, data: pd.DataFrame) -> dict[str, Any]:
        """Transform one chunk; avoid keeping raw rows or whole-source maps."""
        self.rows_in += len(data)
        indexes = {str(name): index for index, name in enumerate(data.columns)}

        expenses_by_id: dict[str, dict[str, Any]] = {}
        deputies_by_cpf: dict[str, dict[str, Any]] = {}
        deputies_by_id: dict[str, dict[str, Any]] = {}
        suppliers_by_doc: dict[str, dict[str, Any]] = {}
        gastou_by_cpf: dict[str, dict[str, str]] = {}
        gastou_by_id: dict[tuple[str, str], dict[str, str]] = {}
        forneceu_by_pair: dict[tuple[str, str], dict[str, str]] = {}
        skipped = 0

        for row in data.itertuples(index=False, name=None):
            deputy_name = normalize_name(self._get(row, indexes, "txNomeParlamentar"))
            deputy_cpf_raw = self._get(row, indexes, "cpf")
            deputy_id = self._get(row, indexes, "nuDeputadoId")
            uf = self._get(row, indexes, "sgUF")
            party = self._get(row, indexes, "sgPartido")

            supplier_doc_raw = self._get(row, indexes, "txtCNPJCPF")
            supplier_digits = strip_document(supplier_doc_raw)
            supplier_name = normalize_name(self._get(row, indexes, "txtFornecedor"))
            if not supplier_digits or not deputy_id:
                skipped += 1
                continue

            if len(supplier_digits) == 14:
                supplier_doc = format_cnpj(supplier_doc_raw)
            elif len(supplier_digits) == 11:
                supplier_doc = format_cpf(supplier_doc_raw)
            else:
                skipped += 1
                continue

            expense_type = self._get(row, indexes, "txtDescricao")
            date = parse_date(self._get(row, indexes, "datEmissao"))
            value = _parse_brl_value(self._get(row, indexes, "vlrLiquido"))
            expense_id = _make_expense_id(deputy_id, date, supplier_doc, str(value))
            expenses_by_id.setdefault(expense_id, {
                "expense_id": expense_id,
                "deputy_id": deputy_id,
                "type": expense_type,
                "value": value,
                "date": date,
                "description": expense_type,
                "source": "camara",
            })

            deputy_cpf_digits = strip_document(deputy_cpf_raw)
            if len(deputy_cpf_digits) == 11:
                deputy_cpf = format_cpf(deputy_cpf_digits)
                deputies_by_cpf.setdefault(deputy_cpf, {
                    "cpf": deputy_cpf,
                    "name": deputy_name,
                    "deputy_id": deputy_id,
                    "uf": uf,
                    "partido": party,
                })
                gastou_by_cpf.setdefault(
                    expense_id,
                    {"source_key": deputy_cpf, "target_key": expense_id},
                )
            else:
                deputies_by_id.setdefault(deputy_id, {
                    "deputy_id": deputy_id,
                    "name": deputy_name,
                    "uf": uf,
                    "partido": party,
                })
                gastou_by_id.setdefault(
                    (deputy_id, expense_id),
                    {"deputy_id": deputy_id, "target_key": expense_id},
                )

            if len(supplier_digits) == 14:
                suppliers_by_doc.setdefault(supplier_doc, {
                    "cnpj": supplier_doc,
                    "razao_social": supplier_name,
                })
            else:
                suppliers_by_doc.setdefault(supplier_doc, {
                    "cpf": supplier_doc,
                    "name": supplier_name,
                })
            forneceu_by_pair.setdefault(
                (supplier_doc, expense_id),
                {"source_key": supplier_doc, "target_key": expense_id},
            )

        logger.info(
            "[camara] Transformed %d rows into %d expenses; skipped %d",
            len(data),
            len(expenses_by_id),
            skipped,
        )
        return {
            "expenses": list(expenses_by_id.values()),
            "deputies": list(deputies_by_cpf.values()),
            "deputies_by_id": list(deputies_by_id.values()),
            "suppliers": list(suppliers_by_doc.values()),
            "gastou_rels": list(gastou_by_cpf.values()),
            "gastou_by_deputy_id_rels": list(gastou_by_id.values()),
            "forneceu_rels": list(forneceu_by_pair.values()),
        }

    def load(self, data: dict[str, Any]) -> None:
        """Load each transformed chunk, keeping all writes batch-bounded."""
        expenses = data.get("expenses", [])
        if not expenses:
            return

        loader = Neo4jBatchLoader(self.driver)
        self.rows_loaded += loader.load_nodes("Expense", expenses, key_field="expense_id")

        deputies = data.get("deputies", [])
        if deputies:
            self.rows_loaded += loader.load_nodes("Person", deputies, key_field="cpf")

        deputies_by_id = data.get("deputies_by_id", [])
        if deputies_by_id:
            query = (
                "UNWIND $rows AS row "
                "MERGE (p:Person {deputy_id: row.deputy_id}) "
                "SET p.name = row.name, p.uf = row.uf, p.partido = row.partido"
            )
            self.rows_loaded += loader.run_query(query, deputies_by_id)

        suppliers = data.get("suppliers", [])
        company_suppliers = [row for row in suppliers if "cnpj" in row]
        if company_suppliers:
            self.rows_loaded += loader.load_nodes(
                "Company", company_suppliers, key_field="cnpj"
            )
        person_suppliers = [row for row in suppliers if "cpf" in row]
        if person_suppliers:
            self.rows_loaded += loader.load_nodes("Person", person_suppliers, key_field="cpf")

        gastou_rels = data.get("gastou_rels", [])
        if gastou_rels:
            self.rows_loaded += loader.load_relationships(
                "GASTOU",
                gastou_rels,
                "Person",
                "cpf",
                "Expense",
                "expense_id",
            )

        gastou_by_id = data.get("gastou_by_deputy_id_rels", [])
        if gastou_by_id:
            query = (
                "UNWIND $rows AS row "
                "MATCH (p:Person {deputy_id: row.deputy_id}) "
                "MATCH (e:Expense {expense_id: row.target_key}) "
                "MERGE (p)-[:GASTOU]->(e)"
            )
            self.rows_loaded += loader.run_query(query, gastou_by_id)

        forneceu_rels = data.get("forneceu_rels", [])
        if forneceu_rels:
            query = (
                "UNWIND $rows AS row "
                "MATCH (e:Expense {expense_id: row.target_key}) "
                "OPTIONAL MATCH (c:Company {cnpj: row.source_key}) "
                "OPTIONAL MATCH (p:Person {cpf: row.source_key}) "
                "WITH e, coalesce(c, p) AS supplier "
                "WHERE supplier IS NOT NULL "
                "MERGE (supplier)-[:FORNECEU]->(e)"
            )
            self.rows_loaded += loader.run_query(query, forneceu_rels)
