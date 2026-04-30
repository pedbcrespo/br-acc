"""ETL pipeline for Camara dos Deputados CEAP expense data.

Ingests CEAP (Cota para o Exercicio da Atividade Parlamentar) expenses.
Creates Expense nodes linked to Person (deputy) via GASTOU
and to Company (supplier) via FORNECEU.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from bracc_etl.base import Pipeline
from bracc_etl.loader import Neo4jBatchLoader
from bracc_etl.transforms import (
    deduplicate_rows,
    format_cnpj,
    format_cpf,
    normalize_name,
    parse_date,
    strip_document,
)

if TYPE_CHECKING:
    from neo4j import Driver

logger = logging.getLogger(__name__)


def _parse_brl_value(value: str) -> float:
    """Parse Brazilian numeric format (1.234,56) to float."""
    if not value or not value.strip():
        return 0.0
    cleaned = value.strip().replace(".", "").replace(",", ".")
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
   

    def extract(self) -> pd.DataFrame:
        camara_dir = Path(self.data_dir) / "camara"
        csv_files = sorted(camara_dir.glob("*.csv"))
        if not csv_files:
            logger.warning("No CSV files found in %s", camara_dir)
            return pd.DataFrame()

        frames: list[pd.DataFrame] = []
        for f in csv_files:
            df = pd.read_csv(
                f,
                sep=";",
                dtype=str,
                encoding="utf-8-sig",
                keep_default_na=False,
                chunksize=self.chunk_size
            )
            frames.append(df)
            logger.info("  Loaded %d rows from %s", len(df), f.name)

        raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        logger.info("Total raw rows: %d", len(raw))
        return raw

    def transform(self, data: pd.DataFrame) -> dict[str, Any]:
        if data.empty:
            return

        expenses: list[dict[str, Any]] = []
        deputies_map: dict[str, dict[str, Any]] = {}
        deputies_by_id_map: dict[str, dict[str, Any]] = {}
        suppliers_map: dict[str, dict[str, Any]] = {}
        gastou: list[dict[str, Any]] = []
        gastou_by_deputy_id: list[dict[str, Any]] = []
        forneceu: list[dict[str, Any]] = []
        skipped = 0

        for _, row in data.iterrows():
            deputy_name = normalize_name(str(row.get("txNomeParlamentar", "")))
            deputy_cpf_raw = str(row.get("cpf", "")).strip()
            deputy_id = str(row.get("nuDeputadoId", "")).strip()
            uf = str(row.get("sgUF", "")).strip()
            partido = str(row.get("sgPartido", "")).strip()

            supplier_doc_raw = str(row.get("txtCNPJCPF", ""))
            supplier_digits = strip_document(supplier_doc_raw)
            supplier_name = normalize_name(str(row.get("txtFornecedor", "")))

            # Must have supplier document and deputy ID
            if not supplier_digits or not deputy_id:
                skipped += 1
                continue

            # Format supplier document
            if len(supplier_digits) == 14:
                supplier_doc = format_cnpj(supplier_doc_raw)
            elif len(supplier_digits) == 11:
                supplier_doc = format_cpf(supplier_doc_raw)
            else:
                skipped += 1
                continue

            expense_type = str(row.get("txtDescricao", "")).strip()
            date = parse_date(str(row.get("datEmissao", "")))
            value = _parse_brl_value(str(row.get("vlrLiquido", "")))

            expense_id = _make_expense_id(deputy_id, date, supplier_doc, str(value))

            expenses.append({
                "expense_id": expense_id,
                "deputy_id": deputy_id,
                "type": expense_type,
                "supplier_doc": supplier_doc,
                "value": value,
                "date": date,
                "description": expense_type,
                "source": "camara",
            })

            # Track deputy — prefer CPF, fall back to deputy_id
            deputy_cpf_digits = strip_document(deputy_cpf_raw)
            if len(deputy_cpf_digits) == 11:
                deputy_cpf = format_cpf(deputy_cpf_raw)
                deputies_map[deputy_cpf] = {
                    "cpf": deputy_cpf,
                    "name": deputy_name,
                    "deputy_id": deputy_id,
                    "uf": uf,
                    "partido": partido,
                }
                gastou.append({
                    "source_key": deputy_cpf,
                    "target_key": expense_id,
                })
            elif deputy_id:
                deputies_by_id_map[deputy_id] = {
                    "deputy_id": deputy_id,
                    "name": deputy_name,
                    "uf": uf,
                    "partido": partido,
                }
                gastou_by_deputy_id.append({
                    "deputy_id": deputy_id,
                    "target_key": expense_id,
                })

            # Track supplier
            if len(supplier_digits) == 14:
                suppliers_map[supplier_doc] = {
                    "cnpj": supplier_doc,
                    "razao_social": supplier_name,
                }
                forneceu.append({
                    "source_key": supplier_doc,
                    "target_key": expense_id,
                })
            elif len(supplier_digits) == 11:
                # Individual supplier (CPF)
                suppliers_map[supplier_doc] = {
                    "cpf": supplier_doc,
                    "name": supplier_name,
                }
                forneceu.append({
                    "source_key": supplier_doc,
                    "target_key": expense_id,
                })

        list_expenses = deduplicate_rows(expenses, ["expense_id"])
        list_deputies = list(deputies_map.values())
        list_deputies_by_id = list(deputies_by_id_map.values())
        list_suppliers = list(suppliers_map.values())
        list_gastou_rels = gastou
        list_gastou_by_deputy_id_rels = gastou_by_deputy_id
        list_forneceu_rels = forneceu

        if self.limit:
            list_expenses = list_expenses[: self.limit]

        logger.info(
            "Transformed: %d expenses, %d deputies (CPF) + %d (deputy_id), "
            "%d suppliers (skipped %d)",
            len(list_expenses),
            len(list_deputies),
            len(list_deputies_by_id),
            len(list_suppliers),
            skipped,
        )

        return {
            "expenses": list_expenses,
            "deputies": list_deputies,
            "deputies_by_id": list_deputies_by_id,
            "suppliers": list_suppliers,
            "gastou_rels": list_gastou_rels,
            "gastou_by_deputy_id_rels": list_gastou_by_deputy_id_rels,
            "forneceu_rels": list_forneceu_rels,
        }

    def load(self, data) -> None:
        expenses = data["expenses"]
        deputies = data["deputies"]
        deputies_by_id = data["deputies_by_id"]
        suppliers = data["suppliers"]
        gastou_rels = data["gastou_rels"]
        gastou_by_deputy_id_rels = data["gastou_by_deputy_id_rels"]
        forneceu_rels = data["forneceu_rels"]

        if not expenses:
            logger.warning("No expenses to load")
            return

        loader = Neo4jBatchLoader(self.driver)

        # Load Expense nodes (include deputy_id for linkage)
        expense_nodes = [
            {
                "expense_id": e["expense_id"],
                "deputy_id": e["deputy_id"],
                "type": e["type"],
                "value": e["value"],
                "date": e["date"],
                "description": e["description"],
                "source": e["source"],
            }
            for e in expenses
        ]
        count = loader.load_nodes("Expense", expense_nodes, key_field="expense_id")
        logger.info("Loaded %d Expense nodes", count)

        # Load/merge Person nodes for deputies (CPF-based)
        if deputies:
            count = loader.load_nodes("Person", deputies, key_field="cpf")
            logger.info("Merged %d deputy Person nodes (CPF)", count)

        # Load/merge Person nodes for deputies without CPF (deputy_id-based)
        if deputies_by_id:
            query = (
                "UNWIND $rows AS row "
                "MERGE (p:Person {deputy_id: row.deputy_id}) "
                "SET p.name = row.name, p.uf = row.uf, p.partido = row.partido"
            )
            count = loader.run_query(query, deputies_by_id)
            logger.info("Merged %d deputy Person nodes (deputy_id)", count)

        # Load/merge Company nodes for CNPJ suppliers
        company_suppliers = [s for s in suppliers if "cnpj" in s]
        if company_suppliers:
            count = loader.load_nodes("Company", company_suppliers, key_field="cnpj")
            logger.info("Merged %d supplier Company nodes", count)

        # Load/merge Person nodes for CPF suppliers
        person_suppliers = [s for s in suppliers if "cpf" in s]
        if person_suppliers:
            count = loader.load_nodes("Person", person_suppliers, key_field="cpf")
            logger.info("Merged %d supplier Person nodes", count)

        # GASTOU: Person -> Expense (CPF-based)
        if gastou_rels:
            count = loader.load_relationships(
                rel_type="GASTOU",
                rows=gastou_rels,
                source_label="Person",
                source_key="cpf",
                target_label="Expense",
                target_key="expense_id",
            )
            logger.info("Created %d GASTOU relationships (CPF)", count)

        # GASTOU: Person -> Expense (deputy_id-based, for CPF-less deputies)
        if gastou_by_deputy_id_rels:
            query = (
                "UNWIND $rows AS row "
                "MATCH (p:Person {deputy_id: row.deputy_id}) "
                "MATCH (e:Expense {expense_id: row.target_key}) "
                "MERGE (p)-[:GASTOU]->(e)"
            )
            count = loader.run_query(query, gastou_by_deputy_id_rels)
            logger.info("Created %d GASTOU relationships (deputy_id)", count)

        # FORNECEU: Company/Person -> Expense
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
            count = loader.run_query(query, forneceu_rels)
            logger.info("Created %d FORNECEU relationships", count)
