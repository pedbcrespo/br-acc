"""ETL pipeline for CPGF (Cartao de Pagamento do Governo Federal) data.

Ingests government credit card expense data from Portal da Transparencia.
Creates GovCardExpense nodes linked to Person (cardholder) via GASTOU_CARTAO.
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
    deduplicate_rows,
    format_cpf,
    normalize_name,
    parse_date,
    strip_document,
)

if TYPE_CHECKING:
    from neo4j import Driver

logger = logging.getLogger(__name__)

# Portal da Transparencia CPGF columns may have accented or unaccented names.
# Normalize to unaccented forms for reliable field access.
_COLUMN_ALIASES: dict[str, str] = {
    "CÓDIGO ÓRGÃO SUPERIOR": "CODIGO ORGAO SUPERIOR",
    "NOME ÓRGÃO SUPERIOR": "NOME ORGAO SUPERIOR",
    "CÓDIGO ÓRGÃO": "CODIGO ORGAO",
    "NOME ÓRGÃO": "NOME ORGAO",
    "CÓDIGO UNIDADE GESTORA": "CODIGO UNIDADE GESTORA",
    "MÊS EXTRATO": "MES EXTRATO",
    "TRANSAÇÃO": "TRANSACAO",
    "DATA TRANSAÇÃO": "DATA TRANSACAO",
    "VALOR TRANSAÇÃO": "VALOR TRANSACAO",
}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize accented column names to unaccented equivalents."""
    rename_map: dict[str, str] = {}
    for col in df.columns:
        stripped = col.strip()
        if stripped in _COLUMN_ALIASES:
            rename_map[col] = _COLUMN_ALIASES[stripped]
        elif stripped != col:
            rename_map[col] = stripped
    return df.rename(columns=rename_map) if rename_map else df


def _parse_brl_value(value: str) -> float:
    """Parse Brazilian numeric format (1.234,56) to float."""
    if not value or not value.strip():
        return 0.0
    cleaned = value.strip().replace(".", "").replace(",", ".")
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def _make_expense_id(cpf: str, date: str, amount: str, description: str) -> str:
    """Generate a stable expense ID from key fields."""
    raw = f"cpgf_{cpf}_{date}_{amount}_{description}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


class CpgfPipeline(Pipeline):
    """ETL pipeline for CPGF (government credit card expenses)."""

    name = "cpgf"
    source_id = "cpgf"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)
        self._processed_expenses = 0

    def iter_extract(self) -> Iterator[pd.DataFrame]:
        """Yield normalized CSV chunks so raw CPGF files are never concatenated."""
        cpgf_dir = Path(self.data_dir) / "cpgf"
        csv_files = sorted(cpgf_dir.glob("*.csv"))
        self._processed_expenses = 0
        if not csv_files:
            logger.warning("No CSV files found in %s", cpgf_dir)
            return

        for path in csv_files:
            rows_read = 0
            for chunk in pd.read_csv(
                path,
                sep=";",
                dtype=str,
                encoding="latin-1",
                keep_default_na=False,
                chunksize=self.chunk_size,
            ):
                if self.limit and self._processed_expenses >= self.limit:
                    return
                chunk = _normalize_columns(chunk)
                rows_read += len(chunk)
                yield chunk
            logger.info("  Read %d rows from %s", rows_read, path.name)

    def extract(self) -> pd.DataFrame:
        """Compatibility extraction for callers requesting the full DataFrame."""
        chunks = list(self.iter_extract())
        if not chunks:
            return pd.DataFrame()
        return pd.concat(chunks, ignore_index=True)

    def transform(self, data: pd.DataFrame) -> dict[str, Any]:
        if data is None or data.empty:
            return {"expenses": [], "cardholders": [], "gastou_cartao_rels": []}

        expenses: list[dict[str, Any]] = []
        cardholders_map: dict[str, dict[str, Any]] = {}
        gastou_cartao: list[dict[str, Any]] = []
        skipped = 0

        column_indexes = {name: index for index, name in enumerate(data.columns)}

        def value(values: tuple[Any, ...], column: str) -> str:
            index = column_indexes.get(column)
            return str(values[index]) if index is not None else ""

        for values in data.itertuples(index=False, name=None):
            cpf_raw = value(values, "CPF PORTADOR").strip()
            digits = strip_document(cpf_raw)

            cardholder_name = normalize_name(
                value(values, "NOME PORTADOR")
            )
            if not cardholder_name:
                skipped += 1
                continue

            # Use full CPF when available, otherwise keep masked format
            cpf_formatted = format_cpf(cpf_raw) if len(digits) == 11 else cpf_raw

            amount = _parse_brl_value(value(values, "VALOR TRANSACAO"))
            if amount == 0.0:
                skipped += 1
                continue

            agency = value(values, "NOME ORGAO SUPERIOR").strip()
            date = parse_date(value(values, "DATA TRANSACAO"))
            description = value(values, "NOME FAVORECIDO").strip()
            transaction_type = value(values, "TRANSACAO").strip()

            expense_id = _make_expense_id(
                cpf_formatted, date, str(amount), description
            )

            expenses.append({
                "expense_id": expense_id,
                "cardholder_name": cardholder_name,
                "cardholder_cpf": cpf_formatted,
                "agency": agency,
                "amount": amount,
                "date": date,
                "description": description,
                "transaction_type": transaction_type,
                "source": "cpgf",
            })

            # Only link to Person nodes when we have a full CPF
            if len(digits) == 11:
                cardholders_map[cpf_formatted] = {
                    "cpf": cpf_formatted,
                    "name": cardholder_name,
                }

                gastou_cartao.append({
                    "source_key": cpf_formatted,
                    "target_key": expense_id,
                })

            if self.limit and self._processed_expenses + len(expenses) >= self.limit:
                break

        dict_result = {
            "expenses": deduplicate_rows(expenses, ["expense_id"]),
            "cardholders": list(cardholders_map.values()),
            "gastou_cartao_rels": gastou_cartao
        }

        logger.info(
            "Transformed: %d expenses, %d cardholders (skipped %d)",
            len(dict_result["expenses"]),
            len(dict_result["cardholders"]),
            skipped,
        )
        self._processed_expenses += len(dict_result["expenses"])
        return dict_result

    def load(self, data:dict[str, Any]) -> None:
        expenses: list[dict[str, Any]] = data["expenses"]
        cardholders: list[dict[str, Any]] = data["cardholders"]
        gastou_cartao_rels: list[dict[str, Any]] = data["gastou_cartao_rels"]

        if not expenses:
            logger.warning("No expenses to load")
            return

        loader = Neo4jBatchLoader(self.driver)

        # Load GovCardExpense nodes
        count = loader.load_nodes(
            "GovCardExpense", expenses, key_field="expense_id"
        )
        logger.info("Loaded %d GovCardExpense nodes", count)

        # Merge Person nodes for cardholders
        if cardholders:
            count = loader.load_nodes("Person", cardholders, key_field="cpf")
            logger.info("Merged %d cardholder Person nodes", count)

        # GASTOU_CARTAO: Person -> GovCardExpense
        if gastou_cartao_rels:
            query = (
                "UNWIND $rows AS row "
                "MATCH (p:Person {cpf: row.source_key}) "
                "MATCH (e:GovCardExpense {expense_id: row.target_key}) "
                "MERGE (p)-[:GASTOU_CARTAO]->(e)"
            )
            count = loader.run_query_with_retry(query, gastou_cartao_rels)
            logger.info("Created %d GASTOU_CARTAO relationships", count)
