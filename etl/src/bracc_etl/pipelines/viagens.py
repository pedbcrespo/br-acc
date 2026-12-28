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
    format_cpf,
    normalize_name,
    parse_date,
    strip_document,
)

logger = logging.getLogger(__name__)

# Portal da Transparencia Viagens CSVs use semicolon separators and
# mixed-case Portuguese column headers. Map to canonical names.
_COLUMN_ALIASES: dict[str, str] = {
    # Actual Portal da Transparencia *_Viagem.csv headers (with accents)
    "CÓDIGO DO ÓRGÃO SUPERIOR": "cod_orgao_superior",
    "NOME DO ÓRGÃO SUPERIOR": "nome_orgao_superior",
    "CÓDIGO ÓRGÃO SOLICITANTE": "cod_orgao",
    "NOME ÓRGÃO SOLICITANTE": "nome_orgao",
    "CPF VIAJANTE": "cpf",
    "NOME": "nome",
    "CARGO": "cargo",
    "FUNÇÃO": "funcao",
    "DESCRIÇÃO FUNÇÃO": "descricao_funcao",
    "PERÍODO - DATA DE INÍCIO": "data_inicio",
    "PERÍODO - DATA DE FIM": "data_fim",
    "DESTINOS": "destinos",
    "MOTIVO": "motivo",
    "VALOR DIÁRIAS": "valor_diarias",
    "VALOR PASSAGENS": "valor_passagens",
    "VALOR DEVOLUÇÃO": "valor_devolucao",
    "VALOR OUTROS GASTOS": "valor_outros",
    # Variants without accents
    "CODIGO DO ORGAO SUPERIOR": "cod_orgao_superior",
    "NOME DO ORGAO SUPERIOR": "nome_orgao_superior",
    "CODIGO ORGAO SOLICITANTE": "cod_orgao",
    "NOME ORGAO SOLICITANTE": "nome_orgao",
    "FUNCAO": "funcao",
    "DESCRICAO FUNCAO": "descricao_funcao",
    "PERIODO - DATA DE INICIO": "data_inicio",
    "PERIODO - DATA DE FIM": "data_fim",
    "VALOR DEVOLUCAO": "valor_devolucao",
    # Legacy aliases (download script pre-mapped names, kept for compatibility)
    "CÓDIGO ÓRGÃO": "cod_orgao",
    "NOME ÓRGÃO": "nome_orgao",
    "CPF SERVIDOR": "cpf",
    "NOME SERVIDOR": "nome",
    "CODIGO ORGAO": "cod_orgao",
    "NOME ORGAO": "nome_orgao",
}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names using alias lookup (case-insensitive)."""
    rename_map: dict[str, str] = {}
    for col in df.columns:
        col_upper = col.strip().upper()
        if col_upper in _COLUMN_ALIASES:
            rename_map[col] = _COLUMN_ALIASES[col_upper]
        elif col.strip() in _COLUMN_ALIASES.values():
            rename_map[col] = col.strip()
    return df.rename(columns=rename_map)


def _parse_money(value: str) -> float:
    """Parse Brazilian money format (1.234,56) to float."""
    if not value or not value.strip():
        return 0.0
    cleaned = value.strip().replace(".", "").replace(",", ".")
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def _make_travel_id(cpf: str, destination: str, start_date: str, amount: float) -> str:
    """Generate deterministic travel_id from key fields."""
    raw = f"{cpf}|{destination}|{start_date}|{amount:.2f}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


class ViagensPipeline(Pipeline):
    """ETL pipeline for Government Travel (Viagens a Servico) data."""

    name = "viagens"
    source_id = "portal_transparencia_viagens"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)
        self._seen_travel_ids: set[str] = set()

    def extract(self) -> pd.DataFrame:
        """Compatibility extraction for callers requesting the complete data."""
        chunks = list(self.iter_extract())
        if not chunks:
            return pd.DataFrame()
        return pd.concat(chunks, ignore_index=True)

    def iter_extract(self) -> Iterator[pd.DataFrame]:
        """Yield normalized travel records from each CSV in bounded chunks."""
        self._seen_travel_ids.clear()
        viagens_dir = Path(self.data_dir) / "viagens"
        csv_files = sorted(viagens_dir.glob("*.csv"))
        if not csv_files:
            msg = f"No CSV files found in {viagens_dir}"
            raise FileNotFoundError(msg)

        accepted_columns = set(_COLUMN_ALIASES) | set(_COLUMN_ALIASES.values())
        remaining = self.limit if self.limit else None
        total = 0
        for csv_path in csv_files:
            try:
                file_total = 0
                for chunk in pd.read_csv(
                    csv_path,
                    dtype=str,
                    delimiter=";",
                    encoding="latin-1",
                    keep_default_na=False,
                    chunksize=self.chunk_size,
                    usecols=lambda column: (
                        column.strip().upper() in _COLUMN_ALIASES
                        or column.strip() in accepted_columns
                    ),
                ):
                    if remaining is not None:
                        if remaining <= 0:
                            return
                        chunk = chunk.head(remaining)
                        remaining -= len(chunk)
                    if not chunk.empty:
                        file_total += len(chunk)
                        total += len(chunk)
                        yield _normalize_columns(chunk)
                logger.info("[viagens] Read %d rows from %s", file_total, csv_path.name)
                if remaining == 0:
                    break
            except Exception:
                logger.warning("[viagens] Failed to read %s", csv_path.name)
        logger.info("[viagens] Extracted %d total rows", total)

    def transform_chunk(
        self, data: pd.DataFrame
    ) -> dict[str, list[dict[str, Any]]]:
        result = self.transform(data)
        new_ids = {
            travel["travel_id"]
            for travel in result["travels"]
            if travel["travel_id"] not in self._seen_travel_ids
        }
        self._seen_travel_ids.update(new_ids)
        result["travels"] = [
            travel for travel in result["travels"] if travel["travel_id"] in new_ids
        ]
        result["person_rels"] = [
            rel for rel in result["person_rels"] if rel["target_key"] in new_ids
        ]
        return result

    def transform(self, data: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
        travels: list[dict[str, Any]] = []
        person_rels: list[dict[str, Any]] = []
        indexes = {name: idx for idx, name in enumerate(data.columns)}

        def value(row: tuple[Any, ...], column: str) -> str:
            index = indexes.get(column)
            return str(row[index]) if index is not None else ""

        for row in data.itertuples(index=False, name=None):
            cpf_raw = value(row, "cpf").strip()
            digits = strip_document(cpf_raw)

            nome = normalize_name(value(row, "nome"))
            if not nome:
                continue

            # Use full CPF when available, otherwise keep masked format
            cpf_formatted = format_cpf(cpf_raw) if len(digits) == 11 else cpf_raw

            agency = value(row, "nome_orgao").strip()
            destination = value(row, "destinos").strip()
            start_date = parse_date(value(row, "data_inicio"))
            end_date = parse_date(value(row, "data_fim"))
            justification = value(row, "motivo").strip()

            valor_diarias = _parse_money(value(row, "valor_diarias"))
            valor_passagens = _parse_money(value(row, "valor_passagens"))
            valor_outros = _parse_money(value(row, "valor_outros"))
            amount = round(valor_diarias + valor_passagens + valor_outros, 2)

            travel_id = _make_travel_id(cpf_formatted, destination, start_date, amount)

            travels.append({
                "travel_id": travel_id,
                "traveler_name": nome,
                "traveler_cpf": cpf_formatted,
                "agency": agency,
                "destination": destination,
                "start_date": start_date,
                "end_date": end_date,
                "amount": amount,
                "justification": justification,
                "source": "portal_transparencia_viagens",
            })

            # Only link to Person nodes when we have a full CPF
            if len(digits) == 11:
                person_rels.append({
                    "source_key": cpf_formatted,
                    "target_key": travel_id,
                    "person_name": nome,
                })

        travels = deduplicate_rows(travels, ["travel_id"])
        person_rels = deduplicate_rows(person_rels, ["source_key", "target_key"])
        logger.info(
            "[viagens] Transformed %d travel records, %d person links",
            len(travels),
            len(person_rels),
        )
        return {"travels": travels, "person_rels": person_rels}

    def load(self, data: dict[str, list[dict[str, Any]]]) -> None:
        loader = Neo4jBatchLoader(self.driver)

        if data["travels"]:
            loaded = loader.load_nodes("GovTravel", data["travels"], key_field="travel_id")
            logger.info("[viagens] Loaded %d GovTravel nodes", loaded)

        if data["person_rels"]:
            query = (
                "UNWIND $rows AS row "
                "MERGE (p:Person {cpf: row.source_key}) "
                "ON CREATE SET p.name = row.person_name "
                "WITH p, row "
                "MATCH (t:GovTravel {travel_id: row.target_key}) "
                "MERGE (p)-[:VIAJOU]->(t)"
            )
            loaded = loader.run_query_with_retry(query, data["person_rels"])
            logger.info("[viagens] Loaded %d VIAJOU relationships", loaded)
