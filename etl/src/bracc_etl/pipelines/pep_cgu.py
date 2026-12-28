from __future__ import annotations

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

# Government CSV columns may appear in different cases.
# Map UPPER CASE (as downloaded) -> canonical mixed-case for the pipeline.
_COLUMN_ALIASES: dict[str, str] = {
    # Canonical (space-delimited with accents)
    "CPF": "CPF",
    "NOME": "Nome",
    "SIGLA FUNCAO": "Sigla Função",
    "SIGLA FUNÇÃO": "Sigla Função",
    "DESCRICAO FUNCAO": "Descrição Função",
    "DESCRIÇÃO FUNÇÃO": "Descrição Função",
    "NIVEL FUNCAO": "Nível Função",
    "NÍVEL FUNÇÃO": "Nível Função",
    "NOME ORGAO": "Nome Órgão",
    "NOME ÓRGÃO": "Nome Órgão",
    "DATA INICIO EXERCICIO": "Data Início Exercício",
    "DATA INÍCIO EXERCÍCIO": "Data Início Exercício",
    "DATA FIM EXERCICIO": "Data Fim Exercício",
    "DATA FIM EXERCÍCIO": "Data Fim Exercício",
    "DATA FIM CARENCIA": "Data Fim Carência",
    "DATA FIM CARÊNCIA": "Data Fim Carência",
    # Underscore-delimited format (government CSV as of 2025)
    "NOME_PEP": "Nome",
    "SIGLA_FUNCAO": "Sigla Função",
    "SIGLA_FUNÇÃO": "Sigla Função",
    "DESCRICAO_FUNCAO": "Descrição Função",
    "DESCRIÇÃO_FUNÇÃO": "Descrição Função",
    "NIVEL_FUNCAO": "Nível Função",
    "NÍVEL_FUNÇÃO": "Nível Função",
    "NOME_ORGAO": "Nome Órgão",
    "NOME_ÓRGÃO": "Nome Órgão",
    "DATA_INICIO_EXERCICIO": "Data Início Exercício",
    "DATA_INÍCIO_EXERCÍCIO": "Data Início Exercício",
    "DATA_FIM_EXERCICIO": "Data Fim Exercício",
    "DATA_FIM_EXERCÍCIO": "Data Fim Exercício",
    "DATA_FIM_CARENCIA": "Data Fim Carência",
    "DATA_FIM_CARÊNCIA": "Data Fim Carência",
}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names: try exact match, then case-insensitive alias."""
    rename_map: dict[str, str] = {}
    for col in df.columns:
        col_upper = col.strip().upper()
        if col_upper in _COLUMN_ALIASES:
            rename_map[col] = _COLUMN_ALIASES[col_upper]
        elif col.strip() in _COLUMN_ALIASES.values():
            rename_map[col] = col.strip()
    return df.rename(columns=rename_map)


class PepCguPipeline(Pipeline):
    """ETL pipeline for CGU PEP List (official PEP registry)."""

    name = "pep_cgu"
    source_id = "cgu_pep"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)

    def iter_extract(self) -> Iterator[tuple[int, pd.DataFrame]]:
        """Yield normalized CSV chunks with their absolute row offsets."""
        pep_dir = Path(self.data_dir) / "pep_cgu"
        csv_path = pep_dir / "pep.csv"
        if not csv_path.exists():
            msg = f"PEP CSV not found: {csv_path}"
            raise FileNotFoundError(msg)
        remaining = self.limit if self.limit else None
        row_offset = 0
        for chunk in pd.read_csv(
            csv_path,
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
            chunk = _normalize_columns(chunk)
            yield row_offset, chunk
            row_offset += len(chunk)

    def extract(self) -> pd.DataFrame:
        """Compatibility extraction for callers requesting the complete frame."""
        chunks = [chunk for _, chunk in self.iter_extract()]
        if not chunks:
            return pd.DataFrame()
        return pd.concat(chunks, ignore_index=True)

    def transform(
        self, data: tuple[int, pd.DataFrame] | pd.DataFrame,
    ) -> dict[str, list[dict[str, Any]]]:
        row_offset, frame = data if isinstance(data, tuple) else (0, data)
        if frame is None or frame.empty:
            return {"pep_records": [], "person_links": []}

        records: list[dict[str, Any]] = []
        links: list[dict[str, Any]] = []
        indexes = {name: idx for idx, name in enumerate(frame.columns)}

        def value(values: tuple[Any, ...], column: str) -> str:
            index = indexes.get(column)
            return str(values[index]) if index is not None else ""

        for idx, values in enumerate(frame.itertuples(index=False, name=None)):
            cpf_raw = value(values, "CPF").strip()
            digits = strip_document(cpf_raw)

            nome = normalize_name(value(values, "Nome"))
            if not nome:
                continue

            # Use full CPF when available, else keep masked format
            cpf_formatted = format_cpf(cpf_raw) if len(digits) == 11 else cpf_raw

            sigla = value(values, "Sigla Função").strip()
            descricao = value(values, "Descrição Função").strip()
            nivel = value(values, "Nível Função").strip()
            orgao = value(values, "Nome Órgão").strip()
            data_inicio = parse_date(value(values, "Data Início Exercício"))
            data_fim = parse_date(value(values, "Data Fim Exercício"))
            data_carencia = parse_date(value(values, "Data Fim Carência"))

            pep_id = f"pep_{digits}_{row_offset + idx}"

            records.append({
                "pep_id": pep_id,
                "cpf": cpf_formatted,
                "name": nome,
                "role": sigla,
                "role_description": descricao,
                "level": nivel,
                "org": orgao,
                "start_date": data_inicio,
                "end_date": data_fim,
                "grace_end_date": data_carencia,
                "source": "cgu_pep",
            })

            # Only link to Person nodes when we have a full CPF
            if len(digits) == 11:
                links.append({
                    "source_key": cpf_formatted,
                    "target_key": pep_id,
                })

        pep_records = deduplicate_rows(records, ["pep_id"])
        person_links = deduplicate_rows(links, ["source_key", "target_key"])
        logger.info(
            "[pep_cgu] Transformed %d PEP records, %d person links",
            len(pep_records),
            len(person_links),
        )
        return {
            "pep_records": pep_records,
            "person_links": person_links,
        }

    def load(self, data:dict[str, list[dict[str, Any]]]) -> None:
        loader = Neo4jBatchLoader(self.driver)

        if data["pep_records"]:
            loaded = loader.load_nodes("PEPRecord", data["pep_records"], key_field="pep_id")
            logger.info("[pep_cgu] Loaded %d PEPRecord nodes", loaded)

        if data["person_links"]:
            query = (
                "UNWIND $rows AS row "
                "MERGE (p:Person {cpf: row.source_key}) "
                "ON CREATE SET p.name = '' "
                "WITH p, row "
                "MATCH (pep:PEPRecord {pep_id: row.target_key}) "
                "MERGE (p)-[:PEP_REGISTRADA]->(pep)"
            )
            loaded = loader.run_query_with_retry(query, data["person_links"])
            logger.info("[pep_cgu] Loaded %d PEP_REGISTRADA relationships", loaded)
