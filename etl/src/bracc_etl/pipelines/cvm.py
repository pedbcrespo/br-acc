"""ETL pipeline for CVM (Comissao de Valores Mobiliarios) sanctions data.

Ingests PAS (Processo Administrativo Sancionador) results from CVM open data.
Creates CVMProceeding nodes linked to Company/Person nodes via CVM_SANCIONADA.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from bracc_etl.base import Pipeline
from bracc_etl.loader import Neo4jBatchLoader
from bracc_etl.transforms import (
    deduplicate_rows,
    normalize_name,
    parse_date,
)

if TYPE_CHECKING:
    from neo4j import Driver

logger = logging.getLogger(__name__)


class CvmPipeline(Pipeline):
    """ETL pipeline for CVM PAS sanctions data."""

    name = "cvm"
    source_id = "cvm"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)
        self._processed_proceedings = 0

    def iter_extract(self) -> Iterator[dict[str, Any]]:
        """Index accused rows on disk, then yield proceedings with matching rows."""
        cvm_dir = Path(self.data_dir) / "cvm"
        proc_path = cvm_dir / "processo_sancionador.csv"
        acusado_path = cvm_dir / "processo_sancionador_acusado.csv"

        if not proc_path.exists():
            msg = f"CVM proceedings file not found: {proc_path}"
            raise FileNotFoundError(msg)

        self._processed_proceedings = 0
        connection = sqlite3.connect("")
        try:
            connection.execute(
                "CREATE TABLE accused (nup TEXT, name TEXT, status TEXT, date TEXT)"
            )
            connection.execute("CREATE INDEX accused_nup_idx ON accused(nup)")
            if acusado_path.exists():
                for chunk in pd.read_csv(
                    acusado_path,
                    sep=";",
                    dtype=str,
                    keep_default_na=False,
                    encoding="latin-1",
                    chunksize=self.chunk_size,
                ):
                    indexes = {name: idx for idx, name in enumerate(chunk.columns)}

                    def accused_value(values: tuple[Any, ...], column: str) -> str:
                        index = indexes.get(column)
                        return str(values[index]) if index is not None else ""

                    rows = (
                        (
                            accused_value(values, "NUP").strip(),
                            normalize_name(accused_value(values, "Nome_Acusado")),
                            accused_value(values, "Situacao").strip(),
                            parse_date(accused_value(values, "Data_Situacao")),
                        )
                        for values in chunk.itertuples(index=False, name=None)
                        if accused_value(values, "NUP").strip()
                    )
                    connection.executemany(
                        "INSERT INTO accused VALUES (?, ?, ?, ?)", rows,
                    )
            connection.commit()

            for chunk in pd.read_csv(
                proc_path,
                sep=";",
                dtype=str,
                keep_default_na=False,
                encoding="latin-1",
                chunksize=self.chunk_size,
            ):
                if self.limit and self._processed_proceedings >= self.limit:
                    return
                nups = list(dict.fromkeys(
                    str(value).strip()
                    for value in chunk.get("NUP", pd.Series(dtype=str))
                    if str(value).strip()
                ))
                accused_by_nup: dict[str, list[dict[str, str]]] = {}
                for start in range(0, len(nups), 500):
                    keys = nups[start : start + 500]
                    placeholders = ",".join("?" for _ in keys)
                    for nup, name, status, date in connection.execute(
                        "SELECT nup, name, status, date "
                        f"FROM accused WHERE nup IN ({placeholders})",
                        keys,
                    ):
                        accused_by_nup.setdefault(nup, []).append(
                            {"name": name, "status": status, "date": date},
                        )
                yield {"raw_processos": chunk, "accused_by_nup": accused_by_nup}
        finally:
            connection.close()

    def extract(self) -> dict[str, pd.DataFrame]:
        """Compatibility extraction for callers requesting complete DataFrames."""
        cvm_dir = Path(self.data_dir) / "cvm"
        proc_path = cvm_dir / "processo_sancionador.csv"
        acusado_path = cvm_dir / "processo_sancionador_acusado.csv"
        if not proc_path.exists():
            raise FileNotFoundError(f"CVM proceedings file not found: {proc_path}")
        raw_processos = pd.read_csv(
            proc_path, sep=";", dtype=str, keep_default_na=False, encoding="latin-1",
        )
        raw_acusados = (
            pd.read_csv(
                acusado_path, sep=";", dtype=str, keep_default_na=False, encoding="latin-1",
            )
            if acusado_path.exists() else pd.DataFrame()
        )
        return {"raw_processos": raw_processos, "raw_acusados": raw_acusados}

    def transform(self, data: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
        accused_by_nup = data.get("accused_by_nup")
        if accused_by_nup is None:
            accused_by_nup = {}
            raw_acusados = data.get("raw_acusados", pd.DataFrame())
            for row in raw_acusados.to_dict("records"):
                nup = str(row.get("NUP", "")).strip()
                if nup:
                    accused_by_nup.setdefault(nup, []).append({
                        "name": normalize_name(str(row.get("Nome_Acusado", ""))),
                        "status": str(row.get("Situacao", "")).strip(),
                        "date": parse_date(str(row.get("Data_Situacao", ""))),
                    })

        raw_processos = data.get("raw_processos", pd.DataFrame())
        proceedings: list[dict[str, Any]] = []
        entities: list[dict[str, Any]] = []

        process_indexes = {name: idx for idx, name in enumerate(raw_processos.columns)}

        def process_value(values: tuple[Any, ...], column: str) -> str:
            index = process_indexes.get(column)
            return str(values[index]) if index is not None else ""

        for values in raw_processos.itertuples(index=False, name=None):
            nup = process_value(values, "NUP").strip()
            if not nup:
                continue

            date = parse_date(process_value(values, "Data_Abertura"))
            fase = process_value(values, "Fase_Atual").strip()
            objeto = process_value(values, "Objeto").strip()
            ementa = process_value(values, "Ementa").strip()

            proceedings.append({
                "pas_id": nup,
                "date": date,
                "penalty_type": "",
                "penalty_value": 0.0,
                "status": fase,
                "description": ementa or objeto,
                "numero_processo": nup,
                "relator": "",
                "data_instauracao": date,
                "source": "cvm",
            })

            # Link accused persons (name-based, no CPF/CNPJ in new format)
            for accused in accused_by_nup.get(nup, []):
                entities.append({
                    "target_key": nup,
                    "entity_name": accused["name"],
                    "accused_status": accused["status"],
                    "accused_date": accused["date"],
                })

        unique_proceedings = deduplicate_rows(proceedings, ["pas_id"])

        if self.limit:
            remaining = max(0, self.limit - self._processed_proceedings)
            unique_proceedings = unique_proceedings[:remaining]
            allowed_nups = {row["pas_id"] for row in unique_proceedings}
            entities = [row for row in entities if row["target_key"] in allowed_nups]
            self._processed_proceedings += len(unique_proceedings)

        dict_results = {
            "proceedings": unique_proceedings,
            "accused_entities": entities,
        }

        logger.info(
            "Transformed: %d proceedings, %d accused entities",
            len(dict_results["proceedings"]),
            len(dict_results["accused_entities"]),
        )
        return dict_results

    def load(self, data: dict[str, list[dict[str, Any]]]) -> None:
        loader = Neo4jBatchLoader(self.driver)
        proceedings = data.get("proceedings", [])
        accused_entities = data.get("accused_entities", [])
        if proceedings:
            loader.load_nodes("CVMProceeding", proceedings, key_field="pas_id")

        # Name-based matching: find existing Person/Company by name
        if accused_entities:
            rel_rows = [
                {
                    "target_key": e["target_key"],
                    "entity_name": e["entity_name"],
                }
                for e in accused_entities
                if e["entity_name"]
            ]

            query = (
                "UNWIND $rows AS row "
                "MATCH (p:CVMProceeding {pas_id: row.target_key}) "
                "OPTIONAL MATCH (pe:Person) WHERE pe.name = row.entity_name "
                "OPTIONAL MATCH (c:Company) WHERE c.razao_social = row.entity_name "
                "WITH p, coalesce(pe, c) AS entity "
                "WHERE entity IS NOT NULL "
                "MERGE (entity)-[:CVM_SANCIONADA]->(p)"
            )
            loader.run_query(query, rel_rows)
