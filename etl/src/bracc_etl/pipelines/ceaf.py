from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from bracc_etl.base import Pipeline
from bracc_etl.loader import Neo4jBatchLoader
from bracc_etl.transforms import format_cpf, normalize_name, parse_date, strip_document

if TYPE_CHECKING:
    from neo4j import Driver

logger = logging.getLogger(__name__)

_CEAF_COLUMNS = frozenset({
    "cpf",
    "nome",
    "cargo_efetivo",
    "tipo_punicao",
    "data_publicacao",
    "portaria",
    "uf",
})


class CeafPipeline(Pipeline):
    """ETL pipeline for CEAF (Cadastro de Expulsoes da Administracao Federal)."""

    name = "ceaf"
    source_id = "ceaf"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)

    def extract(self) -> pd.io.parsers.TextFileReader | pd.DataFrame:
        """Open the CEAF file with a bounded reader and only needed columns."""
        csv_path = Path(self.data_dir) / "ceaf" / "ceaf.csv"
        if not csv_path.is_file():
            logger.warning("[ceaf] CSV file not found: %s", csv_path)
            return pd.DataFrame()

        options: dict[str, Any] = {
            "dtype": str,
            "encoding": "latin-1",
            "keep_default_na": False,
            "chunksize": self.chunk_size,
            "usecols": lambda column: column in _CEAF_COLUMNS,
        }
        if self.limit is not None:
            options["nrows"] = self.limit
        try:
            return pd.read_csv(csv_path, **options)
        except pd.errors.EmptyDataError:
            logger.info("[ceaf] Empty CSV (treated as no data): %s", csv_path.name)
            return pd.DataFrame()

    def iter_extract(self) -> Iterator[tuple[pd.DataFrame, int]]:
        """Yield CSV chunks with a global row offset for stable unique IDs."""
        extracted = self.extract()
        if isinstance(extracted, pd.DataFrame):
            if not extracted.empty:
                yield extracted, 0
            return

        row_offset = 0
        try:
            while True:
                try:
                    chunk = next(extracted)
                except StopIteration:
                    break
                except pd.errors.EmptyDataError:
                    logger.info("[ceaf] Empty CSV (treated as no data)")
                    break
                yield chunk, row_offset
                row_offset += len(chunk)
                del chunk
        finally:
            extracted.close()

    @staticmethod
    def _get(row: tuple[Any, ...], indexes: dict[str, int], column: str) -> str:
        index = indexes.get(column)
        return str(row[index]).strip() if index is not None else ""

    def transform(self, data: tuple[pd.DataFrame, int]) -> dict[str, Any]:
        """Transform one chunk using row tuples and globally unique row IDs."""
        frame, row_offset = data
        self.rows_in += len(frame)
        indexes = {str(name): index for index, name in enumerate(frame.columns)}
        expulsions: list[dict[str, Any]] = []
        person_rels: list[dict[str, str]] = []

        for local_index, row in enumerate(frame.itertuples(index=False, name=None)):
            cpf_raw = self._get(row, indexes, "cpf")
            digits = strip_document(cpf_raw)
            name = normalize_name(self._get(row, indexes, "nome"))
            if not name:
                continue

            cpf_formatted = format_cpf(cpf_raw) if len(digits) == 11 else cpf_raw
            expulsion_id = f"ceaf_{digits}_{row_offset + local_index}"
            expulsions.append({
                "expulsion_id": expulsion_id,
                "cpf": cpf_formatted,
                "name": name,
                "position": self._get(row, indexes, "cargo_efetivo"),
                "punishment_type": self._get(row, indexes, "tipo_punicao"),
                "date": parse_date(self._get(row, indexes, "data_publicacao")),
                "decree": self._get(row, indexes, "portaria"),
                "uf": self._get(row, indexes, "uf"),
                "source": "ceaf",
            })

            if len(digits) == 11:
                person_rels.append({
                    "source_key": cpf_formatted,
                    "target_key": expulsion_id,
                    "person_name": name,
                })

        logger.info(
            "[ceaf] Transformed %d rows into %d expulsions and %d person relations",
            len(frame),
            len(expulsions),
            len(person_rels),
        )
        return {"expulsions": expulsions, "person_rels": person_rels}

    def load(self, data: dict[str, Any]) -> None:
        """Load one bounded chunk, batching Person merges instead of one per row."""
        expulsions = data.get("expulsions", [])
        person_rels = data.get("person_rels", [])
        if not expulsions:
            return

        loader = Neo4jBatchLoader(self.driver)
        self.rows_loaded += loader.load_nodes(
            "Expulsion",
            expulsions,
            key_field="expulsion_id",
        )

        if not person_rels:
            return

        people_by_cpf: dict[str, dict[str, str]] = {}
        for rel in person_rels:
            people_by_cpf.setdefault(
                rel["source_key"],
                {"cpf": rel["source_key"], "name": rel["person_name"]},
            )
        self.rows_loaded += loader.load_nodes(
            "Person",
            list(people_by_cpf.values()),
            key_field="cpf",
        )

        query = (
            "UNWIND $rows AS row "
            "MATCH (p:Person {cpf: row.source_key}) "
            "MATCH (e:Expulsion {expulsion_id: row.target_key}) "
            "MERGE (p)-[:EXPULSO]->(e)"
        )
        self.rows_loaded += loader.run_query_with_retry(
            query,
            person_rels,
            batch_size=min(2_000, len(person_rels)),
        )
