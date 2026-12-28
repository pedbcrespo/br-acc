from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from difflib import SequenceMatcher
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from bracc_etl.base import Pipeline

if TYPE_CHECKING:
    from neo4j import Driver
from bracc_etl.loader import Neo4jBatchLoader
from bracc_etl.transforms import (
    deduplicate_rows,
    normalize_name,
)

logger = logging.getLogger(__name__)

# Confidence thresholds for fuzzy name matching
EXACT_MATCH = 1.0
HIGH_CONFIDENCE = 0.85
MIN_CONFIDENCE = 0.7


def name_similarity(a: str, b: str) -> float:
    """Compute similarity ratio between two names (0.0-1.0)."""
    return SequenceMatcher(None, a.upper(), b.upper()).ratio()


class ICIJPipeline(Pipeline):
    """ETL pipeline for ICIJ OffshoreLeaks data (Panama/Paradise/Pandora Papers)."""

    name = "icij"
    source_id = "icij_offshore_leaks"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)
        self._eligible_db: sqlite3.Connection | None = None

    def iter_extract(self) -> Iterator[tuple[str, pd.DataFrame]]:
        """Yield node chunks before relationship chunks, indexing eligible IDs on disk."""
        icij_dir = Path(self.data_dir) / "icij"
        sources = (
            ("entities", icij_dir / "nodes-entities.csv"),
            ("officers", icij_dir / "nodes-officers.csv"),
            ("relationships", icij_dir / "relationships.csv"),
        )
        existing = [(kind, path) for kind, path in sources if path.exists()]
        if not existing:
            logger.warning("[icij] No source CSV files found in %s", icij_dir)
            return

        connection = sqlite3.connect("")
        self._eligible_db = connection
        try:
            connection.execute("CREATE TABLE entities (node_id TEXT PRIMARY KEY)")
            connection.execute("CREATE TABLE officers (node_id TEXT PRIMARY KEY)")
            for kind, path in existing:
                if kind == "relationships":
                    continue
                remaining = self.limit if self.limit else None
                for chunk in pd.read_csv(
                    path,
                    dtype=str,
                    keep_default_na=False,
                    chunksize=self.chunk_size,
                ):
                    if remaining is not None:
                        if remaining <= 0:
                            break
                        chunk = chunk.head(remaining)
                        remaining -= len(chunk)
                    yield kind, chunk

            relationship_path = icij_dir / "relationships.csv"
            if relationship_path.exists():
                remaining = self.limit if self.limit else None
                for chunk in pd.read_csv(
                    relationship_path,
                    dtype=str,
                    keep_default_na=False,
                    chunksize=self.chunk_size,
                ):
                    if remaining is not None:
                        if remaining <= 0:
                            break
                        chunk = chunk.head(remaining)
                        remaining -= len(chunk)
                    yield "relationships", chunk
        finally:
            connection.close()
            self._eligible_db = None

    def _eligible_ids(self, table: str, ids: list[str]) -> set[str]:
        connection = self._eligible_db
        if connection is None or not ids:
            return set()
        eligible: set[str] = set()
        for start in range(0, len(ids), 500):
            batch = ids[start : start + 500]
            placeholders = ",".join("?" for _ in batch)
            query = f"SELECT node_id FROM {table} WHERE node_id IN ({placeholders})"
            eligible.update(row[0] for row in connection.execute(query, batch))
        return eligible

    @staticmethod
    def _is_brazilian(row: pd.Series) -> bool:
        """Check if a row has Brazilian connections."""
        jurisdiction = str(row.get("jurisdiction", "")).upper()
        country_codes = str(row.get("country_codes", "")).upper()
        countries = str(row.get("countries", "")).upper()
        address = str(row.get("address", "")).upper()

        brazil_terms = {"BRA", "BRAZIL", "BRASIL"}
        for field in (jurisdiction, country_codes, countries, address):
            for term in brazil_terms:
                if term in field:
                    return True
        return False

    def extract(self) -> dict[str, pd.DataFrame]:
        """Compatibility extraction for callers requesting complete DataFrames."""
        icij_dir = Path(self.data_dir) / "icij"
        read_opts = {"dtype": str, "keep_default_na": False}
        return {
            "entities": pd.read_csv(icij_dir / "nodes-entities.csv", **read_opts)
            if (icij_dir / "nodes-entities.csv").exists() else pd.DataFrame(),
            "officers": pd.read_csv(icij_dir / "nodes-officers.csv", **read_opts)
            if (icij_dir / "nodes-officers.csv").exists() else pd.DataFrame(),
            "intermediaries": pd.DataFrame(),
            "relationships": pd.read_csv(icij_dir / "relationships.csv", **read_opts)
            if (icij_dir / "relationships.csv").exists() else pd.DataFrame(),
        }

    def _transform_entities(self, entities_raw: pd.DataFrame) -> list[dict[str, Any]]:
        """Transform ICIJ entity nodes, filtering for Brazilian connections."""
        entities: list[dict[str, Any]] = []

        for _, row in  entities_raw.iterrows():
            if not self._is_brazilian(row):
                continue

            node_id = str(row.get("node_id", "")).strip()
            if not node_id:
                continue

            name_raw = str(row.get("name", "")).strip()
            if not name_raw:
                continue

            entities.append({
                "offshore_id": f"icij_{node_id}",
                "name": normalize_name(name_raw),
                "original_name": name_raw,
                "jurisdiction": str(row.get("jurisdiction", "")).strip(),
                "country_codes": str(row.get("country_codes", "")).strip(),
                "source_investigation": str(row.get("sourceID", "")).strip(),
                "status": str(row.get("status", "")).strip(),
                "incorporation_date": str(row.get("incorporation_date", "")).strip(),
                "address": str(row.get("address", "")).strip(),
                "source": "icij_offshore_leaks",
            })

        return entities

    def _transform_officers(self, officers_raw: pd.DataFrame) -> list[dict[str, Any]]:
        """Transform ICIJ officer nodes, filtering for Brazilian connections."""
        officers: list[dict[str, Any]] = []

        for _, row in officers_raw.iterrows():
            if not self._is_brazilian(row):
                continue

            node_id = str(row.get("node_id", "")).strip()
            if not node_id:
                continue

            name_raw = str(row.get("name", "")).strip()
            if not name_raw:
                continue

            officers.append({
                "offshore_officer_id": f"icij_{node_id}",
                "name": normalize_name(name_raw),
                "original_name": name_raw,
                "country_codes": str(row.get("country_codes", "")).strip(),
                "source_investigation": str(row.get("sourceID", "")).strip(),
                "source": "icij_offshore_leaks",
            })

        return officers

    def _transform_relationships(
        self,
        relationships_raw: pd.DataFrame,
        offshore_entities: list[dict[str, Any]],
        offshore_officers: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Build OFFICER_OF and INTERMEDIARY_OF relationships from the relationships CSV."""
        officer_rels: list[dict[str, Any]] = []
        intermediary_rels: list[dict[str, Any]] = []

        entity_ids = {e["offshore_id"] for e in offshore_entities}
        officer_ids = {o["offshore_officer_id"] for o in offshore_officers}

        for _, row in relationships_raw.iterrows():
            node_id_start = str(row.get("node_id_start", "")).strip()
            node_id_end = str(row.get("node_id_end", "")).strip()
            rel_type = str(row.get("rel_type", "")).strip().lower()
            link = str(row.get("link", "")).strip()

            start_key = f"icij_{node_id_start}"
            end_key = f"icij_{node_id_end}"

            if "officer" in rel_type or "officer" in link.lower():
                if start_key in officer_ids and end_key in entity_ids:
                    officer_rels.append({
                        "source_key": start_key,
                        "target_key": end_key,
                        "link": link,
                        "source_investigation": str(row.get("sourceID", "")).strip(),
                    })
            elif (
                "intermediary" in rel_type or "intermediary" in link.lower()
            ) and end_key in entity_ids:
                intermediary_rels.append({
                        "source_key": start_key,
                        "target_key": end_key,
                        "link": link,
                        "source_investigation": str(row.get("sourceID", "")).strip(),
                    })

        return officer_rels, intermediary_rels

    def transform(
        self, data: tuple[str, pd.DataFrame] | dict[str, pd.DataFrame],
    ) -> dict[str, list[dict[str, Any]]]:
        if isinstance(data, tuple):
            kind, chunk = data
            if kind == "entities":
                entities = self._transform_entities(chunk)
                if self._eligible_db is not None:
                    self._eligible_db.executemany(
                        "INSERT OR IGNORE INTO entities VALUES (?)",
                        ((entity["offshore_id"],) for entity in entities),
                    )
                return {
                    "offshore_entities": deduplicate_rows(entities, ["offshore_id"]),
                }
            if kind == "officers":
                officers = self._transform_officers(chunk)
                if self._eligible_db is not None:
                    self._eligible_db.executemany(
                        "INSERT OR IGNORE INTO officers VALUES (?)",
                        ((officer["offshore_officer_id"],) for officer in officers),
                    )
                return {
                    "offshore_officers": deduplicate_rows(
                        officers, ["offshore_officer_id"],
                    ),
                }

            indexes = {name: idx for idx, name in enumerate(chunk.columns)}
            start_index = indexes.get("node_id_start")
            end_index = indexes.get("node_id_end")
            start_ids: list[str] = []
            end_ids: list[str] = []
            for values in chunk.itertuples(index=False, name=None):
                start = str(values[start_index]).strip() if start_index is not None else ""
                end = str(values[end_index]).strip() if end_index is not None else ""
                if start:
                    start_ids.append(f"icij_{start}")
                if end:
                    end_ids.append(f"icij_{end}")
            eligible_officers = self._eligible_ids("officers", start_ids)
            eligible_entities = self._eligible_ids("entities", end_ids)
            officer_nodes = [
                {"offshore_officer_id": node_id} for node_id in eligible_officers
            ]
            entity_nodes = [{"offshore_id": node_id} for node_id in eligible_entities]
            officer_rels, intermediary_rels = self._transform_relationships(
                chunk, entity_nodes, officer_nodes,
            )
            return {
                "officer_of_rels": deduplicate_rows(
                    officer_rels, ["source_key", "target_key", "link"],
                ),
                "intermediary_of_rels": deduplicate_rows(
                    intermediary_rels, ["source_key", "target_key", "link"],
                ),
            }

        dict_result: dict[str, list[dict[str, Any]]] = {
            "offshore_entities": deduplicate_rows(
                self._transform_entities(data.get("entities", pd.DataFrame())),
                ["offshore_id"],
            ),
            "offshore_officers": deduplicate_rows(
                self._transform_officers(data.get("officers", pd.DataFrame())),
                ["offshore_officer_id"],
            ),
        }
        dict_result["officer_of_rels"], dict_result["intermediary_of_rels"] = (
            self._transform_relationships(
                data.get("relationships", pd.DataFrame()),
                dict_result["offshore_entities"],
                dict_result["offshore_officers"],
            )
        )

        logger.info(
            "[icij] Transformed %d OffshoreEntity, %d OffshoreOfficer, "
            "%d OFFICER_OF, %d INTERMEDIARY_OF",
            len(dict_result["offshore_entities"]),
            len(dict_result["offshore_officers"]),
            len(dict_result["officer_of_rels"]),
            len(dict_result["intermediary_of_rels"]),
        )
        return dict_result

    def load(self, data: dict[str, list[dict[str, Any]]]) -> None:
        loader = Neo4jBatchLoader(self.driver)
        offshore_entities = data.get("offshore_entities", [])
        offshore_officers = data.get("offshore_officers", [])
        officer_of_rels = data.get("officer_of_rels", [])
        intermediary_of_rels = data.get("intermediary_of_rels", [])

        if offshore_entities:
            loaded = loader.load_nodes(
                "OffshoreEntity", offshore_entities, key_field="offshore_id"
            )
            logger.info("[icij] Loaded %d OffshoreEntity nodes", loaded)

        if offshore_officers:
            loaded = loader.load_nodes(
                "OffshoreOfficer", offshore_officers, key_field="offshore_officer_id"
            )
            logger.info("[icij] Loaded %d OffshoreOfficer nodes", loaded)

        if officer_of_rels:
            query = (
                "UNWIND $rows AS row "
                "MATCH (o:OffshoreOfficer {offshore_officer_id: row.source_key}) "
                "MATCH (e:OffshoreEntity {offshore_id: row.target_key}) "
                "MERGE (o)-[r:OFFICER_OF]->(e) "
                "SET r.link = row.link, "
                "    r.source_investigation = row.source_investigation"
            )
            loaded = loader.run_query_with_retry(query, officer_of_rels)
            logger.info("[icij] Loaded %d OFFICER_OF relationships", loaded)

        if intermediary_of_rels:
            query = (
                "UNWIND $rows AS row "
                "MATCH (i:OffshoreOfficer {offshore_officer_id: row.source_key}) "
                "MATCH (e:OffshoreEntity {offshore_id: row.target_key}) "
                "MERGE (i)-[r:INTERMEDIARY_OF]->(e) "
                "SET r.link = row.link, "
                "    r.source_investigation = row.source_investigation"
            )
            loaded = loader.run_query_with_retry(query, intermediary_of_rels)
            logger.info("[icij] Loaded %d INTERMEDIARY_OF relationships", loaded)
