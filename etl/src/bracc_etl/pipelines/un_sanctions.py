from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bracc_etl.base import Pipeline

if TYPE_CHECKING:
    from neo4j import Driver
from bracc_etl.loader import Neo4jBatchLoader
from bracc_etl.transforms import (
    deduplicate_rows,
    normalize_name,
)

logger = logging.getLogger(__name__)

VALID_ENTITY_TYPES = {"individual", "entity"}


def _generate_sanction_id(reference_number: str, name: str) -> str:
    """Generate a deterministic 16-char hex ID from reference_number + name."""
    raw = f"{reference_number}|{name}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


class UnSanctionsPipeline(Pipeline):
    """ETL pipeline for UN Security Council consolidated sanctions list.

    Loads all INDIVIDUAL and ENTITY entries as InternationalSanction nodes.
    Name-based matching to existing Person/Company nodes is attempted
    via MERGE on normalized name.
    """

    name = "un_sanctions"
    source_id = "un_sanctions"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)
        self._seen_sanction_ids: set[str] = set()

    def extract(self) -> list[dict[str, Any]]:
        """Compatibility extraction for callers requesting every entry."""
        return [entry for chunk in self.iter_extract() for entry in chunk]

    def _iter_json_entries(self, json_path: Path) -> Iterator[dict[str, Any]]:
        """Decode a top-level JSON array incrementally, retaining one object."""
        decoder = json.JSONDecoder()
        with json_path.open(encoding="utf-8") as source:
            buffer = ""
            position = 0
            first_value = True
            eof = False
            while True:
                if position >= len(buffer) and not eof:
                    buffer = source.read(64 * 1024)
                    position = 0
                    if not buffer:
                        eof = True

                while position < len(buffer) and buffer[position].isspace():
                    position += 1
                if first_value:
                    if position >= len(buffer):
                        if eof:
                            return
                        continue
                    if buffer[position] != "[":
                        raise ValueError(f"Expected a JSON array in {json_path}")
                    position += 1
                    first_value = False

                while True:
                    while position < len(buffer) and (
                        buffer[position].isspace() or buffer[position] == ","
                    ):
                        position += 1
                    if position < len(buffer) and buffer[position] == "]":
                        return
                    try:
                        entry, end = decoder.raw_decode(buffer, position)
                    except json.JSONDecodeError:
                        if eof:
                            if position >= len(buffer):
                                return
                            raise
                        tail = buffer[position:]
                        more = source.read(64 * 1024)
                        if not more:
                            eof = True
                        buffer = tail + more
                        position = 0
                        continue
                    position = end
                    if position > 64 * 1024:
                        buffer = buffer[position:]
                        position = 0
                    if isinstance(entry, dict):
                        yield entry
                    break

    def iter_extract(self) -> Iterator[list[dict[str, Any]]]:
        """Yield UN list entries in bounded batches from the JSON array."""
        self._seen_sanction_ids.clear()
        un_dir = Path(self.data_dir) / "un_sanctions"
        json_path = un_dir / "un_sanctions.json"
        if not json_path.exists():
            logger.warning("[un_sanctions] un_sanctions.json not found at %s", json_path)
            return

        logger.info("[un_sanctions] Reading %s", json_path)
        remaining = self.limit if self.limit else None
        total = 0
        batch: list[dict[str, Any]] = []
        for entry in self._iter_json_entries(json_path):
            if remaining is not None:
                if remaining <= 0:
                    break
                remaining -= 1
            batch.append(entry)
            if len(batch) >= self.chunk_size:
                total += len(batch)
                yield batch
                batch = []
        if batch:
            total += len(batch)
            yield batch
        logger.info("[un_sanctions] Extracted %d entries", total)

    def transform_chunk(
        self, data: list[dict[str, Any]]
    ) -> dict[str, list[dict[str, Any]]]:
        result = self.transform(data)
        new_ids = {
            sanction["sanction_id"]
            for sanction in result["sanctions"]
            if sanction["sanction_id"] not in self._seen_sanction_ids
        }
        self._seen_sanction_ids.update(new_ids)
        result["sanctions"] = [
            sanction for sanction in result["sanctions"]
            if sanction["sanction_id"] in new_ids
        ]
        result["person_rels"] = [
            rel for rel in result["person_rels"] if rel["source_key"] in new_ids
        ]
        result["company_rels"] = [
            rel for rel in result["company_rels"] if rel["source_key"] in new_ids
        ]
        return result

    def transform(self, data: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        sanctions: list[dict[str, Any]] = []
        person_rels: list[dict[str, Any]] = []
        company_rels: list[dict[str, Any]] = []
        dict_results: dict[str, list[dict[str, Any]]] = {}

        for entry in data:
            reference_number = str(entry.get("reference_number", "")).strip()
            if not reference_number:
                continue

            entity_type = str(entry.get("entity_type", "")).strip().lower()
            if entity_type not in VALID_ENTITY_TYPES:
                continue

            name_raw = str(entry.get("name", "")).strip()
            if not name_raw:
                continue

            name_normalized = normalize_name(name_raw)
            sanction_id = _generate_sanction_id(reference_number, name_raw)

            sanction: dict[str, Any] = {
                "sanction_id": sanction_id,
                "name": name_normalized,
                "original_name": name_raw,
                "entity_type": entity_type,
                "reference_number": reference_number,
                "listed_date": str(entry.get("listed_date", "")).strip(),
                "un_list_type": str(entry.get("un_list_type", "")).strip(),
                "nationality": str(entry.get("nationality", "")).strip(),
                "source": "un_sanctions",
                "source_list": "UN",
            }

            aliases = entry.get("aliases", [])
            if aliases:
                sanction["aliases"] = "|".join(str(a) for a in aliases)

            sanctions.append(sanction)

            # Build name-match relationships
            if entity_type == "individual":
                person_rels.append({
                    "source_key": sanction_id,
                    "target_key": name_normalized,
                })
            elif entity_type == "entity":
                company_rels.append({
                    "source_key": sanction_id,
                    "target_key": name_normalized,
                })

        dict_results["sanctions"] = deduplicate_rows(sanctions, ["sanction_id"])

        # Filter rels to only include sanctions that survived dedup
        valid_ids = {s["sanction_id"] for s in dict_results["sanctions"]}
        dict_results["person_rels"] = [r for r in person_rels if r["source_key"] in valid_ids]
        dict_results["company_rels"] = [r for r in company_rels if r["source_key"] in valid_ids]

        logger.info(
            "[un_sanctions] Transformed %d InternationalSanction nodes "
            "(%d person matches, %d company matches)",
            len(dict_results["sanctions"]),
            len(dict_results["person_rels"]),
            len(dict_results["company_rels"]),
        )
        return dict_results

    def load(self, data: dict[str, list[dict[str, Any]]]) -> None:
        loader = Neo4jBatchLoader(self.driver)

        if data["sanctions"]:
            loaded = loader.load_nodes(
                "InternationalSanction", data["sanctions"], key_field="sanction_id"
            )
            logger.info("[un_sanctions] Loaded %d InternationalSanction nodes", loaded)

        if data["person_rels"]:
            person_query = (
                "UNWIND $rows AS row "
                "MATCH (s:InternationalSanction {sanction_id: row.source_key}) "
                "MATCH (p:Person {name: row.target_key}) "
                "MERGE (p)-[r:UN_SANCTIONED]->(s) "
                "SET r.matched_by = 'name'"
            )
            loaded = loader.run_query_with_retry(person_query, data["person_rels"])
            logger.info("[un_sanctions] Created %d Person UN_SANCTIONED rels", loaded)

        if data["company_rels"]:
            company_query = (
                "UNWIND $rows AS row "
                "MATCH (s:InternationalSanction {sanction_id: row.source_key}) "
                "MATCH (c:Company {razao_social: row.target_key}) "
                "MERGE (c)-[r:UN_SANCTIONED]->(s) "
                "SET r.matched_by = 'name'"
            )
            loaded = loader.run_query_with_retry(company_query, data["company_rels"])
            logger.info("[un_sanctions] Created %d Company UN_SANCTIONED rels", loaded)
