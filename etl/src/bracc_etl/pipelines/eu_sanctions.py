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
    normalize_name,
)

logger = logging.getLogger(__name__)

# EU subject types we care about (full word or single-letter code)
EU_TYPE_PERSON = "person"
EU_TYPE_ENTERPRISE = "enterprise"
VALID_EU_TYPES = {EU_TYPE_PERSON, EU_TYPE_ENTERPRISE}
# Map single-letter codes to canonical type names
_EU_TYPE_MAP = {"p": EU_TYPE_PERSON, "e": EU_TYPE_ENTERPRISE}

# Cypher for name-based matching to Person nodes
MATCH_PERSON_QUERY = """
UNWIND $rows AS row
MATCH (p:Person) WHERE p.name = row.name
MATCH (s:InternationalSanction {sanction_id: row.sanction_id})
MERGE (p)-[:SANCIONADA_INTERNACIONALMENTE]->(s)
"""

# Cypher for name-based matching to Company nodes
MATCH_COMPANY_QUERY = """
UNWIND $rows AS row
MATCH (c:Company) WHERE c.razao_social = row.name
MATCH (s:InternationalSanction {sanction_id: row.sanction_id})
MERGE (c)-[:SANCIONADA_INTERNACIONALMENTE]->(s)
"""


def _generate_sanction_id(name: str, program: str, regulation: str) -> str:
    """Generate a deterministic 16-char hex ID from entity name, program, and regulation."""
    raw = f"{name}|{program}|{regulation}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _clean_entity_type(raw: str) -> str:
    """Normalize EU Entity_SubjectType field.

    Handles both full words ('person', 'enterprise') and
    single-letter codes ('P', 'E') from the consolidated CSV.
    """
    cleaned = raw.strip().lower()
    return _EU_TYPE_MAP.get(cleaned, cleaned)


class EuSanctionsPipeline(Pipeline):
    """ETL pipeline for EU consolidated sanctions list.

    Loads sanctioned entities as InternationalSanction nodes and creates
    SANCIONADA_INTERNACIONALMENTE relationships via name matching to
    existing Person/Company nodes.
    """

    name = "eu_sanctions"
    source_id = "eu_sanctions"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)

    def iter_extract(self) -> Iterator[pd.DataFrame]:
        """Yield bounded CSV chunks for the base ETL lifecycle."""
        eu_dir = Path(self.data_dir) / "eu_sanctions"
        csv_path = eu_dir / "eu_sanctions.csv"
        if not csv_path.exists():
            logger.warning("[eu_sanctions] eu_sanctions.csv not found at %s", csv_path)
            return

        logger.info("[eu_sanctions] Reading %s", csv_path)
        remaining = self.limit if self.limit else None
        for chunk in pd.read_csv(
            csv_path,
            dtype=str,
            encoding="utf-8-sig",
            keep_default_na=False,
            on_bad_lines="skip",
            sep=";",
            chunksize=self.chunk_size,
        ):
            if remaining is not None:
                if remaining <= 0:
                    return
                chunk = chunk.head(remaining)
                remaining -= len(chunk)
            if not chunk.empty:
                yield chunk

    def extract(self) -> pd.DataFrame:
        """Compatibility extraction for callers requesting the complete CSV."""
        chunks = list(self.iter_extract())
        if not chunks:
            return pd.DataFrame()
        return pd.concat(chunks, ignore_index=True)

    def transform(self, data: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
        if data is None or data.empty:
            return {"sanctions": [], "person_rels": [], "company_rels": []}

        sanctions: list[dict[str, Any]] = []
        person_rels: list[dict[str, Any]] = []
        company_rels: list[dict[str, Any]] = []
        indexes = {name: idx for idx, name in enumerate(data.columns)}

        def value(values: tuple[Any, ...], *keys: str) -> str:
            for key in keys:
                index = indexes.get(key)
                if index is not None:
                    result = str(values[index]).strip()
                    if result:
                        return result
            return ""

        for values in data.itertuples(index=False, name=None):
            # Support both old column names and new EU consolidated format
            name_raw = value(values, "NameAlias_WholeName", "Naal_wholename")
            if not name_raw:
                continue

            entity_type = _clean_entity_type(
                value(values, "Entity_SubjectType", "Subject_type"),
            )
            if entity_type not in VALID_EU_TYPES:
                continue

            program = value(values, "Regulation_Programme", "Programme")
            regulation = value(values, "Entity_LogicalId", "Entity_logical_id")
            listed_date = value(
                values, "Regulation_PublicationDate", "Leba_publication_date",
            )
            remark = value(values, "Entity_Remark", "Entity_remark")

            sanction_id = _generate_sanction_id(name_raw, program, regulation)
            name_normalized = normalize_name(name_raw)

            record: dict[str, Any] = {
                "sanction_id": sanction_id,
                "name": name_normalized,
                "original_name": name_raw,
                "entity_type": entity_type,
                "program": program,
                "regulation": regulation,
                "listed_date": listed_date,
                "remark": remark,
                "source": "eu_sanctions",
                "source_list": "EU",
            }
            sanctions.append(record)

            # Build relationship records for name-based matching
            rel = {"sanction_id": sanction_id, "name": name_normalized}
            if entity_type == EU_TYPE_PERSON:
                person_rels.append(rel)
            elif entity_type == EU_TYPE_ENTERPRISE:
                company_rels.append(rel)


        dict_results = {
            "sanctions": deduplicate_rows(sanctions, ["sanction_id"]),
            "person_rels": deduplicate_rows(person_rels, ["sanction_id"]),
            "company_rels": deduplicate_rows(company_rels, ["sanction_id"]),
        }

        logger.info(
            "[eu_sanctions] Transformed %d InternationalSanction nodes "
            "(%d person rels, %d company rels)",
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
            logger.info("[eu_sanctions] Loaded %d InternationalSanction nodes", loaded)

        if data["person_rels"]:
            count = loader.run_query_with_retry(
                MATCH_PERSON_QUERY, data["person_rels"]
            )
            logger.info(
                "[eu_sanctions] Created %d Person SANCIONADA_INT rels", count
            )

        if data["company_rels"]:
            count = loader.run_query_with_retry(
                MATCH_COMPANY_QUERY, data["company_rels"]
            )
            logger.info(
                "[eu_sanctions] Created %d Company SANCIONADA_INT rels", count
            )
