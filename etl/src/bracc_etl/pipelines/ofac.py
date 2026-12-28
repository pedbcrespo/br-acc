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
    normalize_name,
)

logger = logging.getLogger(__name__)

# OFAC SDN CSV has no header row. Column names assigned positionally.
SDN_COLUMNS = [
    "ent_num",
    "sdn_name",
    "sdn_type",
    "program",
    "title",
    "call_sign",
    "vess_type",
    "tonnage",
    "grt",
    "vess_flag",
    "vess_owner",
    "remarks",
]

# SDN types we care about
SDN_TYPE_INDIVIDUAL = "individual"
SDN_TYPE_ENTITY = "entity"
VALID_SDN_TYPES = {SDN_TYPE_INDIVIDUAL, SDN_TYPE_ENTITY}


def _clean_sdn_type(raw: str) -> str:
    """Normalize SDN_Type field (strip whitespace, dashes, lowercase)."""
    cleaned = raw.strip().strip("-").strip().lower()
    return cleaned


class OfacPipeline(Pipeline):
    """ETL pipeline for OFAC SDN (US Treasury Specially Designated Nationals) data.

    Loads all SDN entries as InternationalSanction nodes.
    Matching to existing Company/Person nodes is done separately
    via entity resolution.
    """

    name = "ofac"
    source_id = "ofac_sdn"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)

    def iter_extract(self) -> Iterator[pd.DataFrame]:
        """Yield bounded rows from the headerless OFAC SDN CSV."""
        ofac_dir = Path(self.data_dir) / "ofac"
        csv_path = ofac_dir / "sdn.csv"
        if not csv_path.exists():
            logger.warning("[ofac] sdn.csv not found at %s", csv_path)
            return

        logger.info("[ofac] Reading %s", csv_path)
        remaining = self.limit if self.limit else None
        for chunk in pd.read_csv(
            csv_path,
            header=None,
            names=SDN_COLUMNS,
            dtype=str,
            encoding="utf-8",
            keep_default_na=False,
            on_bad_lines="skip",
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
        """Compatibility extraction for callers requesting all SDN rows."""
        ofac_dir = Path(self.data_dir) / "ofac"
        csv_path = ofac_dir / "sdn.csv"
        if not csv_path.exists():
            return pd.DataFrame()
        raw = pd.read_csv(
            csv_path,
            header=None,
            names=SDN_COLUMNS,
            dtype=str,
            encoding="utf-8",
            keep_default_na=False,
            on_bad_lines="skip",
        )
        return raw.head(self.limit) if self.limit else raw

    def transform(self, data: pd.DataFrame) -> list[dict[str, Any]]:
        if data is None or data.empty:
            return []

        sanctions: list[dict[str, Any]] = []
        indexes = {name: idx for idx, name in enumerate(data.columns)}

        def value(values: tuple[Any, ...], column: str) -> str:
            index = indexes.get(column)
            return str(values[index]) if index is not None else ""

        for values in data.itertuples(index=False, name=None):
            ent_num = value(values, "ent_num").strip()
            if not ent_num:
                continue

            sdn_type = _clean_sdn_type(value(values, "sdn_type"))
            if sdn_type not in VALID_SDN_TYPES:
                continue

            name_raw = value(values, "sdn_name").strip()
            if not name_raw:
                continue

            sanctions.append({
                "sanction_id": f"ofac_{ent_num}",
                "name": normalize_name(name_raw),
                "original_name": name_raw,
                "sdn_type": sdn_type,
                "program": value(values, "program").strip(),
                "title": value(values, "title").strip(),
                "remarks": value(values, "remarks").strip(),
                "source": "ofac_sdn",
            })

        sanctions = deduplicate_rows(sanctions, ["sanction_id"])

        logger.info(
            "[ofac] Transformed %d InternationalSanction nodes",
            len(sanctions),
        )
        return sanctions

    def load(self, sanctions: list[dict[str, Any]]) -> None:
        loader = Neo4jBatchLoader(self.driver)

        if sanctions:
            loaded = loader.load_nodes(
                "InternationalSanction", sanctions, key_field="sanction_id"
            )
            logger.info("[ofac] Loaded %d InternationalSanction nodes", loaded)
