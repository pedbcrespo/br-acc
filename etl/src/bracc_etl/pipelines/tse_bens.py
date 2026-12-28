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
    strip_document,
)

logger = logging.getLogger(__name__)


def _parse_value(raw: str) -> float:
    """Parse a monetary value string to float. Returns 0.0 on failure."""
    if not raw:
        return 0.0
    cleaned = raw.strip().replace(",", ".")
    try:
        return float(cleaned)
    except (ValueError, TypeError):
        return 0.0


def _make_asset_id(cpf: str, year: str, asset_type: str, value: str, description: str) -> str:
    """Generate deterministic asset_id from key fields."""
    payload = f"{cpf}|{year}|{asset_type}|{value}|{description}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class TseBensPipeline(Pipeline):
    """ETL pipeline for TSE Bens Declarados (candidate declared assets)."""

    name = "tse_bens"
    source_id = "tse_bens"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)
        self._seen_asset_ids: set[str] = set()

    def extract(self) -> pd.DataFrame:
        """Compatibility extraction for callers requesting the complete CSV."""
        chunks = list(self.iter_extract())
        if not chunks:
            return pd.DataFrame()
        return pd.concat(chunks, ignore_index=True)

    def iter_extract(self) -> Iterator[pd.DataFrame]:
        """Read declared assets from CSV in bounded chunks."""
        self._seen_asset_ids.clear()
        bens_dir = Path(self.data_dir) / "tse_bens"
        csv_path = bens_dir / "bens.csv"
        if not csv_path.exists():
            msg = f"Data file not found: {csv_path}"
            raise FileNotFoundError(msg)

        columns = {
            "cpf", "nome_candidato", "ano", "tipo_bem", "descricao_bem",
            "valor_bem", "sigla_uf", "sigla_partido",
        }
        remaining = self.limit if self.limit else None
        total = 0
        for chunk in pd.read_csv(
            csv_path,
            dtype=str,
            keep_default_na=False,
            chunksize=self.chunk_size,
            usecols=lambda column: column in columns,
        ):
            if remaining is not None:
                if remaining <= 0:
                    return
                chunk = chunk.head(remaining)
                remaining -= len(chunk)
            if not chunk.empty:
                total += len(chunk)
                yield chunk
        logger.info("[tse_bens] Extracted %d rows", total)

    def transform_chunk(
        self, raw: pd.DataFrame
    ) -> dict[str, list[dict[str, Any]]]:
        result = self.transform(raw)
        new_assets = [
            asset for asset in result["assets"]
            if asset["asset_id"] not in self._seen_asset_ids
        ]
        new_ids = {asset["asset_id"] for asset in new_assets}
        self._seen_asset_ids.update(new_ids)
        result["assets"] = new_assets
        result["person_rels"] = [
            rel for rel in result["person_rels"] if rel["target_key"] in new_ids
        ]
        return result

    def transform(self, raw: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
        assets: list[dict[str, Any]] = []
        person_rels: list[dict[str, Any]] = []
        indexes = {name: idx for idx, name in enumerate(raw.columns)}

        def get_value(row: tuple[Any, ...], column: str) -> str:
            index = indexes.get(column)
            return str(row[index]) if index is not None else ""

        for row in raw.itertuples(index=False, name=None):
            cpf_raw = get_value(row, "cpf")
            digits = strip_document(cpf_raw)

            if len(digits) != 11:
                continue

            cpf_formatted = format_cpf(cpf_raw)
            nome = normalize_name(get_value(row, "nome_candidato"))
            year = get_value(row, "ano").strip()
            asset_type = get_value(row, "tipo_bem").strip()
            description = get_value(row, "descricao_bem").strip()
            value_raw = get_value(row, "valor_bem")
            asset_value = _parse_value(value_raw)
            uf = get_value(row, "sigla_uf").strip()
            partido = get_value(row, "sigla_partido").strip()

            asset_id = _make_asset_id(digits, year, asset_type, value_raw.strip(), description)

            assets.append({
                "asset_id": asset_id,
                "candidate_cpf": cpf_formatted,
                "candidate_name": nome,
                "asset_type": asset_type,
                "asset_description": description,
                "asset_value": asset_value,
                "election_year": int(year) if year.isdigit() else 0,
                "uf": uf,
                "partido": partido,
                "source": "tse_bens",
            })

            person_rels.append({
                "source_key": cpf_formatted,
                "target_key": asset_id,
                "person_name": nome,
            })

        assets = deduplicate_rows(assets, ["asset_id"])
        person_rels = deduplicate_rows(person_rels, ["source_key", "target_key"])

        logger.info(
            "[tse_bens] Transformed: %d assets, %d person rels",
            len(assets),
            len(person_rels),
        )
        return {"assets": assets, "person_rels": person_rels}

    def load(self, data: dict[str, list[dict[str, Any]]]) -> None:
        loader = Neo4jBatchLoader(self.driver)

        if data["assets"]:
            loader.load_nodes("DeclaredAsset", data["assets"], key_field="asset_id")

        # Ensure Person nodes exist for each candidate
        persons_seen: set[str] = set()
        unique_persons: list[dict[str, Any]] = []
        for rel in data["person_rels"]:
            cpf = rel["source_key"]
            if cpf not in persons_seen:
                persons_seen.add(cpf)
                unique_persons.append({"cpf": cpf, "name": rel["person_name"]})
        if unique_persons:
            loader.load_nodes("Person", unique_persons, key_field="cpf")
            del unique_persons

        if data["person_rels"]:
            query = (
                "UNWIND $rows AS row "
                "MATCH (p:Person {cpf: row.source_key}) "
                "MATCH (a:DeclaredAsset {asset_id: row.target_key}) "
                "MERGE (p)-[:DECLAROU_BEM]->(a)"
            )
            loader.run_query_with_retry(query, data["person_rels"])

        logger.info(
            "[tse_bens] Loaded: %d assets, %d persons, %d rels",
            len(data["assets"]),
            len(persons_seen),
            len(data["person_rels"]),
        )
