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

logger = logging.getLogger(__name__)

# UF IBGE numeric code -> state abbreviation
UF_CODE_MAP = {
    "11": "RO", "12": "AC", "13": "AM", "14": "RR", "15": "PA",
    "16": "AP", "17": "TO", "21": "MA", "22": "PI", "23": "CE",
    "24": "RN", "25": "PB", "26": "PE", "27": "AL", "28": "SE",
    "29": "BA", "31": "MG", "32": "ES", "33": "RJ", "35": "SP",
    "41": "PR", "42": "SC", "43": "RS", "50": "MS", "51": "MT",
    "52": "GO", "53": "DF",
}


class RaisPipeline(Pipeline):
    """ETL pipeline for RAIS (Relacao Anual de Informacoes Sociais) labor data.

    RAIS public microdata is de-identified (no CNPJ/CPF). This pipeline
    aggregates establishment-level data by CNAE subclass + UF into
    LaborStats nodes. These are sector-level reference data (not entity-level),
    joined to Company nodes at query time via CNAE prefix matching.

    Data source: ftp://ftp.mtps.gov.br/pdet/microdados/RAIS/
    """

    name = "rais"
    source_id = "rais_mte"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)
        self._has_loaded_stats = False

    def iter_extract(self) -> Iterator[list[dict[str, Any]]]:
        """Yield sector statistics in bounded batches."""
        rais_dir = Path(self.data_dir) / "rais"
        aggregate_path = rais_dir / "rais_2022_aggregated.csv"
        remaining = self.limit if self.limit else None

        if aggregate_path.exists():
            logger.info("Reading pre-aggregated RAIS data from %s", aggregate_path.name)
            for chunk in pd.read_csv(
                aggregate_path,
                dtype=str,
                keep_default_na=False,
                chunksize=self.chunk_size,
            ):
                rows = self._from_aggregated(chunk)
                if remaining is not None:
                    rows = rows[:remaining]
                    remaining -= len(rows)
                if rows:
                    yield rows
                if remaining is not None and remaining <= 0:
                    return
            return

        raw_files = sorted(rais_dir.glob("RAIS_ESTAB_PUB*.txt*"))
        if not raw_files:
            logger.warning("No RAIS data files found in %s", rais_dir)
            return

        aggregate, total_rows = self._aggregate_raw(raw_files[0])
        rows = self._records_from_aggregate(aggregate, total_rows)
        if remaining is not None:
            rows = rows[:remaining]
        for start in range(0, len(rows), self.chunk_size):
            yield rows[start : start + self.chunk_size]

    def extract(self) -> list[dict[str, Any]]:
        """Read RAIS establishment microdata and aggregate by CNAE + UF.

        If a pre-aggregated CSV exists, use it directly. Otherwise,
        aggregate from the raw .txt file.
        """
        rais_dir = Path(self.data_dir) / "rais"

        # Try pre-aggregated CSV first
        agg_path = rais_dir / "rais_2022_aggregated.csv"
        if agg_path.exists():
            logger.info("Reading pre-aggregated RAIS data from %s", agg_path.name)
            df = pd.read_csv(agg_path, dtype=str, keep_default_na=False)
            return self._from_aggregated(df)

        # Otherwise aggregate from raw microdata
        raw_files = sorted(rais_dir.glob("RAIS_ESTAB_PUB*.txt*"))
        if not raw_files:
            logger.warning("No RAIS data files found in %s", rais_dir)
            return []

        aggregate, total_rows = self._aggregate_raw(raw_files[0])
        return self._records_from_aggregate(aggregate, total_rows)

    def _from_aggregated(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        """Load from pre-aggregated CSV."""
        rows: list[dict[str, Any]] = []
        indexes = {name: idx for idx, name in enumerate(df.columns)}

        def value(values: tuple[Any, ...], name: str) -> str:
            index = indexes.get(name)
            return str(values[index]) if index is not None else ""

        for values in df.itertuples(index=False, name=None):
            cnae = value(values, "cnae_subclass").strip()
            uf = value(values, "uf").strip()
            if not cnae or not uf:
                continue
            rows.append({
                "stats_id": f"rais_2022_{cnae}_{uf}",
                "cnae_subclass": cnae,
                "uf": uf,
                "year": 2022,
                "establishment_count": self._parse_int(value(values, "establishment_count")),
                "total_employees": self._parse_int(value(values, "total_employees")),
                "total_clt": self._parse_int(value(values, "total_clt")),
                "total_statutory": self._parse_int(value(values, "total_statutory")),
                "avg_employees": self._parse_float(value(values, "avg_employees")),
                "source": "rais_mte",
            })
        logger.info("Loaded %d aggregated RAIS records", len(rows))
        return rows

    @staticmethod
    def _parse_int(value: str) -> int:
        try:
            return int(value.strip() or "0")
        except ValueError:
            return 0

    @staticmethod
    def _parse_float(value: str) -> float:
        try:
            return float(value.strip() or "0")
        except ValueError:
            return 0.0

    def _aggregate_raw(
        self, raw_path: Path,
    ) -> tuple[dict[tuple[str, str], dict[str, Any]], int]:
        """Aggregate raw RAIS microdata file by CNAE + UF."""
        logger.info("Aggregating raw RAIS data from %s", raw_path.name)

        agg: dict[tuple[str, str], dict[str, Any]] = {}
        total_rows = 0

        chunks = pd.read_csv(
            raw_path,
            sep=";",
            encoding="latin-1",
            dtype=str,
            keep_default_na=False,
            usecols=[
                "CNAE 2.0 Subclasse", "Qtd Vínculos Ativos",
                "Qtd Vínculos CLT", "Qtd Vínculos Estatutários", "UF",
            ],
            chunksize=self.chunk_size,
        )

        for chunk in chunks:
            total_rows += len(chunk)
            indexes = {name: idx for idx, name in enumerate(chunk.columns)}
            cnae_idx = indexes["CNAE 2.0 Subclasse"]
            uf_idx = indexes["UF"]
            employee_idx = indexes["Qtd Vínculos Ativos"]
            clt_idx = indexes["Qtd Vínculos CLT"]
            statutory_idx = indexes["Qtd Vínculos Estatutários"]
            for values in chunk.itertuples(index=False, name=None):
                cnae = str(values[cnae_idx]).strip()
                uf_code = str(values[uf_idx]).strip()
                if not cnae or cnae == "0":
                    continue
                uf = UF_CODE_MAP.get(uf_code, uf_code)
                vinculos = self._parse_int(str(values[employee_idx]))
                vinculos_clt = self._parse_int(str(values[clt_idx]))
                vinculos_estat = self._parse_int(str(values[statutory_idx]))
                key = (cnae, uf)
                if key not in agg:
                    agg[key] = {
                        "cnae_subclass": cnae,
                        "uf": uf,
                        "establishment_count": 0,
                        "total_employees": 0,
                        "total_clt": 0,
                        "total_statutory": 0,
                    }
                agg[key]["establishment_count"] += 1
                agg[key]["total_employees"] += vinculos
                agg[key]["total_clt"] += vinculos_clt
                agg[key]["total_statutory"] += vinculos_estat
            logger.info("  Processed %d rows", total_rows)

        return agg, total_rows

    @staticmethod
    def _records_from_aggregate(
        agg: dict[tuple[str, str], dict[str, Any]],
        total_rows: int,
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for v in agg.values():
            est_count = v["establishment_count"]
            rows.append({
                "stats_id": f"rais_2022_{v['cnae_subclass']}_{v['uf']}",
                "cnae_subclass": v["cnae_subclass"],
                "uf": v["uf"],
                "year": 2022,
                "establishment_count": est_count,
                "total_employees": v["total_employees"],
                "total_clt": v["total_clt"],
                "total_statutory": v["total_statutory"],
                "avg_employees": round(v["total_employees"] / est_count, 1)
                if est_count > 0
                else 0,
                "source": "rais_mte",
            })

        logger.info(
            "Aggregated %d rows into %d CNAE+UF stats from %d raw records",
            total_rows, len(rows), total_rows,
        )
        return rows

    def transform(self, data: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """No additional transform needed — aggregation is done in extract."""
        return data

    def load(self, data: list[dict[str, Any]]) -> None:
        """Load LaborStats nodes (sector reference data, no relationships)."""
        loader = Neo4jBatchLoader(self.driver)

        if not data:
            logger.warning("No RAIS labor stats to load")
            return

        # Load LaborStats nodes
        logger.info("Loading %d LaborStats nodes...", len(data))
        loader.load_nodes("LaborStats", data, key_field="stats_id")
        self._has_loaded_stats = True

        logger.info(
            "Loaded %d stats covering %d establishments, %d employees",
            len(data),
            sum(s["establishment_count"] for s in data),
            sum(s["total_employees"] for s in data),
        )

    def finalize(self) -> None:
        """Create lookup indexes once after all batches are loaded."""
        if not self._has_loaded_stats:
            return
        with self.driver.session(database=self.neo4j_database) as session:
            session.run(
                "CREATE INDEX labor_stats_cnae IF NOT EXISTS "
                "FOR (l:LaborStats) ON (l.cnae_subclass)"
            )
            session.run(
                "CREATE INDEX labor_stats_uf IF NOT EXISTS "
                "FOR (l:LaborStats) ON (l.uf)"
            )

        logger.info("LaborStats nodes loaded. Indexes created.")
