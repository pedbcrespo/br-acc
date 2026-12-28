"""ETL pipeline for PNCP (Portal Nacional de Contratações Públicas) bids.

Ingests procurement publications from all government levels via the PNCP REST API.
Creates Bid nodes linked to Company (agency) nodes via LICITOU relationships.
Distinct from ComprasNet pipeline — this covers the publication/bid stage
(licitações, pregões, dispensas), not the contract execution stage.

Data source: https://pncp.gov.br/api/consulta/v1/contratacoes/publicacao
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bracc_etl.base import Pipeline
from bracc_etl.loader import Neo4jBatchLoader
from bracc_etl.transforms import (
    cap_contract_value,
    deduplicate_rows,
    format_cnpj,
    normalize_name,
    strip_document,
)

if TYPE_CHECKING:
    from neo4j import Driver

logger = logging.getLogger(__name__)

# PNCP modalidade IDs to human-readable labels
_MODALIDADE_MAP: dict[int, str] = {
    1: "leilao_eletronico",
    3: "concurso",
    4: "dialogo_competitivo",
    5: "concorrencia",
    6: "pregao_eletronico",
    7: "cotacao_eletronica",
    8: "dispensa",
    9: "inexigibilidade",
    10: "manifestacao_interesse",
    11: "pre_qualificacao",
    12: "credenciamento",
    13: "ata_pre_existente",
}

# PNCP esfera IDs to labels
_ESFERA_MAP: dict[str, str] = {
    "F": "federal",
    "E": "estadual",
    "M": "municipal",
    "D": "distrital",
}


class PncpPipeline(Pipeline):
    """ETL pipeline for PNCP procurement bid publications."""

    name = "pncp"
    source_id = "pncp_bids"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)
        self.coverage_start: str = ""
        self.coverage_end: str = ""
        self.coverage_complete: bool = False
        self._processed_bids = 0

    def _iter_json_records(self, path: Path) -> Iterator[dict[str, Any]]:
        """Yield objects from a top-level JSON array or an API ``data`` array."""
        decoder = json.JSONDecoder(strict=False)
        buffer = ""
        eof = False
        with path.open(encoding="utf-8") as source:
            while not buffer.strip() and not eof:
                buffer = source.read(64 * 1024)
                eof = not buffer
            buffer = buffer.lstrip()
            if buffer.startswith("["):
                buffer = buffer[1:]
            elif buffer.startswith("{"):
                match = re.search(r'"data"\s*:\s*\[', buffer)
                while match is None and not eof:
                    more = source.read(64 * 1024)
                    eof = not more
                    buffer += more
                    match = re.search(r'"data"\s*:\s*\[', buffer)
                if match is None:
                    raise ValueError(f"No data array found in {path}")
                buffer = buffer[match.end():]
            else:
                raise ValueError(f"Unexpected JSON format in {path}")

            while True:
                buffer = buffer.lstrip()
                if buffer.startswith(","):
                    buffer = buffer[1:].lstrip()
                if buffer.startswith("]"):
                    return
                try:
                    record, end = decoder.raw_decode(buffer)
                except json.JSONDecodeError:
                    more = source.read(64 * 1024)
                    eof = not more
                    buffer += more
                    if eof:
                        raise
                    continue
                if isinstance(record, dict):
                    yield record
                buffer = buffer[end:]

    def _set_coverage(self, src_dir: Path, json_files: list[Path]) -> None:
        manifest_path = src_dir / "coverage.json"
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                self.coverage_start = str(manifest.get("coverage_start", "")).strip()
                self.coverage_end = str(manifest.get("coverage_end", "")).strip()
                self.coverage_complete = bool(manifest.get("coverage_complete", False))
                return
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Invalid PNCP coverage manifest %s: %s", manifest_path, exc)

        first_date = ""
        last_date = ""
        for path in json_files:
            try:
                for record in self._iter_json_records(path):
                    candidate = str(record.get("dataPublicacaoPncp", "")).strip()[:10]
                    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", candidate):
                        if not first_date or candidate < first_date:
                            first_date = candidate
                        if not last_date or candidate > last_date:
                            last_date = candidate
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                logger.warning("Failed to scan PNCP coverage in %s: %s", path.name, exc)
        if first_date:
            self.coverage_start = first_date
            self.coverage_end = last_date
            self.coverage_complete = False
            return

        months = [
            f"{match.group(1)}-{match.group(2)}"
            for path in json_files
            if (match := re.search(r"(\d{4})(\d{2})", path.stem))
        ]
        if months:
            self.coverage_start = f"{min(months)}-01"
            self.coverage_end = f"{max(months)}-31"
            self.coverage_complete = False

    def iter_extract(self) -> Iterator[list[dict[str, Any]]]:
        """Stream records in bounded batches after determining coverage metadata."""
        src_dir = Path(self.data_dir) / "pncp"
        json_files = sorted(src_dir.glob("pncp_*.json"))
        if not json_files:
            logger.warning("No PNCP JSON files found in %s", src_dir)
            return

        self._processed_bids = 0
        self._set_coverage(src_dir, json_files)
        batch: list[dict[str, Any]] = []
        raw_total = 0
        for path in json_files:
            try:
                file_total = 0
                for record in self._iter_json_records(path):
                    if self.limit and self._processed_bids >= self.limit:
                        break
                    batch.append(record)
                    file_total += 1
                    raw_total += 1
                    if len(batch) >= self.chunk_size:
                        yield batch
                        batch = []
                logger.info("  Read %d records from %s", file_total, path.name)
            except (json.JSONDecodeError, OSError, ValueError) as exc:
                logger.warning("Failed to parse JSON from %s: %s", path.name, exc)
                continue
            if self.limit and self._processed_bids >= self.limit:
                break
        if batch:
            yield batch

        logger.info(
            "PNCP coverage window: start=%s end=%s complete=%s",
            self.coverage_start or "unknown",
            self.coverage_end or "unknown",
            self.coverage_complete,
        )
        logger.info("Total raw records read: %d", raw_total)

    def extract(self) -> list[dict[str, Any]]:
        """Compatibility extraction for callers requesting the complete record list."""
        return [record for batch in self.iter_extract() for record in batch]

    def transform(self, data: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Normalize fields, format CNPJs, deduplicate by bid_id."""
        if not data:
            return []

        bids: list[dict[str, Any]] = []
        skipped_no_cnpj = 0
        skipped_zero_value = 0

        for rec in data:
            # Extract agency CNPJ
            org = rec.get("orgaoEntidade") or {}
            cnpj_raw = str(org.get("cnpj", "")).strip()
            cnpj_digits = strip_document(cnpj_raw)

            if len(cnpj_digits) != 14:
                skipped_no_cnpj += 1
                continue

            agency_cnpj = format_cnpj(cnpj_raw)

            # Extract value (prefer homologado, fallback to estimado)
            valor = rec.get("valorTotalHomologado") or rec.get("valorTotalEstimado") or 0
            if not valor or float(valor) <= 0:
                skipped_zero_value += 1
                continue

            # Build stable bid ID from PNCP control number
            numero_controle = str(rec.get("numeroControlePNCP", "")).strip()
            if not numero_controle:
                # Fallback: compose from org CNPJ + sequence + year
                seq = rec.get("sequencialCompra", "")
                ano = rec.get("anoCompra", "")
                numero_controle = f"{cnpj_digits}-1-{seq:06d}/{ano}" if seq and ano else ""

            if not numero_controle:
                continue

            # Agency info
            agency_name = normalize_name(str(org.get("razaoSocial", "")))

            # Location from unidadeOrgao
            unidade = rec.get("unidadeOrgao") or {}
            municipality = str(unidade.get("municipioNome", "")).strip()
            state = str(unidade.get("ufSigla", "")).strip()

            # Modality
            modalidade_id = rec.get("modalidadeId")
            modality = _MODALIDADE_MAP.get(modalidade_id, "") if modalidade_id else ""
            modalidade_nome = str(rec.get("modalidadeNome", "")).strip()

            # Government sphere
            esfera_id = str(org.get("esferaId", "")).strip()
            esfera = _ESFERA_MAP.get(esfera_id, esfera_id)

            # Dates
            data_pub = str(rec.get("dataPublicacaoPncp", "")).strip()
            date = data_pub[:10] if data_pub else ""

            # Status
            status = str(rec.get("situacaoCompraNome", "")).strip()

            # Description
            objeto = normalize_name(str(rec.get("objetoCompra", "")))

            bids.append({
                "bid_id": numero_controle,
                "description": objeto,
                "modality": modality or modalidade_nome,
                "amount": cap_contract_value(float(valor)),
                "date": date,
                "status": status,
                "agency_name": agency_name,
                "agency_cnpj": agency_cnpj,
                "municipality": municipality,
                "state": state,
                "esfera": esfera,
                "processo": str(rec.get("processo", "")).strip(),
                "srp": bool(rec.get("srp", False)),
                "source": "pncp",
                "coverage_start": self.coverage_start,
                "coverage_end": self.coverage_end,
                "coverage_complete": self.coverage_complete,
            })

        bids = deduplicate_rows(bids, ["bid_id"])

        logger.info(
            "Transformed: %d bids (skipped %d no-CNPJ, %d zero-value)",
            len(bids),
            skipped_no_cnpj,
            skipped_zero_value,
        )

        if self.limit:
            remaining = max(0, self.limit - self._processed_bids)
            bids = bids[:remaining]
        self._processed_bids += len(bids)
        return bids

    def load(self, bids: list[dict[str, Any]]) -> None:
        """Load Bid nodes and LICITOU relationships into Neo4j."""
        if not bids:
            logger.warning("No bids to load")
            return

        loader = Neo4jBatchLoader(self.driver)

        # Load Bid nodes (MERGE on bid_id)
        bid_nodes = [
            {
                "bid_id": b["bid_id"],
                "description": b["description"],
                "modality": b["modality"],
                "amount": b["amount"],
                "date": b["date"],
                "status": b["status"],
                "agency_name": b["agency_name"],
                "municipality": b["municipality"],
                "state": b["state"],
                "esfera": b["esfera"],
                "processo": b["processo"],
                "srp": b["srp"],
                "source": b["source"],
                "coverage_start": b["coverage_start"],
                "coverage_end": b["coverage_end"],
                "coverage_complete": b["coverage_complete"],
            }
            for b in bids
        ]
        count = loader.load_nodes("Bid", bid_nodes, key_field="bid_id")
        logger.info("Loaded %d Bid nodes", count)
        del bid_nodes

        # Ensure Company nodes exist for agencies
        agencies = deduplicate_rows(
            [
                {"cnpj": b["agency_cnpj"], "razao_social": b["agency_name"]}
                for b in bids
            ],
            ["cnpj"],
        )
        count = loader.load_nodes("Company", agencies, key_field="cnpj")
        logger.info("Merged %d Company (agency) nodes", count)
        del agencies

        # LICITOU: Company (agency) -> Bid
        rels = [
            {"source_key": b["agency_cnpj"], "target_key": b["bid_id"]}
            for b in bids
        ]
        count = loader.load_relationships(
            rel_type="LICITOU",
            rows=rels,
            source_label="Company",
            source_key="cnpj",
            target_label="Bid",
            target_key="bid_id",
        )
        logger.info("Created %d LICITOU relationships", count)
