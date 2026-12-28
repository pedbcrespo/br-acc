from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from bracc_etl.base import Pipeline
from bracc_etl.loader import Neo4jBatchLoader
from bracc_etl.transforms import (
    deduplicate_rows,
    format_cnpj,
    parse_date,
    strip_document,
)

if TYPE_CHECKING:
    from neo4j import Driver

logger = logging.getLogger(__name__)

_CNPJ_COMBINED_RE = re.compile(r"\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}|\d{14}")


def _stable_id(*parts: str, length: int = 24) -> str:
    raw = "|".join(parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:length]


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_cnpjs_with_spans(text: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    seen: set[str] = set()

    for match in _CNPJ_COMBINED_RE.finditer(text):
        raw = match.group(0)
        digits = strip_document(raw)
        if len(digits) != 14 or digits in seen:
            continue
        seen.add(digits)
        cnpj = format_cnpj(digits)
        span = f"{match.start()}:{match.end()}"
        out.append((cnpj, span))

    return out


class QueridoDiarioPipeline(Pipeline):
    """ETL pipeline for municipal gazette acts from Querido Diário."""

    name = "querido_diario"
    source_id = "querido_diario"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)
        self.run_id = f"{self.name}_{pd.Timestamp.utcnow().strftime('%Y%m%d%H%M%S')}"

    def _iter_json_array(self, json_path: Path) -> Iterator[dict[str, Any]]:
        """Yield objects from a top-level acts list without loading the file whole."""
        decoder = json.JSONDecoder()
        buffer = ""
        eof = False
        with json_path.open(encoding="utf-8") as source:
            while not buffer.strip() and not eof:
                buffer = source.read(64 * 1024)
                eof = not buffer
            buffer = buffer.lstrip()
            if buffer.startswith("["):
                buffer = buffer[1:]
            elif buffer.startswith("{"):
                match = re.search(r'"acts"\s*:\s*\[', buffer)
                while match is None and not eof:
                    more = source.read(64 * 1024)
                    eof = not more
                    buffer += more
                    match = re.search(r'"acts"\s*:\s*\[', buffer)
                if match is None:
                    raise ValueError(f"No acts array found in {json_path}")
                buffer = buffer[match.end():]
            else:
                raise ValueError(f"Unexpected JSON format in {json_path}")

            while True:
                buffer = buffer.lstrip()
                if buffer.startswith(","):
                    buffer = buffer[1:].lstrip()
                if buffer.startswith("]"):
                    return
                try:
                    item, end = decoder.raw_decode(buffer)
                except json.JSONDecodeError:
                    more = source.read(64 * 1024)
                    eof = not more
                    buffer += more
                    if eof:
                        raise
                    continue
                if isinstance(item, dict):
                    yield item
                buffer = buffer[end:]

    def iter_extract(self) -> Iterator[list[dict[str, str]]]:
        """Read CSV, JSONL, and JSON sources incrementally in bounded batches."""
        src_dir = Path(self.data_dir) / "querido_diario"
        if not src_dir.exists():
            logger.warning("[querido_diario] data dir not found: %s", src_dir)
            return

        batch: list[dict[str, str]] = []
        total = 0

        def add_record(row: dict[str, Any]) -> list[dict[str, str]] | None:
            nonlocal total, batch
            if self.limit and total >= self.limit:
                return None
            batch.append({str(key): str(value) for key, value in row.items()})
            total += 1
            if len(batch) >= self.chunk_size:
                ready = batch
                batch = []
                return ready
            return None

        csv_path = src_dir / "acts.csv"
        if csv_path.exists():
            for chunk in pd.read_csv(
                csv_path, dtype=str, keep_default_na=False, chunksize=self.chunk_size,
            ):
                for row in chunk.to_dict("records"):
                    ready = add_record(row)
                    if ready:
                        yield ready
                    if self.limit and total >= self.limit:
                        break
                if self.limit and total >= self.limit:
                    break

        jsonl_path = src_dir / "acts.jsonl"
        if jsonl_path.exists() and (not self.limit or total < self.limit):
            with jsonl_path.open(encoding="utf-8") as source:
                for line in source:
                    if self.limit and total >= self.limit:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(payload, dict):
                        ready = add_record(payload)
                        if ready:
                            yield ready

        json_path = src_dir / "acts.json"
        if json_path.exists() and (not self.limit or total < self.limit):
            try:
                for payload in self._iter_json_array(json_path):
                    if self.limit and total >= self.limit:
                        break
                    ready = add_record(payload)
                    if ready:
                        yield ready
            except (OSError, json.JSONDecodeError, ValueError) as exc:
                logger.warning("[querido_diario] Failed to parse %s: %s", json_path.name, exc)

        if batch:
            yield batch
        logger.info("[querido_diario] extracted %d records", total)

    def extract(self) -> list[dict[str, str]]:
        """Compatibility extraction for callers requesting all records."""
        return [record for batch in self.iter_extract() for record in batch]

    def transform(self, raw_acts: list[dict[str, str]]) -> dict[str, list[dict[str, Any]]]:
        if not raw_acts:
            return {"acts": [], "company_mentions": []}

        acts: list[dict[str, Any]] = []
        mentions: list[dict[str, Any]] = []

        for row in raw_acts:
            city = str(row.get("municipality_name") or row.get("municipio") or "").strip()
            city_code = str(row.get("municipality_code") or row.get("cod_ibge") or "").strip()
            uf = str(row.get("uf") or row.get("estado") or "").strip()
            published_at = parse_date(
                str(row.get("date") or row.get("published_at") or row.get("data") or ""),
            )
            title = str(row.get("title") or row.get("titulo") or "").strip()
            text = str(row.get("text") or row.get("conteudo") or "").strip()
            source_url = str(row.get("source_url") or row.get("url") or "").strip()
            edition = str(row.get("edition") or row.get("edicao") or "").strip()
            txt_url = str(row.get("txt_url") or "").strip()
            text_status_raw = str(row.get("text_status") or "").strip().lower()

            if not text and not title:
                continue

            if text_status_raw in {"available", "missing", "forbidden"}:
                text_status = text_status_raw
            elif text:
                text_status = "available"
            elif txt_url.startswith("s3://"):
                text_status = "forbidden"
            else:
                text_status = "missing"

            act_id = str(row.get("act_id", "")).strip()
            if not act_id:
                act_id = _stable_id(city_code, published_at, title[:180], source_url)

            acts.append({
                "municipal_gazette_act_id": act_id,
                "municipality_name": city,
                "municipality_code": city_code,
                "uf": uf,
                "published_at": published_at,
                "title": title,
                "text_hash": _sha256_text(text),
                "text_status": text_status,
                "txt_url": txt_url,
                "edition": edition,
                "source_url": source_url,
                "source": "querido_diario",
            })

            if text_status == "available":
                mention_text = f"{title}\n{text}"
                for cnpj, span in _extract_cnpjs_with_spans(mention_text):
                    mentions.append({
                        "cnpj": cnpj,
                        "target_key": act_id,
                        "method": "text_cnpj_extract",
                        "confidence": 0.75,
                        "source_ref": source_url or act_id,
                        "extract_span": span,
                        "run_id": self.run_id,
                    })
    
        return {
            "acts": deduplicate_rows(acts, ["municipal_gazette_act_id"]),
            "company_mentions": deduplicate_rows(
                mentions,
                ["cnpj", "target_key", "method", "extract_span"],
            ),
        }

    def load(self, data: dict[str, list[dict[str, Any]]]) -> None:
        loader = Neo4jBatchLoader(self.driver)

        if data.get("acts"):
            loader.load_nodes(
                "MunicipalGazetteAct",
                data["acts"],
                key_field="municipal_gazette_act_id",
            )

        if data.get("company_mentions"):
            companies = deduplicate_rows(
                [
                    {
                        "cnpj": row["cnpj"],
                        "razao_social": row["cnpj"],
                    }
                    for row in data["company_mentions"]
                ],
                ["cnpj"],
            )
            loader.load_nodes("Company", companies, key_field="cnpj")

            query = (
                "UNWIND $rows AS row "
                "MATCH (c:Company {cnpj: row.cnpj}) "
                "MATCH (a:MunicipalGazetteAct {municipal_gazette_act_id: row.target_key}) "
                "MERGE (c)-[m:MENCIONADA_EM]->(a) "
                "SET m.method = row.method, "
                "m.confidence = row.confidence, "
                "m.source_ref = row.source_ref, "
                "m.extract_span = row.extract_span, "
                "m.run_id = row.run_id"
            )
            loader.run_query_with_retry(query, data["company_mentions"])
