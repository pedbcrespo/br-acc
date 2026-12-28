from __future__ import annotations

import hashlib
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
    format_cpf,
    normalize_name,
    parse_date,
    strip_document,
)

if TYPE_CHECKING:
    from neo4j import Driver

logger = logging.getLogger(__name__)

_CNPJ_FMT_RE = re.compile(r"\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}")
_CNPJ_RAW_RE = re.compile(r"\d{14}")
_RELATION_BATCH_SIZE = 2_000

_INPUT_COLUMNS: dict[str, frozenset[str]] = {
    "inquiries": frozenset({
        "inquiry_id", "id", "inquiry_code", "codigo", "name", "titulo", "nome",
        "kind", "tipo", "status", "situacao", "subject", "objeto", "source_url",
        "url", "source_system", "extraction_method", "date_start", "data_inicio",
        "date_end", "data_fim",
    }),
    "requirements": frozenset({
        "inquiry_id", "requirement_id", "id", "codigo", "type", "tipo", "text",
        "texto", "ementa", "status", "situacao", "source_url", "url", "source_system",
        "extraction_method", "date", "data", "author_name", "autor", "author_cpf",
        "cpf_autor", "mentioned_cnpj", "cnpj",
    }),
    "sessions": frozenset({
        "inquiry_id", "session_id", "id", "date", "data", "topic", "assunto",
        "source_url", "url", "source_system", "extraction_method",
    }),
}


def _stable_id(*parts: str, length: int = 20) -> str:
    raw = "|".join(parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:length]


def _extract_cnpjs(text: str) -> list[str]:
    formatted = _CNPJ_FMT_RE.findall(text)
    raw = _CNPJ_RAW_RE.findall(text)
    seen: set[str] = set()
    out: list[str] = []

    for match in (*formatted, *raw):
        digits = strip_document(match)
        if len(digits) == 14 and digits not in seen:
            seen.add(digits)
            out.append(format_cnpj(match))
    return out


class CamaraInquiriesPipeline(Pipeline):
    """ETL pipeline for Câmara CPI/CPMI inquiry metadata and requirements."""

    name = "camara_inquiries"
    source_id = "camara_inquiries"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)

    def extract(self) -> list[tuple[str, Path]]:
        """Return CSV paths in dependency order; file contents stay lazy."""
        src_dir = Path(self.data_dir) / "camara_inquiries"
        return [
            (kind, src_dir / filename)
            for kind, filename in (
                ("inquiries", "inquiries.csv"),
                ("requirements", "requirements.csv"),
                ("sessions", "sessions.csv"),
            )
            if (src_dir / filename).is_file()
        ]

    def iter_extract(self) -> Iterator[tuple[str, pd.DataFrame]]:
        """Stream each source file in order, selecting only fields in use."""
        inputs = self.extract()
        if not inputs or inputs[0][0] != "inquiries":
            logger.warning("[camara_inquiries] inquiries.csv missing; skipping this source")
            return

        for kind, path in inputs:
            options: dict[str, Any] = {
                "dtype": str,
                "keep_default_na": False,
                "chunksize": self.chunk_size,
                "usecols": lambda column, names=_INPUT_COLUMNS[kind]: column in names,
            }
            if self.limit is not None:
                options["nrows"] = self.limit

            try:
                reader = pd.read_csv(path, **options)
            except pd.errors.EmptyDataError:
                logger.info("[camara_inquiries] empty file (treated as no data): %s", path.name)
                continue

            logger.info("[camara_inquiries] streaming %s", path.name)
            try:
                while True:
                    try:
                        yield kind, next(reader)
                    except StopIteration:
                        break
            except pd.errors.EmptyDataError:
                logger.info("[camara_inquiries] empty file (treated as no data): %s", path.name)
            finally:
                reader.close()

    @staticmethod
    def _get(
        row: tuple[Any, ...],
        column_indexes: dict[str, int],
        *keys: str,
    ) -> str:
        for key in keys:
            index = column_indexes.get(key)
            if index is not None:
                value = str(row[index]).strip()
                if value:
                    return value
        return ""

    def transform(self, data: tuple[str, pd.DataFrame]) -> dict[str, list[dict[str, Any]]]:
        """Transform one bounded input chunk according to its dataset type."""
        kind, frame = data
        self.rows_in += len(frame)
        if kind == "inquiries":
            return {"inquiries": self._transform_inquiries(frame)}
        if kind == "requirements":
            return self._transform_requirements(frame)
        if kind == "sessions":
            return self._transform_sessions(frame)
        raise ValueError(f"Unknown Câmara inquiries input kind: {kind}")

    def _transform_inquiries(self, frame: pd.DataFrame) -> list[dict[str, Any]]:
        indexes = {str(name): index for index, name in enumerate(frame.columns)}
        rows: list[dict[str, Any]] = []
        for row in frame.itertuples(index=False, name=None):
            inquiry_id = self._get(row, indexes, "inquiry_id", "id")
            code = self._get(row, indexes, "inquiry_code", "codigo")
            name = self._get(row, indexes, "name", "titulo", "nome")
            if not name:
                continue
            if not inquiry_id:
                inquiry_id = _stable_id(code, name)

            kind = self._get(row, indexes, "kind", "tipo").upper()
            if not kind:
                kind = "CPMI" if "CPMI" in name.upper() else "CPI"
            rows.append({
                "inquiry_id": inquiry_id,
                "code": code,
                "name": name,
                "kind": kind,
                "house": "camara",
                "status": self._get(row, indexes, "status", "situacao"),
                "subject": self._get(row, indexes, "subject", "objeto"),
                "date_start": parse_date(self._get(row, indexes, "date_start", "data_inicio")),
                "date_end": parse_date(self._get(row, indexes, "date_end", "data_fim")),
                "source_url": self._get(row, indexes, "source_url", "url"),
                "source": "camara_inquiries",
                "source_system": self._get(row, indexes, "source_system"),
                "extraction_method": self._get(row, indexes, "extraction_method"),
            })
        return deduplicate_rows(rows, ["inquiry_id"])

    def _transform_requirements(self, frame: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
        indexes = {str(name): index for index, name in enumerate(frame.columns)}
        requirements: list[dict[str, Any]] = []
        inquiry_rels: list[dict[str, Any]] = []
        author_cpf_rels: list[dict[str, Any]] = []
        author_name_rels: list[dict[str, Any]] = []
        mentions: list[dict[str, Any]] = []

        for row in frame.itertuples(index=False, name=None):
            inquiry_id = self._get(row, indexes, "inquiry_id")
            if not inquiry_id:
                continue

            requirement_id = self._get(row, indexes, "requirement_id", "id", "codigo")
            req_type = self._get(row, indexes, "type", "tipo")
            text = self._get(row, indexes, "text", "texto", "ementa")
            source_url = self._get(row, indexes, "source_url", "url")
            if not requirement_id:
                requirement_id = _stable_id(inquiry_id, req_type, text[:200])

            requirements.append({
                "requirement_id": requirement_id,
                "type": req_type,
                "date": parse_date(self._get(row, indexes, "date", "data")),
                "text": text,
                "status": self._get(row, indexes, "status", "situacao"),
                "source_url": source_url,
                "source": "camara_inquiries",
                "source_system": self._get(row, indexes, "source_system"),
                "extraction_method": self._get(row, indexes, "extraction_method"),
            })
            inquiry_rels.append({"source_key": inquiry_id, "target_key": requirement_id})

            author_name = normalize_name(self._get(row, indexes, "author_name", "autor"))
            author_digits = strip_document(self._get(row, indexes, "author_cpf", "cpf_autor"))
            if len(author_digits) == 11:
                author_cpf_rels.append({
                    "source_key": format_cpf(author_digits),
                    "target_key": requirement_id,
                })
            elif author_name:
                author_name_rels.append({
                    "person_name": author_name,
                    "target_key": requirement_id,
                })

            explicit_cnpj = strip_document(
                self._get(row, indexes, "mentioned_cnpj", "cnpj")
            )
            if len(explicit_cnpj) == 14:
                mentions.append({
                    "cnpj": format_cnpj(explicit_cnpj),
                    "target_key": requirement_id,
                    "method": "cnpj_explicit",
                    "confidence": 1.0,
                    "source_ref": source_url or requirement_id,
                    "run_id": self.run_id,
                })

            for cnpj in _extract_cnpjs(text):
                mentions.append({
                    "cnpj": cnpj,
                    "target_key": requirement_id,
                    "method": "text_cnpj_extract",
                    "confidence": 0.8,
                    "source_ref": source_url or requirement_id,
                    "run_id": self.run_id,
                })

        return {
            "requirements": deduplicate_rows(requirements, ["requirement_id"]),
            "inquiry_requirement_rels": deduplicate_rows(
                inquiry_rels, ["source_key", "target_key"]
            ),
            "requirement_author_cpf_rels": deduplicate_rows(
                author_cpf_rels, ["source_key", "target_key"]
            ),
            "requirement_author_name_rels": deduplicate_rows(
                author_name_rels, ["person_name", "target_key"]
            ),
            "requirement_company_mentions": deduplicate_rows(
                mentions, ["cnpj", "target_key", "method"]
            ),
        }

    def _transform_sessions(self, frame: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
        indexes = {str(name): index for index, name in enumerate(frame.columns)}
        sessions: list[dict[str, Any]] = []
        rels: list[dict[str, Any]] = []
        for row in frame.itertuples(index=False, name=None):
            inquiry_id = self._get(row, indexes, "inquiry_id")
            if not inquiry_id:
                continue

            date = parse_date(self._get(row, indexes, "date", "data"))
            topic = self._get(row, indexes, "topic", "assunto")
            session_id = self._get(row, indexes, "session_id", "id")
            if not session_id:
                session_id = _stable_id(inquiry_id, date, topic[:200])

            sessions.append({
                "session_id": session_id,
                "date": date,
                "topic": topic,
                "source_url": self._get(row, indexes, "source_url", "url"),
                "source": "camara_inquiries",
                "source_system": self._get(row, indexes, "source_system"),
                "extraction_method": self._get(row, indexes, "extraction_method"),
            })
            rels.append({"source_key": inquiry_id, "target_key": session_id})

        return {
            "sessions": deduplicate_rows(sessions, ["session_id"]),
            "inquiry_session_rels": deduplicate_rows(rels, ["source_key", "target_key"]),
        }

    def load(self, data: dict[str, list[dict[str, Any]]]) -> None:
        """Load one transformed chunk; inquiries are streamed before dependents."""
        loader = Neo4jBatchLoader(self.driver)
        inquiries = data.get("inquiries", [])
        requirements = data.get("requirements", [])
        sessions = data.get("sessions", [])
        inquiry_requirement_rels = data.get("inquiry_requirement_rels", [])
        inquiry_session_rels = data.get("inquiry_session_rels", [])
        requirement_author_cpf_rels = data.get("requirement_author_cpf_rels", [])
        requirement_author_name_rels = data.get("requirement_author_name_rels", [])
        requirement_company_mentions = data.get("requirement_company_mentions", [])

        if inquiries:
            self.rows_loaded += loader.load_nodes("Inquiry", inquiries, key_field="inquiry_id")
        if requirements:
            self.rows_loaded += loader.load_nodes(
                "InquiryRequirement", requirements, key_field="requirement_id"
            )
        if sessions:
            self.rows_loaded += loader.load_nodes(
                "InquirySession", sessions, key_field="session_id"
            )

        if inquiry_requirement_rels:
            self.rows_loaded += loader.load_relationships(
                "TEM_REQUERIMENTO",
                inquiry_requirement_rels,
                "Inquiry",
                "inquiry_id",
                "InquiryRequirement",
                "requirement_id",
            )
        if inquiry_session_rels:
            self.rows_loaded += loader.load_relationships(
                "REALIZOU_SESSAO",
                inquiry_session_rels,
                "Inquiry",
                "inquiry_id",
                "InquirySession",
                "session_id",
            )
        if requirement_author_cpf_rels:
            self.rows_loaded += loader.load_relationships(
                "PROPOS_REQUERIMENTO",
                requirement_author_cpf_rels,
                "Person",
                "cpf",
                "InquiryRequirement",
                "requirement_id",
            )
        if requirement_author_name_rels:
            query = (
                "UNWIND $rows AS row "
                "MATCH (p:Person) WHERE p.name = row.person_name "
                "MATCH (r:InquiryRequirement {requirement_id: row.target_key}) "
                "MERGE (p)-[:PROPOS_REQUERIMENTO]->(r)"
            )
            self.rows_loaded += loader.run_query_with_retry(
                query,
                requirement_author_name_rels,
                batch_size=_RELATION_BATCH_SIZE,
            )

        if requirement_company_mentions:
            company_names = dict.fromkeys(row["cnpj"] for row in requirement_company_mentions)
            companies = [{"cnpj": cnpj, "razao_social": cnpj} for cnpj in company_names]
            self.rows_loaded += loader.load_nodes("Company", companies, key_field="cnpj")
            query = (
                "UNWIND $rows AS row "
                "MATCH (c:Company {cnpj: row.cnpj}) "
                "MATCH (r:InquiryRequirement {requirement_id: row.target_key}) "
                "MERGE (c)-[m:MENCIONADA_EM]->(r) "
                "SET m.method = row.method, "
                "m.confidence = row.confidence, "
                "m.source_ref = row.source_ref, "
                "m.run_id = row.run_id"
            )
            self.rows_loaded += loader.run_query_with_retry(
                query,
                requirement_company_mentions,
                batch_size=_RELATION_BATCH_SIZE,
            )
