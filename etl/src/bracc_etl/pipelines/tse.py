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
    format_cnpj,
    format_cpf,
    normalize_name,
    strip_document,
)

logger = logging.getLogger(__name__)

# TSE 2024 masks ALL candidate CPFs as "-4". After strip_document → "4",
# format_cpf → "4" — every candidate MERGEs into one ghost node.
# We use SQ_CANDIDATO (unique sequential ID per candidate per election) instead.
_MASKED_CPF_SENTINEL = "-4"


class TSEPipeline(Pipeline):
    """Electoral data pipeline — candidates and campaign donations."""

    name = "tse"
    source_id = "tribunal_superior_eleitoral"

    def __init__(
        self,
        driver: Driver,
        data_dir: str = "./data",
        limit: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(driver, data_dir, limit=limit, **kwargs)
        self._seen_candidates: set[str] = set()
        self._seen_elections: set[tuple[Any, ...]] = set()
        self._sq_to_cpf: dict[str, str] = {}

    def iter_extract(self) -> Iterator[tuple[str, pd.DataFrame]]:
        """Yield candidates before donations, each source in bounded chunks."""
        self._seen_candidates.clear()
        self._seen_elections.clear()
        self._sq_to_cpf.clear()
        tse_dir = Path(self.data_dir) / "tse"
        if not tse_dir.exists():
            logger.warning("[%s] Data directory not found: %s", self.name, tse_dir)
            return
        candidatos_path = tse_dir / "candidatos.csv"
        doacoes_path = tse_dir / "doacoes.csv"
        if not candidatos_path.exists() or not doacoes_path.exists():
            logger.warning("[%s] Required CSV files not found in %s", self.name, tse_dir)
            return

        sources = (
            ("raw_candidatos", candidatos_path, {
                "sq_candidato", "cpf", "nome", "ano", "cargo", "uf", "municipio", "partido",
            }),
            ("raw_doacoes", doacoes_path, {
                "sq_candidato", "cpf_cnpj_doador", "nome_doador", "valor", "ano",
            }),
        )
        for key, path, columns in sources:
            remaining = self.limit if self.limit else None
            for chunk in pd.read_csv(
                path,
                encoding="latin-1",
                dtype=str,
                keep_default_na=False,
                chunksize=self.chunk_size,
                usecols=lambda column: column in columns,
            ):
                if remaining is not None:
                    if remaining <= 0:
                        break
                    chunk = chunk.head(remaining)
                    remaining -= len(chunk)
                if not chunk.empty:
                    yield key, chunk

    def extract(self) -> dict[str, pd.DataFrame]:
        """Compatibility extraction for callers requesting complete frames."""
        collected: dict[str, list[pd.DataFrame]] = {}
        for key, chunk in self.iter_extract():
            collected.setdefault(key, []).append(chunk)
        return {
            key: pd.concat(chunks, ignore_index=True)
            for key, chunks in collected.items()
        }

    def transform_chunk(
        self, data: tuple[str, pd.DataFrame]
    ) -> dict[str, list[dict[str, Any]]]:
        key, frame = data
        if key == "raw_candidatos":
            result = self._transform_candidates({"raw_candidatos": frame})
            result["donations"] = []
            candidates = result["candidates"]
            result["candidates"] = [
                candidate for candidate in candidates
                if candidate["sq_candidato"] not in self._seen_candidates
            ]
            self._seen_candidates.update(
                candidate["sq_candidato"] for candidate in result["candidates"]
            )
            elections: list[dict[str, Any]] = []
            for election in result["elections"]:
                election_key = (
                    election["year"], election["cargo"], election["uf"],
                    election["municipio"], election["candidate_sq"],
                )
                if election_key not in self._seen_elections:
                    self._seen_elections.add(election_key)
                    elections.append(election)
            result["elections"] = elections
            return result
        result = self._transform_donations({"raw_doacoes": frame})
        result.update({"candidates": [], "elections": []})
        return result

    def transform(self, data: dict[str, pd.DataFrame]) -> dict[str, list[dict[str, Any]]]:
        dict_result: dict[str, list[dict[str, Any]]] = {}

        dict_result.update(self._transform_candidates(data))
        dict_result.update(self._transform_donations(data))

        return dict_result

    def _transform_candidates(self, data: dict[str, pd.DataFrame]) -> dict[str, list[dict[str, Any]]]:
        candidates: list[dict[str, Any]] = []
        elections: list[dict[str, Any]] = []
        dict_result: dict[str, list[dict[str, Any]]] = {}

        raw_candidates = data.get("raw_candidatos", pd.DataFrame())
        indexes = {name: idx for idx, name in enumerate(raw_candidates.columns)}

        def candidate_value(row: tuple[Any, ...], column: str) -> str:
            index = indexes.get(column)
            return str(row[index]) if index is not None else ""

        for row in raw_candidates.itertuples(index=False, name=None):
            sq = candidate_value(row, "sq_candidato").strip()
            raw_cpf = candidate_value(row, "cpf").strip()
            name = normalize_name(candidate_value(row, "nome"))
            ano = int(candidate_value(row, "ano"))
            cargo = normalize_name(candidate_value(row, "cargo"))
            uf = candidate_value(row, "uf").strip().upper()
            municipio = normalize_name(candidate_value(row, "municipio"))
            partido = candidate_value(row, "partido").strip().upper()

            # Only store CPF if it's a real value (not the TSE "-4" mask)
            cpf = None
            if raw_cpf != _MASKED_CPF_SENTINEL:
                cpf = format_cpf(strip_document(raw_cpf))

            candidate: dict[str, Any] = {
                "sq_candidato": sq,
                "name": name,
                "partido": partido,
                "uf": uf,
            }
            if cpf:
                candidate["cpf"] = cpf

            candidates.append(candidate)
            elections.append({
                "year": ano,
                "cargo": cargo,
                "uf": uf,
                "municipio": municipio,
                "candidate_sq": sq,
            })
        dict_result = {
            "candidates": deduplicate_rows(candidates, ["sq_candidato"]),
            "elections": deduplicate_rows(elections, ["year", "cargo", "uf", "municipio", "candidate_sq"]),
        }
        return dict_result

    def _transform_donations(self, data: dict[str, pd.DataFrame]) -> dict[str, list[dict[str, Any]]]:
        donations: list[dict[str, Any]] = []
        dict_result: dict[str, list[dict[str, Any]]] = {}

        raw_donations = data.get("raw_doacoes", pd.DataFrame())
        indexes = {name: idx for idx, name in enumerate(raw_donations.columns)}

        def donation_value(row: tuple[Any, ...], column: str) -> str:
            index = indexes.get(column)
            return str(row[index]) if index is not None else ""

        for row in raw_donations.itertuples(index=False, name=None):
            candidate_sq = donation_value(row, "sq_candidato").strip()
            donor_doc = strip_document(donation_value(row, "cpf_cnpj_doador"))
            donor_name = normalize_name(donation_value(row, "nome_doador"))
            valor = float(donation_value(row, "valor").replace(",", "."))
            ano = int(donation_value(row, "ano"))

            is_company = len(donor_doc) == 14
            donor_doc_fmt = format_cnpj(donor_doc)
            if not is_company:
                donor_doc_fmt = format_cpf(donor_doc)

            donations.append({
                "candidate_sq": candidate_sq,
                "donor_doc": donor_doc_fmt,
                "donor_name": donor_name,
                "donor_is_company": is_company,
                "valor": valor,
                "year": ano,
            })

        dict_result = {"donations": donations}
        return dict_result

    def load(self, data: dict[str, list[dict[str, Any]]]) -> None:
        loader = Neo4jBatchLoader(self.driver)
        for candidate in data.get("candidates", []):
            if candidate.get("cpf"):
                self._sq_to_cpf[candidate["sq_candidato"]] = candidate["cpf"]

        # Split candidates: CPF-keyed (dedup by CPF) vs sq_candidato-only
        cpf_candidates = [c for c in data["candidates"] if c.get("cpf")]
        nocpf_candidates = [c for c in data["candidates"] if not c.get("cpf")]

        # Merge by CPF, also store sq_candidato as a list for cross-referencing
        if cpf_candidates:
            cpf_deduped = deduplicate_rows(cpf_candidates, ["cpf"])
            loader.load_nodes("Person", cpf_deduped, key_field="cpf")

        # For candidates without CPF, merge by sq_candidato
        if nocpf_candidates:
            loader.load_nodes("Person", nocpf_candidates, key_field="sq_candidato")

        # Build sq_candidato→cpf lookup for linking
        sq_to_cpf = self._sq_to_cpf

        # Map sq_candidato to Person node via Cypher SET for CANDIDATO_EM linking
        sq_cpf_rows = [{"sq": sq, "cpf": cpf} for sq, cpf in sq_to_cpf.items()]
        if sq_cpf_rows:
            loader.run_query(
                "UNWIND $rows AS row "
                "MATCH (p:Person {cpf: row.cpf}) "
                "SET p.sq_candidato = row.sq",
                sq_cpf_rows,
            )

        # Election nodes
        election_nodes = deduplicate_rows(
            [
                {"year": e["year"], "cargo": e["cargo"], "uf": e["uf"], "municipio": e["municipio"]}
                for e in data["elections"]
            ],
            ["year", "cargo", "uf", "municipio"],
        )
        if election_nodes:
            loader.run_query(
                "UNWIND $rows AS row "
                "MERGE (e:Election {year: row.year, cargo: row.cargo, "
                "uf: row.uf, municipio: row.municipio})",
                election_nodes,
            )

        # CANDIDATO_EM relationships — find person by CPF first, fallback to sq_candidato
        candidato_rels = []
        for e in data["elections"]:
            rel: dict[str, Any] = {
                "target_year": e["year"],
                "target_cargo": e["cargo"],
                "target_uf": e["uf"],
                "target_municipio": e["municipio"],
            }
            cpf = sq_to_cpf.get(e["candidate_sq"])
            if cpf:
                rel["cpf"] = cpf
                rel["sq"] = ""
            else:
                rel["cpf"] = ""
                rel["sq"] = e["candidate_sq"]
            candidato_rels.append(rel)

        if candidato_rels:
            loader.run_query(
                "UNWIND $rows AS row "
                "OPTIONAL MATCH (p1:Person {cpf: row.cpf}) WHERE row.cpf <> '' "
                "OPTIONAL MATCH (p2:Person {sq_candidato: row.sq}) WHERE row.sq <> '' "
                "WITH coalesce(p1, p2) AS p, row "
                "WHERE p IS NOT NULL "
                "MATCH (e:Election {year: row.target_year, cargo: row.target_cargo, "
                "uf: row.target_uf, municipio: row.target_municipio}) "
                "MERGE (p)-[:CANDIDATO_EM]->(e)",
                candidato_rels,
            )

        # Donor nodes and DOOU relationships
        person_donors = [
            {"cpf": d["donor_doc"], "name": d["donor_name"]}
            for d in data["donations"]
            if not d["donor_is_company"]
        ]
        company_donors = [
            {"cnpj": d["donor_doc"], "name": d["donor_name"], "razao_social": d["donor_name"]}
            for d in data["donations"]
            if d["donor_is_company"]
        ]

        if person_donors:
            loader.load_nodes("Person", deduplicate_rows(person_donors, ["cpf"]), key_field="cpf")
        if company_donors:
            loader.load_nodes(
                "Company", deduplicate_rows(company_donors, ["cnpj"]), key_field="cnpj"
            )

        # DOOU from Person donors → candidate
        person_donation_rels = []
        for d in data["donations"]:
            if d["donor_is_company"]:
                continue
            target_cpf = sq_to_cpf.get(d["candidate_sq"], "")
            person_donation_rels.append({
                "source_key": d["donor_doc"],
                "target_cpf": target_cpf,
                "target_sq": d["candidate_sq"] if not target_cpf else "",
                "valor": d["valor"],
                "year": d["year"],
            })
        if person_donation_rels:
            loader.run_query(
                "UNWIND $rows AS row "
                "MATCH (d:Person {cpf: row.source_key}) "
                "OPTIONAL MATCH (c1:Person {cpf: row.target_cpf}) WHERE row.target_cpf <> '' "
                "OPTIONAL MATCH (c2:Person {sq_candidato: row.target_sq}) "
                "WHERE row.target_sq <> '' "
                "WITH d, coalesce(c1, c2) AS c, row "
                "WHERE c IS NOT NULL "
                "MERGE (d)-[r:DOOU {year: row.year}]->(c) "
                "SET r.valor = row.valor",
                person_donation_rels,
            )

        # DOOU from Company donors → candidate
        company_donation_rels = []
        for d in data["donations"]:
            if not d["donor_is_company"]:
                continue
            target_cpf = sq_to_cpf.get(d["candidate_sq"], "")
            company_donation_rels.append({
                "source_key": d["donor_doc"],
                "target_cpf": target_cpf,
                "target_sq": d["candidate_sq"] if not target_cpf else "",
                "valor": d["valor"],
                "year": d["year"],
            })
        if company_donation_rels:
            loader.run_query(
                "UNWIND $rows AS row "
                "MATCH (d:Company {cnpj: row.source_key}) "
                "OPTIONAL MATCH (c1:Person {cpf: row.target_cpf}) WHERE row.target_cpf <> '' "
                "OPTIONAL MATCH (c2:Person {sq_candidato: row.target_sq}) "
                "WHERE row.target_sq <> '' "
                "WITH d, coalesce(c1, c2) AS c, row "
                "WHERE c IS NOT NULL "
                "MERGE (d)-[r:DOOU {year: row.year}]->(c) "
                "SET r.valor = row.valor",
                company_donation_rels,
            )
