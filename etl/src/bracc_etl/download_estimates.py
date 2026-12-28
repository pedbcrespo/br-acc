"""Fixed, manually curated transfer-size estimates for ETL source planning.

Values describe an approximate full input download in decimal GB, generally
compressed where the source distributes archives. They are planning hints, not
capacity guarantees. Update the scope and evidence together when changing one.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DownloadEstimate:
    size_gb: float | None
    confidence: str
    scope: str
    reference: str | None = None


# Research notes from 2026-12-28. Several portals do not publish stable sizes;
# those entries are explicitly marked as manual low-confidence estimates.
DOWNLOAD_ESTIMATES: dict[str, DownloadEstimate] = {
    "cnpj": DownloadEstimate(
        8.0,
        "alta",
        "carga mensal nacional: Empresas, Estabelecimentos e Sócios compactados",
        "https://apipj.com.br/dados-abertos-cnpj",
    ),
    "tse": DownloadEstimate(
        0.5,
        "baixa",
        "candidaturas e receitas de uma eleição nacional, conforme downloader atual",
        "https://dadosabertos.tse.jus.br/pt_BR/about",
    ),
    "transparencia": DownloadEstimate(
        5.0,
        "baixa",
        "contratos, servidores e emendas em escopo histórico",
        "https://portaldatransparencia.gov.br/download-de-dados",
    ),
    "sanctions": DownloadEstimate(0.02, "baixa", "CEIS/CNEP nacional"),
    "pep_cgu": DownloadEstimate(0.03, "baixa", "cadastro nacional de PEP"),
    "bndes": DownloadEstimate(0.1, "baixa", "séries históricas de operações de crédito"),
    "pgfn": DownloadEstimate(1.0, "baixa", "arquivos nacionais de dívida ativa"),
    "ibama": DownloadEstimate(0.2, "baixa", "embargos e autos ambientais nacionais"),
    "comprasnet": DownloadEstimate(
        4.0,
        "baixa",
        "compras federais de 2019 até o ano corrente, vários arquivos anuais",
        "https://www.gov.br/compras/pt-br/cidadao/portal-de-dados-abertos/portal-de-dados-abertos",
    ),
    "tcu": DownloadEstimate(0.03, "baixa", "cadastros nacionais de sanções e contas"),
    "transferegov": DownloadEstimate(0.8, "baixa", "convênios e emendas em escopo histórico"),
    "rais": DownloadEstimate(
        3.0,
        "baixa",
        "microdados nacionais de estabelecimentos em escopo anual/histórico",
        "https://github.com/basedosdados/pipelines/blob/main/models/br_me_rais/README.md",
    ),
    "inep": DownloadEstimate(1.0, "baixa", "arquivos nacionais de indicadores educacionais"),
    "dou": DownloadEstimate(2.0, "baixa", "exportação histórica de publicações oficiais"),
    "datasus": DownloadEstimate(
        0.1,
        "média",
        "cadastro nacional CNES; referência publicada de aproximadamente 65 MB",
        "https://github.com/RodrigoAiosa/CNES_CadastroNacionalEstabelecimentosSaude",
    ),
    "icij": DownloadEstimate(0.2, "baixa", "datasets públicos de vazamentos e entidades"),
    "opensanctions": DownloadEstimate(2.0, "baixa", "snapshot completo de sanções e entidades"),
    "cvm": DownloadEstimate(0.5, "baixa", "processos e acusados da CVM"),
    "cvm_funds": DownloadEstimate(0.5, "baixa", "cadastro e dados de fundos de investimento"),
    "camara": DownloadEstimate(0.5, "baixa", "despesas e dados parlamentares históricos"),
    "camara_inquiries": DownloadEstimate(
        0.2, "baixa", "inquéritos, requerimentos e sessões disponíveis"
    ),
    "senado": DownloadEstimate(0.1, "baixa", "CEAPS anual desde 2008"),
    "ceaf": DownloadEstimate(0.01, "baixa", "cadastro de expulsões da administração federal"),
    "cepim": DownloadEstimate(0.01, "baixa", "cadastro de entidades impedidas"),
    "cpgf": DownloadEstimate(0.5, "baixa", "arquivos mensais recentes do cartão corporativo"),
    "leniency": DownloadEstimate(0.03, "baixa", "acordos de leniência publicados"),
    "ofac": DownloadEstimate(0.05, "baixa", "listas OFAC de sanções, entidades e aliases"),
    "holdings": DownloadEstimate(0.2, "baixa", "dados públicos de participações e holdings"),
    "viagens": DownloadEstimate(
        1.0,
        "baixa",
        "arquivos anuais de viagens e despesas federais",
        "https://portaldatransparencia.gov.br/download-de-dados/viagens",
    ),
    "siop": DownloadEstimate(0.5, "baixa", "execução orçamentária em arquivos por período"),
    "pncp": DownloadEstimate(2.0, "baixa", "contratações públicas por mês e modalidade"),
    "renuncias": DownloadEstimate(0.2, "baixa", "benefícios e renúncias fiscais anuais"),
    "siconfi": DownloadEstimate(0.5, "baixa", "declarações fiscais municipais e estaduais"),
    "tse_bens": DownloadEstimate(
        0.05,
        "média",
        "bens declarados por candidatos; referência pública agrega 31 MB em vários ciclos",
        (
            "https://github.com/codigo-publico-brasil/dado-publico-brasil/"
            "blob/main/docs/03-consultar/03-fontes-de-dados.md"
        ),
    ),
    "tse_filiados": DownloadEstimate(1.0, "baixa", "cadastro nacional de filiação partidária"),
    "bcb": DownloadEstimate(0.5, "baixa", "séries financeiras e arquivos históricos do BCB"),
    "stf": DownloadEstimate(0.5, "baixa", "processos e decisões obtidos via exportação"),
    "caged": DownloadEstimate(0.2, "baixa", "agregados nacionais de movimentações de emprego"),
    "eu_sanctions": DownloadEstimate(0.05, "baixa", "snapshot de sanções da União Europeia"),
    "un_sanctions": DownloadEstimate(0.02, "baixa", "snapshot de sanções das Nações Unidas"),
    "world_bank": DownloadEstimate(
        0.01, "baixa", "lista de empresas inabilitadas do Banco Mundial"
    ),
    "senado_cpis": DownloadEstimate(0.1, "baixa", "CPIs, requerimentos, sessões e documentos"),
    "mides": DownloadEstimate(1.0, "baixa", "tabelas históricas de compras e contratos"),
    "querido_diario": DownloadEstimate(
        1.0, "baixa", "coleção de diários oficiais disponível localmente"
    ),
    "datajud": DownloadEstimate(
        None, "desconhecida", "estimativa indisponível; acesso externo depende de credenciais"
    ),
    "tesouro_emendas": DownloadEstimate(0.5, "baixa", "emendas e execução orçamentária histórica"),
    "stj_dados_abertos": DownloadEstimate(
        1.0, "baixa", "exportações públicas de dados processuais"
    ),
}

