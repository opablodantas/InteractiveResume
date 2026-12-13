"""Carregamento, validação e consultas sobre o currículo (data/resume.yaml).

Este módulo não sabe nada de MCP nem de LLM: são funções puras, fáceis de
testar. O servidor MCP (server.py) só as expõe como ferramentas.
"""

from __future__ import annotations

import difflib
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, HttpUrl

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "resume.yaml"


# ---------------------------------------------------------------------------
# Modelos (validam o YAML: um erro de digitação quebra o teste, não a demo)
# ---------------------------------------------------------------------------
class Objetivo(BaseModel):
    cargo_principal: str
    cargos_alternativos: list[str] = []
    motivacao: str


class Localizacao(BaseModel):
    regiao: str
    presencial_preferido: list[str] = []
    aceita_mudanca: bool = False


class Disponibilidade(BaseModel):
    horario: str
    periodo_experiencia: str | None = None


class Idioma(BaseModel):
    idioma: str
    nivel: str


class Perfil(BaseModel):
    nome: str
    titulo: str
    resumo: str
    objetivo: Objetivo
    localizacao: Localizacao
    disponibilidade: Disponibilidade
    idiomas: list[Idioma]
    cnh: str | None = None
    contato: dict[str, HttpUrl | str] = {}
    interesses: list[str] = []


class Entrega(BaseModel):
    nome: str
    descricao: str
    url: HttpUrl | None = None
    status: str | None = None


class Experiencia(BaseModel):
    empresa: str
    local: str
    cargo_registro: str
    atuacao_real: str
    atual: bool = False
    resumo: str
    impacto: list[str] = []
    entregas: list[Entrega] = []
    tecnologias: list[str] = []


class Projeto(BaseModel):
    nome: str
    destaque: bool = False
    motivo_orgulho: str | None = None
    descricao: str
    impacto: list[str] = []
    tecnologias: list[str] = []
    url: HttpUrl | None = None


class Formacao(BaseModel):
    curso: str
    instituicao: str
    status: str


class GrupoHabilidade(BaseModel):
    categoria: str
    itens: list[str]


class Curriculo(BaseModel):
    perfil: Perfil
    experiencias: list[Experiencia]
    projetos: list[Projeto]
    formacao: list[Formacao]
    habilidades: list[GrupoHabilidade]
    fora_do_escopo: dict[str, str] = Field(default_factory=dict)


@lru_cache(maxsize=4)
def carregar_curriculo(path: str | None = None) -> Curriculo:
    caminho = Path(path or os.environ.get("RESUME_PATH") or DEFAULT_PATH)
    with caminho.open(encoding="utf-8") as f:
        return Curriculo.model_validate(yaml.safe_load(f))


# ---------------------------------------------------------------------------
# Normalização e catálogo de sinônimos
# ---------------------------------------------------------------------------
def normalizar(texto: str) -> str:
    """minúsculas, sem acentos, espaços simples."""
    sem_acento = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", sem_acento.lower()).strip()


def _contem(texto_norm: str, termo: str) -> bool:
    termo_norm = normalizar(termo)
    return re.search(rf"(?<![a-z0-9]){re.escape(termo_norm)}(?![a-z0-9])", texto_norm) is not None


# Habilidade canônica -> sinônimos que aparecem em vagas e no currículo.
SINONIMOS: dict[str, list[str]] = {
    "Python": ["python"],
    "LLMs": ["llm", "llms", "large language model", "modelos de linguagem", "ia generativa",
             "genai", "generative ai", "gpt", "claude"],
    "RAG": ["rag", "retrieval augmented", "retrieval-augmented", "busca vetorial", "vector search",
            "embeddings"],
    "Agentes de IA": ["agente", "agentes", "agent", "agents", "agentic", "agentico"],
    "MCP (Model Context Protocol)": ["mcp", "model context protocol"],
    "Tool calling": ["tool calling", "function calling", "tool use"],
    "Engenharia de prompt": ["prompt", "prompts", "prompt engineering", "engenharia de prompt"],
    "LangChain": ["langchain"],
    "Streamlit": ["streamlit"],
    "Pandas": ["pandas"],
    "Excel": ["excel", "planilha", "planilhas"],
    "APIs REST": ["api", "apis", "rest", "restful", "integracao", "integracoes"],
    "Análise de dados": ["analise de dados", "data analysis", "analytics", "analista de dados"],
    "Ciência de dados": ["ciencia de dados", "data science", "cientista de dados"],
    "Automação de processos": ["automacao", "automation", "rpa", "automatizar"],
}

# Termos comuns em vagas de dados/IA que NÃO têm evidência no currículo.
# Servem para o assistente apontar lacunas com honestidade.
TERMOS_DE_MERCADO: list[str] = [
    "SQL", "Power BI", "Tableau", "AWS", "Azure", "GCP", "Docker", "Kubernetes", "Spark",
    "Airflow", "dbt", "Databricks", "Snowflake", "PyTorch", "TensorFlow", "scikit-learn",
    "Machine Learning", "Deep Learning", "NLP", "MLOps", "Estatística", "Git", "Java",
    "JavaScript", "TypeScript", "FastAPI", "Django", "Fine-tuning", "Computer Vision",
]
SINONIMOS_MERCADO: dict[str, list[str]] = {
    "Machine Learning": ["machine learning", "aprendizado de maquina", "ml"],
    "Deep Learning": ["deep learning", "redes neurais", "aprendizado profundo"],
    "NLP": ["nlp", "pln", "processamento de linguagem natural"],
    "Estatística": ["estatistica", "statistics"],
    "Computer Vision": ["computer vision", "visao computacional"],
    "Fine-tuning": ["fine-tuning", "fine tuning", "finetuning"],
    "GCP": ["gcp", "google cloud"],
}

CARGOS_ALVO: dict[str, list[str]] = {
    "Engenheiro de IA": ["engenheiro de ia", "engenheira de ia", "ai engineer", "engenheiro de inteligencia artificial",
                         "llm engineer", "genai engineer"],
    "Cientista de Dados": ["cientista de dados", "data scientist"],
    "Analista de Dados": ["analista de dados", "data analyst"],
}


def _textos_com_evidencia(cv: Curriculo) -> list[tuple[str, str]]:
    """(origem, texto normalizado) de cada experiência e projeto."""
    fontes: list[tuple[str, str]] = []
    for exp in cv.experiencias:
        partes = [exp.resumo, exp.atuacao_real, *exp.impacto, *exp.tecnologias]
        partes += [f"{e.nome} {e.descricao}" for e in exp.entregas]
        fontes.append((f"Experiência: {exp.empresa}", normalizar(" ".join(partes))))
    for proj in cv.projetos:
        partes = [proj.descricao, *proj.impacto, *proj.tecnologias]
        fontes.append((f"Projeto: {proj.nome}", normalizar(" ".join(partes))))
    return fontes


def _evidencias(cv: Curriculo, aliases: list[str]) -> list[str]:
    return [origem for origem, texto in _textos_com_evidencia(cv) if any(_contem(texto, a) for a in aliases)]


# ---------------------------------------------------------------------------
# Consultas (cada uma vira uma ferramenta MCP)
# ---------------------------------------------------------------------------
def obter_perfil(cv: Curriculo) -> dict[str, Any]:
    return cv.perfil.model_dump(mode="json")


def listar_experiencias(cv: Curriculo) -> list[dict[str, Any]]:
    return [e.model_dump(mode="json", exclude_none=True) for e in cv.experiencias]


def listar_projetos(cv: Curriculo) -> list[dict[str, Any]]:
    return [
        {"nome": p.nome, "destaque": p.destaque, "resumo": p.descricao, "tecnologias": p.tecnologias}
        for p in cv.projetos
    ]


def detalhar_projeto(cv: Curriculo, nome: str) -> dict[str, Any]:
    nomes = {normalizar(p.nome): p for p in cv.projetos}
    alvo = normalizar(nome)
    projeto = nomes.get(alvo)
    if projeto is None:
        # aceita "email agent", "curriculum", "secretaria"...
        parciais = [p for n, p in nomes.items() if alvo in n or n in alvo]
        proximos = difflib.get_close_matches(alvo, list(nomes), n=1, cutoff=0.5)
        projeto = parciais[0] if parciais else (nomes[proximos[0]] if proximos else None)
    if projeto is None:
        return {"encontrado": False, "projetos_disponiveis": [p.nome for p in cv.projetos]}
    return {"encontrado": True, **projeto.model_dump(mode="json", exclude_none=True)}


def listar_formacao(cv: Curriculo) -> list[dict[str, Any]]:
    return [f.model_dump(mode="json") for f in cv.formacao]


def buscar_habilidade(cv: Curriculo, termo: str) -> dict[str, Any]:
    termo_norm = normalizar(termo)
    canonica = None
    for nome, aliases in SINONIMOS.items():
        if termo_norm == normalizar(nome) or any(termo_norm == normalizar(a) for a in aliases):
            canonica = nome
            break
    if canonica is None:
        for grupo in cv.habilidades:
            for item in grupo.itens:
                if termo_norm in normalizar(item):
                    canonica = item
                    break
    aliases = SINONIMOS.get(canonica, [canonica]) if canonica else [termo]
    evidencias = _evidencias(cv, aliases)
    declarada = canonica is not None and any(canonica in g.itens for g in cv.habilidades)
    return {
        "termo": termo,
        "habilidade": canonica,
        "possui": declarada or bool(evidencias),
        "evidencias": evidencias,
        "observacao": None if (declarada or evidencias) else
        "Não há menção a essa habilidade no currículo.",
    }


def avaliar_fit_vaga(cv: Curriculo, descricao_vaga: str) -> dict[str, Any]:
    """Cruza a vaga com o currículo de forma determinística.

    O LLM recebe fatos (o que bate, onde está a evidência, o que falta) e só
    então escreve a análise. Assim a nota não é "inventada".
    """
    vaga = normalizar(descricao_vaga)

    em_comum = []
    for nome, aliases in SINONIMOS.items():
        if any(_contem(vaga, a) for a in aliases):
            em_comum.append({"habilidade": nome, "evidencias": _evidencias(cv, aliases)})

    lacunas = []
    for termo in TERMOS_DE_MERCADO:
        aliases = SINONIMOS_MERCADO.get(termo, [termo])
        if any(_contem(vaga, a) for a in aliases) and not _evidencias(cv, aliases):
            lacunas.append(termo)

    cargos = [c for c, aliases in CARGOS_ALVO.items() if any(_contem(vaga, a) for a in aliases)]
    cidades = [c for c in cv.perfil.localizacao.presencial_preferido if _contem(vaga, c)]
    remoto = any(_contem(vaga, t) for t in ["remoto", "remote", "home office", "hibrido", "hybrid"])

    total = len(em_comum) + len(lacunas)
    cobertura = round(100 * len(em_comum) / total) if total else None

    return {
        "habilidades_em_comum": em_comum,
        "requisitos_sem_evidencia": lacunas,
        "cobertura_requisitos_tecnicos_pct": cobertura,
        "cargo_da_vaga_alinhado_ao_objetivo": cargos,
        "objetivo_do_candidato": cv.perfil.objetivo.cargo_principal,
        "localizacao": {
            "cidades_preferidas_citadas_na_vaga": cidades,
            "vaga_menciona_remoto_ou_hibrido": remoto,
            "aceita_mudanca": cv.perfil.localizacao.aceita_mudanca,
        },
        "instrucao": (
            "Use estes fatos para escrever a análise. Cite as evidências (projetos/"
            "experiências) de cada ponto forte e mencione as lacunas com honestidade, "
            "sugerindo como o Pablo poderia endereçá-las. A cobertura é um indicador "
            "aproximado baseado em palavras-chave, não uma nota final."
        ),
    }


def curriculo_markdown(cv: Curriculo) -> str:
    """Versão legível do currículo inteiro (servida como resource MCP)."""
    p = cv.perfil
    linhas = [f"# {p.nome}", f"**{p.titulo}**", "", p.resumo, "",
              f"**Objetivo:** {p.objetivo.cargo_principal} "
              f"(também: {', '.join(p.objetivo.cargos_alternativos)})",
              f"**Região:** {p.localizacao.regiao}; presencial em "
              f"{', '.join(p.localizacao.presencial_preferido)}",
              f"**Idiomas:** {', '.join(f'{i.idioma} ({i.nivel})' for i in p.idiomas)}", "",
              "## Experiência"]
    for e in cv.experiencias:
        linhas += [f"### {e.empresa} ({e.local}){' - atual' if e.atual else ''}",
                   f"{e.cargo_registro}, atuando com {e.atuacao_real.lower()}.", e.resumo]
        linhas += [f"- {i}" for i in e.impacto]
        linhas += [f"- **{x.nome}:** {x.descricao}" + (f" ({x.url})" if x.url else "") for x in e.entregas]
    linhas += ["", "## Projetos"]
    for pr in cv.projetos:
        linhas += [f"### {pr.nome}{' ⭐' if pr.destaque else ''}", pr.descricao]
        if pr.motivo_orgulho:
            linhas.append(f"*Por que é o projeto de maior orgulho:* {pr.motivo_orgulho}")
        linhas += [f"- {i}" for i in pr.impacto]
        linhas.append(f"Tecnologias: {', '.join(pr.tecnologias)}")
    linhas += ["", "## Formação"] + [f"- {f.curso}, {f.instituicao} ({f.status})" for f in cv.formacao]
    linhas += ["", "## Habilidades"] + [f"- **{g.categoria}:** {', '.join(g.itens)}" for g in cv.habilidades]
    return "\n".join(linhas)
