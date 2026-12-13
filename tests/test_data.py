"""Testes das consultas puras sobre o currículo (sem MCP, sem LLM)."""

from resume_mcp import data

cv = data.carregar_curriculo()


def test_yaml_valido_e_completo():
    assert cv.perfil.nome == "Pablo Dantas"
    assert cv.experiencias and cv.projetos and cv.formacao and cv.habilidades
    assert sum(p.destaque for p in cv.projetos) == 1, "deve existir exatamente um projeto destaque"


def test_sem_dados_sensiveis_no_yaml():
    bruto = data.DEFAULT_PATH.read_text(encoding="utf-8").lower()
    for proibido in ["5800", "5.800", "fumante", "solteiro", "pedagoga", "serviço militar", "prima"]:
        assert proibido not in bruto, f"dado pessoal no currículo público: {proibido}"


def test_detalhar_projeto_aceita_nome_parcial_e_sem_acento():
    assert data.detalhar_projeto(cv, "email agent")["nome"] == "Email Agent Market"
    assert data.detalhar_projeto(cv, "curriculo interativo")["nome"] == "Currículo Interativo"
    assert data.detalhar_projeto(cv, "secretaria")["nome"] == "TaskBoost SecretarIA"


def test_detalhar_projeto_inexistente_lista_opcoes():
    r = data.detalhar_projeto(cv, "projeto que não existe xyz")
    assert r["encontrado"] is False
    assert "Email Agent Market" in r["projetos_disponiveis"]


def test_buscar_habilidade_com_evidencia():
    r = data.buscar_habilidade(cv, "rag")
    assert r["possui"] is True
    assert "Projeto: TaskBoost SecretarIA" in r["evidencias"]


def test_buscar_habilidade_ausente_nao_inventa():
    r = data.buscar_habilidade(cv, "Kubernetes")
    assert r["possui"] is False
    assert r["evidencias"] == []


def test_avaliar_fit_vaga_aponta_forcas_e_lacunas():
    vaga = (
        "Engenheiro de IA - Barueri (híbrido). Requisitos: Python, LLMs, RAG, LangChain, "
        "agentes, SQL e AWS. Diferencial: Docker."
    )
    r = data.avaliar_fit_vaga(cv, vaga)
    comuns = {h["habilidade"] for h in r["habilidades_em_comum"]}
    assert {"Python", "LLMs", "RAG", "LangChain", "Agentes de IA"} <= comuns
    assert {"SQL", "AWS", "Docker"} <= set(r["requisitos_sem_evidencia"])
    assert r["cargo_da_vaga_alinhado_ao_objetivo"] == ["Engenheiro de IA"]
    assert r["localizacao"]["cidades_preferidas_citadas_na_vaga"] == ["Barueri"]
    assert r["localizacao"]["vaga_menciona_remoto_ou_hibrido"] is True
    assert 0 < r["cobertura_requisitos_tecnicos_pct"] < 100


def test_sinonimo_nao_casa_dentro_de_outra_palavra():
    # "ml" não pode casar com "html"; "api" não pode casar com "rapido"
    r = data.avaliar_fit_vaga(cv, "Conhecimento em HTML e atendimento rápido")
    assert "Machine Learning" not in r["requisitos_sem_evidencia"]
    assert "APIs REST" not in {h["habilidade"] for h in r["habilidades_em_comum"]}


def test_markdown_completo_contem_secoes():
    md = data.curriculo_markdown(cv)
    for secao in ["## Experiência", "## Projetos", "## Formação", "## Habilidades"]:
        assert secao in md
