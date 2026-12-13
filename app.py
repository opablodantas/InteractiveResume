"""Currículo Interativo - Pablo Dantas.

Chat em Streamlit que conversa com o Claude. O Claude não recebe o currículo
no prompt: ele consulta o servidor MCP (resume_mcp/server.py) por ferramentas,
exatamente como faria no Claude Desktop ou no Cursor.
"""

from __future__ import annotations

import asyncio
import json
import os

import anthropic
import streamlit as st

from resume_mcp.agent import DEFAULT_MODEL, run_turn

MAX_PERGUNTAS_POR_SESSAO = 20
MAX_CARACTERES = 6000  # cabe uma descrição de vaga colada
HISTORICO_ENVIADO = 10  # últimas mensagens que vão para o modelo

TOOL_LABELS = {
    "obter_perfil": "perfil profissional",
    "listar_experiencias": "experiências",
    "listar_projetos": "projetos",
    "detalhar_projeto": "detalhes do projeto",
    "listar_formacao": "formação",
    "buscar_habilidade": "habilidades",
    "avaliar_fit_vaga": "aderência à vaga",
}

SUGESTOES = [
    ("🏆", "Qual é o projeto de maior orgulho do Pablo e por quê?"),
    ("📊", "Qual o impacto do Pablo no trabalho atual?"),
    ("🎯", "Que cargo o Pablo busca e por quê?"),
    ("🧩", "O Pablo tem experiência com agentes de IA e RAG?"),
]


def segredo(nome: str, padrao: str | None = None) -> str | None:
    try:
        if nome in st.secrets:
            return str(st.secrets[nome])
    except FileNotFoundError:
        pass
    return os.environ.get(nome, padrao)


def causa_raiz(exc: BaseException) -> BaseException:
    """O cliente MCP roda em TaskGroup: erros chegam embrulhados em ExceptionGroup."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return exc


def mensagem_de_erro(exc: BaseException) -> str:
    raiz = causa_raiz(exc)
    if isinstance(raiz, anthropic.AuthenticationError):
        return "⚠️ A chave da API do Claude é inválida. Avise o Pablo, por favor."
    if isinstance(raiz, anthropic.RateLimitError):
        return "⚠️ Muitas perguntas ao mesmo tempo. Tente de novo em alguns segundos."
    if isinstance(raiz, anthropic.APIStatusError):
        return f"⚠️ O serviço de IA retornou um erro ({raiz.status_code}). Tente novamente em instantes."
    if isinstance(raiz, anthropic.APIConnectionError):
        return "⚠️ Não foi possível conectar ao serviço de IA. Tente novamente em instantes."
    return f"⚠️ Erro inesperado ({type(raiz).__name__}). Tente novamente."


st.set_page_config(page_title="Currículo Interativo - Pablo Dantas", page_icon="🤖", layout="centered")

API_KEY = segredo("ANTHROPIC_API_KEY")
MODEL = segredo("ANTHROPIC_MODEL", DEFAULT_MODEL)
MCP_URL = segredo("MCP_SERVER_URL")

if not API_KEY:
    st.error("Configure `ANTHROPIC_API_KEY` em `.streamlit/secrets.toml` ou como variável de ambiente.")
    st.stop()

st.session_state.setdefault("messages", [])
st.session_state.setdefault("perguntas", 0)

# ---------------------------------------------------------------------------
# Cabeçalho
# ---------------------------------------------------------------------------
st.title("🤖 Currículo Interativo - Pablo Dantas")
st.caption(
    "Converse com um assistente que consulta o currículo do Pablo em tempo real via "
    "**MCP (Model Context Protocol)**. Cole uma descrição de vaga para ver a aderência."
)

with st.expander("Como funciona / use no seu Claude"):
    st.markdown(
        """
O currículo vive em um arquivo estruturado (`data/resume.yaml`) servido por um
**servidor MCP**. A cada pergunta, o Claude decide quais ferramentas chamar
(`listar_projetos`, `buscar_habilidade`, `avaliar_fit_vaga`...) e responde só com o
que elas retornam. As consultas feitas aparecem acima de cada resposta.

O mesmo servidor funciona em qualquer cliente MCP. Para conversar com o currículo
no seu Claude Desktop ou Claude Code, veja o
[README do projeto](https://github.com/opablodantas/InteractiveResume#use-no-seu-cliente-mcp).
"""
    )

# ---------------------------------------------------------------------------
# Sugestões
# ---------------------------------------------------------------------------
pergunta_clicada = None
if not st.session_state.messages:
    cols = st.columns(2)
    for i, (icone, texto) in enumerate(SUGESTOES):
        if cols[i % 2].button(f"{icone} {texto}", key=f"sug_{i}", use_container_width=True):
            pergunta_clicada = texto


def mostrar_ferramentas(tools: list[dict]) -> None:
    if tools:
        nomes = ", ".join(dict.fromkeys(TOOL_LABELS.get(t["name"], t["name"]) for t in tools))
        st.caption(f"🔧 Consultou: {nomes}")


# ---------------------------------------------------------------------------
# Histórico (st.markdown sem unsafe_allow_html: HTML do usuário não é executado)
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="👤" if msg["role"] == "user" else "🤖"):
        if msg["role"] == "assistant":
            mostrar_ferramentas(msg.get("tools", []))
        st.markdown(msg["content"])

pergunta = st.chat_input("Pergunte sobre o Pablo ou cole uma descrição de vaga...") or pergunta_clicada

# ---------------------------------------------------------------------------
# Nova pergunta
# ---------------------------------------------------------------------------
if pergunta:
    pergunta = pergunta.strip()[:MAX_CARACTERES]
    with st.chat_message("user", avatar="👤"):
        st.markdown(pergunta)

    with st.chat_message("assistant", avatar="🤖"):
        if st.session_state.perguntas >= MAX_PERGUNTAS_POR_SESSAO:
            st.warning("Limite de perguntas desta sessão atingido. Recarregue a página para recomeçar.")
            st.stop()

        status = st.empty()
        corpo = st.empty()
        ferramentas: list[dict] = []

        def on_tool(nome: str, args: dict) -> None:
            ferramentas.append({"name": nome, "input": args})
            nomes = ", ".join(dict.fromkeys(TOOL_LABELS.get(t["name"], t["name"]) for t in ferramentas))
            status.caption(f"🔎 Consultando: {nomes}...")

        # turnos que deram erro não voltam para o modelo
        validas = [m for m in st.session_state.messages if not m.get("erro")]
        historico = validas[-HISTORICO_ENVIADO:] + [{"role": "user", "content": pergunta}]
        try:
            resultado = asyncio.run(
                run_turn(
                    [{"role": m["role"], "content": m["content"]} for m in historico],
                    api_key=API_KEY,
                    model=MODEL,
                    mcp_url=MCP_URL,
                    on_text=lambda t: corpo.markdown(t + " ▌"),
                    on_tool=on_tool,
                )
            )
            resposta = resultado.text or "Não consegui gerar uma resposta. Tente reformular a pergunta."
            erro = False
        except Exception as exc:  # noqa: BLE001
            resposta = mensagem_de_erro(exc)
            erro = True
            print(f"[erro] {exc!r}")

        status.empty()
        mostrar_ferramentas(ferramentas)
        corpo.markdown(resposta)

    st.session_state.perguntas += 1
    st.session_state.messages += [
        {"role": "user", "content": pergunta, "erro": erro},
        {"role": "assistant", "content": resposta, "tools": ferramentas, "erro": erro},
    ]
    print(json.dumps({"evento": "pergunta", "ferramentas": [t["name"] for t in ferramentas]}))

if st.session_state.messages and st.button("🧹 Limpar conversa"):
    st.session_state.messages = []
    st.rerun()
