"""Testes ponta a ponta: servidor MCP real (stdio) + loop do agente com um Claude falso."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from mcp import Client

from resume_mcp.agent import mcp_target, run_turn

FERRAMENTAS_ESPERADAS = {
    "obter_perfil", "listar_experiencias", "listar_projetos", "detalhar_projeto",
    "listar_formacao", "buscar_habilidade", "avaliar_fit_vaga",
}


@pytest.mark.anyio
async def test_servidor_stdio_expoe_ferramentas_resources_e_prompts():
    async with Client(mcp_target()) as c:
        assert "terceira pessoa" in (c.instructions or "")
        tools = {t.name: t for t in (await c.list_tools()).tools}
        assert set(tools) == FERRAMENTAS_ESPERADAS
        assert all(t.annotations and t.annotations.read_only_hint for t in tools.values())

        r = await c.call_tool("detalhar_projeto", {"nome": "email agent"})
        assert not r.is_error
        assert r.structured_content["destaque"] is True

        uris = [str(res.uri) for res in (await c.list_resources()).resources]
        assert "curriculo://completo" in uris
        prompts = {p.name for p in (await c.list_prompts()).prompts}
        assert {"apresentar_pablo", "avaliar_vaga"} <= prompts


# --- Claude falso: 1ª chamada pede uma ferramenta, 2ª responde em texto ------
class _FakeStream:
    def __init__(self, message, text):
        self._message, self._text = message, text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    @property
    def text_stream(self):
        async def gen():
            for palavra in self._text.split(" "):
                yield palavra + " "
        return gen()

    async def get_final_message(self):
        return self._message


class _FakeMessages:
    def __init__(self):
        self.chamadas: list[dict] = []

    def stream(self, **kwargs):
        # copia a lista: o agente continua anexando mensagens depois da chamada
        self.chamadas.append({**kwargs, "messages": list(kwargs["messages"])})
        usage = SimpleNamespace(input_tokens=10, output_tokens=5)
        if len(self.chamadas) == 1:
            bloco = SimpleNamespace(type="tool_use", id="tu_1", name="listar_projetos", input={})
            return _FakeStream(SimpleNamespace(content=[bloco], stop_reason="tool_use", usage=usage), "")
        texto = "O projeto de maior orgulho do Pablo é o Email Agent Market."
        bloco = SimpleNamespace(type="text", text=texto)
        return _FakeStream(SimpleNamespace(content=[bloco], stop_reason="end_turn", usage=usage), texto)


@pytest.mark.anyio
async def test_agente_chama_ferramenta_mcp_e_devolve_resultado_ao_modelo():
    fake = SimpleNamespace(messages=_FakeMessages())
    ferramentas_vistas = []

    r = await run_turn(
        [{"role": "user", "content": "Qual o projeto de maior orgulho?"}],
        api_key="fake",
        anthropic_client=fake,
        on_tool=lambda nome, args: ferramentas_vistas.append(nome),
    )

    assert r.text == "O projeto de maior orgulho do Pablo é o Email Agent Market."
    assert ferramentas_vistas == ["listar_projetos"]
    assert r.input_tokens == 20

    primeira, segunda = fake.messages.chamadas
    # o system prompt vem das instructions do servidor MCP
    assert "terceira pessoa" in primeira["system"]
    assert {t["name"] for t in primeira["tools"]} == FERRAMENTAS_ESPERADAS
    # o resultado da ferramenta volta para o modelo como tool_result
    tool_result = segunda["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and tool_result["tool_use_id"] == "tu_1"
    assert "Email Agent Market" in json.dumps(tool_result["content"], ensure_ascii=False)
