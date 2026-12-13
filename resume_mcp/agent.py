"""Agente: Claude + ferramentas do servidor MCP do currículo.

Fluxo de uma pergunta:
  1. conecta no servidor MCP (stdio local ou URL remota);
  2. usa as `instructions` do servidor como system prompt e as ferramentas
     dele como `tools` do Claude;
  3. loop: Claude pede ferramenta -> executamos no MCP -> devolvemos o
     resultado, até ele responder em texto (no máximo MAX_ROUNDS rodadas).

Independente de Streamlit: a UI só passa callbacks `on_text` e `on_tool`.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from anthropic import AsyncAnthropic
from mcp import Client, StdioServerParameters

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "claude-haiku-5-5"
MAX_ROUNDS = 5
MAX_TOKENS = 1024


def mcp_target(url: str | None = None) -> str | StdioServerParameters:
    """URL do servidor MCP remoto, se configurada; senão sobe o servidor local via stdio."""
    url = url or os.environ.get("MCP_SERVER_URL")
    if url:
        return url
    return StdioServerParameters(
        command=sys.executable, args=["-m", "resume_mcp.server"], cwd=str(REPO_ROOT)
    )


@dataclass
class TurnResult:
    text: str
    tools_used: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


def _tool_result_text(result: Any) -> str:
    partes = [c.text for c in result.content if getattr(c, "type", None) == "text"]
    return "\n".join(partes) or "(sem conteúdo)"


async def run_turn(
    history: list[dict[str, Any]],
    *,
    api_key: str,
    model: str = DEFAULT_MODEL,
    mcp_url: str | None = None,
    on_text: Callable[[str], None] | None = None,
    on_tool: Callable[[str, dict[str, Any]], None] | None = None,
    anthropic_client: AsyncAnthropic | None = None,
) -> TurnResult:
    """Responde a última mensagem de `history` ([{role, content}, ...])."""
    llm = anthropic_client or AsyncAnthropic(api_key=api_key)
    messages: list[dict[str, Any]] = [dict(m) for m in history]
    result = TurnResult(text="")

    async with Client(mcp_target(mcp_url)) as mcp:
        system = mcp.instructions or ""
        tools = [
            {"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
            for t in (await mcp.list_tools()).tools
        ]

        for rodada in range(MAX_ROUNDS):
            # Na última rodada, força resposta em texto para não estourar o limite.
            tool_choice = {"type": "none"} if rodada == MAX_ROUNDS - 1 else {"type": "auto"}
            async with llm.messages.stream(
                model=model,
                max_tokens=MAX_TOKENS,
                system=system,
                tools=tools,
                tool_choice=tool_choice,
                messages=messages,
            ) as stream:
                async for chunk in stream.text_stream:
                    result.text += chunk
                    if on_text:
                        on_text(result.text)
                final = await stream.get_final_message()

            result.input_tokens += final.usage.input_tokens
            result.output_tokens += final.usage.output_tokens
            messages.append({"role": "assistant", "content": final.content})

            if final.stop_reason != "tool_use":
                break

            tool_results = []
            for block in final.content:
                if block.type != "tool_use":
                    continue
                if on_tool:
                    on_tool(block.name, block.input)
                result.tools_used.append({"name": block.name, "input": block.input})
                try:
                    r = await mcp.call_tool(block.name, block.input)
                    tool_results.append({
                        "type": "tool_result", "tool_use_id": block.id,
                        "content": _tool_result_text(r), "is_error": bool(r.is_error),
                    })
                except Exception as exc:  # noqa: BLE001 - devolve o erro ao modelo
                    tool_results.append({
                        "type": "tool_result", "tool_use_id": block.id,
                        "content": f"Erro ao executar a ferramenta: {exc}", "is_error": True,
                    })
            messages.append({"role": "user", "content": tool_results})
            if result.text and not result.text.endswith("\n"):
                result.text += "\n\n"

    result.text = result.text.strip()
    return result
