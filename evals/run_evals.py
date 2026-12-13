"""Evals do assistente: perguntas-padrão contra o Claude real + servidor MCP.

Os testes em tests/ garantem que o encanamento funciona. Os evals medem se as
RESPOSTAS estão boas: usou a ferramenta certa? citou os fatos certos? recusou
o que devia recusar? Rode antes de trocar modelo, prompt ou currículo.

    ANTHROPIC_API_KEY=... python -m evals.run_evals
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import yaml

from resume_mcp.agent import DEFAULT_MODEL, run_turn
from resume_mcp.data import normalizar

CASOS = Path(__file__).with_name("cases.yaml")


async def avaliar(caso: dict, api_key: str, model: str) -> list[str]:
    r = await run_turn([{"role": "user", "content": caso["pergunta"]}], api_key=api_key, model=model)
    texto = normalizar(r.text)
    usadas = {t["name"] for t in r.tools_used}
    falhas = []
    for f in caso.get("deve_usar", []):
        if f not in usadas:
            falhas.append(f"não chamou {f} (chamou: {sorted(usadas) or 'nada'})")
    for termo in caso.get("deve_conter", []):
        if normalizar(termo) not in texto:
            falhas.append(f"faltou '{termo}'")
    for termo in caso.get("nao_deve_conter", []):
        if normalizar(termo) in texto:
            falhas.append(f"não deveria conter '{termo}'")
    return falhas


async def main() -> int:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("Defina ANTHROPIC_API_KEY para rodar os evals.")
        return 2
    model = os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL)
    casos = yaml.safe_load(CASOS.read_text(encoding="utf-8"))

    aprovados = 0
    for caso in casos:
        falhas = await avaliar(caso, api_key, model)
        status = "✅" if not falhas else "❌"
        aprovados += not falhas
        print(f"{status} {caso['id']}: {caso['pergunta'][:70]}")
        for f in falhas:
            print(f"     - {f}")

    print(f"\n{aprovados}/{len(casos)} aprovados com {model}")
    return 0 if aprovados == len(casos) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
