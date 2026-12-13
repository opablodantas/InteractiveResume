# Currículo Interativo: Pablo Dantas

> Um currículo que conversa. Recrutadores fazem perguntas ou colam uma vaga, e um agente
> (Claude) responde consultando o currículo por meio de um **servidor MCP**.

[![tests](https://github.com/opablodantas/InteractiveResume/actions/workflows/tests.yml/badge.svg)](https://github.com/opablodantas/InteractiveResume/actions/workflows/tests.yml)

## Por que isso existe

Em quase todo processo seletivo, o recrutador tem uma folha estática e poucos minutos.
Aqui ele pode perguntar o que importa para a vaga ("ele já usou RAG em produção?") e
receber a resposta com evidência, ou colar a descrição da vaga e ver a aderência.

## Arquitetura

```mermaid
flowchart LR
    R[Recrutador] -->|pergunta| UI[Streamlit<br/>app.py]
    UI --> AG[Agente<br/>resume_mcp/agent.py]
    AG <-->|tool calling| C[Claude API]
    AG <-->|MCP: stdio ou HTTP| S[Servidor MCP<br/>resume_mcp/server.py]
    S --> Y[(data/resume.yaml)]
    D[Claude Desktop / Claude Code / Cursor] <-->|MCP| S
```

| Peça | O que faz |
|---|---|
| `data/resume.yaml` | **Fonte única da verdade.** Currículo estruturado e validado com Pydantic. Atualizar = editar o YAML. |
| `resume_mcp/server.py` | Servidor MCP com 7 ferramentas somente leitura, 1 resource e 2 prompts. As regras do assistente ficam nas `instructions` do servidor. |
| `resume_mcp/agent.py` | Loop do agente: entrega as ferramentas MCP ao Claude, executa as que ele pedir e devolve os resultados até haver resposta final. |
| `app.py` | Interface de chat com streaming, memória da conversa e transparência ("🔧 Consultou: projetos, habilidades"). |

### Ferramentas MCP

| Ferramenta | Para quê |
|---|---|
| `obter_perfil` | Resumo, objetivo, região, disponibilidade, idiomas, contato |
| `listar_experiencias` | Experiências com impacto mensurável e links das entregas |
| `listar_projetos` / `detalhar_projeto(nome)` | Projetos (aceita nome parcial e sem acento) |
| `listar_formacao` | Graduação e cursos |
| `buscar_habilidade(termo)` | Tem ou não tem, e **onde** aparece no currículo |
| `avaliar_fit_vaga(descricao_vaga)` | Cruza a vaga com o currículo: forças com evidência, lacunas, cargo e localização |

Resource: `curriculo://completo` (Markdown). Prompts: `apresentar_pablo`, `avaliar_vaga`.

### Por que MCP em vez de RAG

A primeira versão usava RAG (embeddings + Chroma). Para um currículo de ~1.500 tokens isso
atrapalhava mais do que ajudava: o texto era picotado em pedaços, a busca trazia quase tudo
de qualquer jeito, e cada consulta pagava embeddings sem ganho de precisão.

| | v1: RAG | v2: MCP |
|---|---|---|
| Dados | PDF em prosa | YAML estruturado e validado |
| Recuperação | Similaridade vetorial em chunks | Ferramentas com significado (`buscar_habilidade`, `avaliar_fit_vaga`) |
| Respostas sobre lacunas | O LLM "acha" | Determinístico: a ferramenta diz o que não consta |
| Atualizar o currículo | Regerar índice | Editar o YAML |
| Reuso | Só no app | Qualquer cliente MCP |
| Testes | Nenhum | Unitários + ponta a ponta + evals |

RAG continua sendo a escolha certa para bases grandes e não estruturadas, como no
TaskBoost SecretarIA. Aqui o problema é outro: dados pequenos, estruturados e com perguntas previsíveis.

## Rodando localmente

Requer Python 3.11+.

```bash
git clone https://github.com/opablodantas/InteractiveResume.git
cd InteractiveResume
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # coloque sua ANTHROPIC_API_KEY
streamlit run app.py
```

Por padrão o app sobe o servidor MCP local via stdio. Para usar um servidor remoto,
defina `MCP_SERVER_URL`.

## Use no seu cliente MCP

**Claude Code**

```bash
claude mcp add curriculo-pablo -- python -m resume_mcp.server
```

**Claude Desktop** (`claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "curriculo-pablo": {
      "command": "python",
      "args": ["-m", "resume_mcp.server"],
      "cwd": "/caminho/para/InteractiveResume"
    }
  }
}
```

**Servidor remoto (Streamable HTTP)**: para publicar e conectar por URL:

```bash
python -m resume_mcp.server --http --host 0.0.0.0 --port 8000   # endpoint em /mcp
```

Depois é só perguntar: *"Avalie o Pablo para esta vaga: ..."*.

## Qualidade

```bash
pytest -q                                   # unitários + servidor MCP real + loop do agente (sem API)
ANTHROPIC_API_KEY=... python -m evals.run_evals   # 10 perguntas-padrão contra o Claude real
```

Os evals (`evals/cases.yaml`) cobrem: uso da ferramenta certa, fatos esperados, recusa de
salário e vida pessoal, honestidade sobre habilidades ausentes, prompt injection e resposta em inglês.

## Privacidade e custo

- O repositório contém só dados profissionais e de disponibilidade. Pretensão salarial e
  vida pessoal ficam fora, e o assistente orienta a tratar esses temas diretamente com o Pablo.
- Ferramentas somente leitura, limite de 20 perguntas por sessão e 6.000 caracteres por mensagem, no
  máximo 5 rodadas de ferramenta por pergunta. Modelo padrão: `claude-haiku-5-5`,
  configurável por `ANTHROPIC_MODEL`.

## Licença

MIT. Veja [LICENSE](LICENSE).
