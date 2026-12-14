# Sistema Especialista de Apoio à Sobrevivência (GraphRAG Enxuto + Gemini Obrigatório)

Versão derivada do projeto final da disciplina **Sistemas Baseados em Conhecimento (SBC)** — **Trilha B (Grafo de Propriedades com Memgraph + Cypher)** combinada com **GraphRAG + LLM (LangGraph + Google Gemini)**, **sem fallbacks determinísticos offline**.

- **Integrantes:** David Alves e Caio
- **Domínio:** Sobrevivência em Ambientes Hostis e Gestão de Recursos Emergenciais (Bushcraft e Primeiros Socorros de Campo)
- **Fonte do Conhecimento:** *FM 21-76 US Army Survival Manual* (Capítulos 1, 4, 5, 6, 7, 9, 10, 12, 13, 14, 15, 16 e 19)

---

## 1. Visão Geral da Versão (`sbc_sobrevivencia`)

Esta implementação combina:
1. **Conhecimento Estruturado no Memgraph (Trilha B):**
   - Grafo de propriedades com **63 nós** e **128 relações** (documentados em `data/kg_schema.md`), carregado de forma reprodutível por `scripts/load_memgraph.py`.
2. **Pipeline GraphRAG com LangGraph + Gemini obrigatório (`src/graphrag.py`):**
   - Sem fallbacks determinísticos offline: exige `GOOGLE_API_KEY` ativa para extração estruturada (`extract`) e síntese (`synthesize`).
   - Curto-circuito para perguntas fora do domínio (`fora_do_escopo=True`) sem consultar o Memgraph.
   - Subgrafo enxuto: filtro por clima compatível (`:APLICAVEL_EM`), foco da pergunta (`necessidades_foco`), estado clínico (`ferido`) e limite de até 2 técnicas por necessidade em consultas gerais.
   - Visualização formatada dos nós e relações que levaram à resposta (`--grafo`).

```text
Pergunta em Linguagem Natural
          │
          ▼
  [1. extract]  ──► Gemini (Pydantic): ambiente, inventário, ferido, necessidades_foco, fora_do_escopo
          │
          ▼ (se fora_do_escopo=False)
  [2. retrieve] ──► 4 Queries Cypher enxutas no Memgraph + caminhos (nós e relações)
          │
          ▼
 [3. synthesize] ──► Gemini gera resposta direta/compacta restrita ao subgrafo
          │
          ▼
  Plano de Ação + Auditoria Opcional (--grafo / --auditoria / --cypher / --json)
```

---

## 2. Métricas do Knowledge Graph

O grafo carregado no Memgraph a partir de `data/survival_kg.json` possui **63 nós** e **128 arestas (relações)**:

### Nós (Total: 63)

| Label do Nó | Quantidade | Exemplos |
| :--- | :---: | :--- |
| `:Ambiente` | 4 | `Frio Extremo`, `Deserto`, `Selva Tropical`, `Alto Mar` |
| `:Necessidade` | 6 | `Primeiros Socorros`, `Abrigo Termico`, `Fogo`, `Agua Potavel`, `Sinalizacao`, `Alimentacao` |
| `:Ameaca` | 8 | `Hipotermia`, `Desidratacao`, `Insolacao (Heatstroke)`, `Sangramento Arterial` |
| `:Recurso` | 21 | `Canivete`, `Garrafa Plastica`, `Poncho`, `Neve ou Gelo`, `Cogumelos Silvestres`, `Agua do Mar` |
| `:Tecnica` | 14 | `Debris Hut (Cabana de Detritos)`, `Purificacao por Fervura`, `Teste Universal de Comestibilidade` |
| `:AlertaRisco` | 10 | `PERDA_CALOR_SOLO`, `NAO_COMER_NEVE_CRUA`, `PROIBIDO_COGUMELOS`, `MONOXIDO_CARBONO` |
| **Total de Nós** | **63** | — |

### Arestas / Relações (Total: 128)

| Tipo de Relação | Quantidade | Papel no Raciocínio |
| :--- | :---: | :--- |
| `:GERA_AMEACA` | 9 | Liga cada ambiente às ameaças clínicas/ambientais predominantes |
| `:PRIORIZA` | 16 | Define a ordem determinística de ação (`ordem`) por ambiente |
| `:ATENDE` | 14 | Liga técnicas de sobrevivência às necessidades que elas resolvem |
| `:MITIGA` | 12 | Liga técnicas às ameaças que elas previnem ou tratam |
| `:REQUER` | 19 | Indica os recursos/itens necessários para executar cada técnica |
| `:SUBSTITUI` | 5 | Modela improvisação de campo quando falta um recurso ideal |
| `:CONTRAINDICADO_EM` | 8 | Bloqueia ações/consumos letais (ex.: água do mar, urina, cogumelos, neve crua) |
| `:TEM_ALERTA` | 12 | Associa avisos `WARNING`/`CAUTION` do FM 21-76 às técnicas e recursos |
| `:APLICAVEL_EM` | 33 | Restringe cada técnica apenas aos ambientes fisicamente compatíveis |
| **Total de Arestas** | **128** | — |

---

## 3. Como Executar (via Docker)

### Passo 1 — Configurar o `.env`
Copie `.env.example` para `.env` e preencha sua chave do Google AI Studio:
```powershell
Copy-Item .env.example .env
```
```env
LLM_PROVIDER=gemini
GOOGLE_API_KEY=sua_chave_aqui
LLM_MODEL=gemini-3.5-flash-lite
```

### Passo 2 — Subir o Memgraph, construir a imagem e carregar o grafo
```powershell
cd sbc_sobrevivencia
docker compose up -d memgraph
docker compose --profile full build app
docker compose --profile full run --rm app python scripts/load_memgraph.py
```
Saída esperada:
```text
Grafo carregado no Memgraph com sucesso: 63 nos e 128 relacoes.
```

### Passo 3 — Executar no Terminal (CLI)
```powershell
# Modo interativo
docker compose --profile full run --rm app

# Ver nós e relações recuperados que levaram à resposta
docker compose --profile full run --rm app python src/app.py "quero fazer fogo e tenho um canivete" --grafo

# Ver contexto extraído + contraindicações
docker compose --profile full run --rm app python src/app.py --exemplo 2 --auditoria

# Ver queries Cypher e subgrafo JSON completo
docker compose --profile full run --rm app python src/app.py --exemplo 1 --cypher --json
```

### Passo 4 — Visualizar o grafo no navegador (Memgraph Lab — Opcional)
Acesse **http://localhost:3000** e rode `MATCH (n)-[r]->(m) RETURN n, r, m;` para visualizar os 63 nós e 128 arestas.
