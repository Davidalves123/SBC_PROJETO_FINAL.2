# Sistema Especialista de Apoio à Sobrevivência (Knowledge Graph + GraphRAG)

Projeto final da disciplina **Sistemas Baseados em Conhecimento (SBC)** — **Trilha B (Grafo de Propriedades com Memgraph + Cypher)** combinada com **GraphRAG + LLM (LangGraph + Google Gemini)**.

- **Integrantes:** David Alves e Caio
- **Domínio:** Sobrevivência em Ambientes Hostis e Gestão de Recursos Emergenciais (Bushcraft e Primeiros Socorros de Campo)
- **Fonte do Conhecimento:** *FM 21-76 US Army Survival Manual* (Capítulos 1, 4, 5, 6, 7, 9, 10, 12, 13, 14, 15, 16 e 19)

---

## 1. Como o Projeto Foi Feito

Em cenários de emergência, consultar manuais extensos é inviável e usar LLMs puros envolve alto risco de alucinação (por exemplo, sugerir plantas tóxicas ou inverter prioridades vitais). Para resolver isso, o sistema foi construído em **quatro etapas**:

1. **Curadoria do Conhecimento (FM 21-76 -> JSON estruturado):**
   - Extraímos do manual *FM 21-76* as regras determinísticas de priorização (*Pattern for Survival* / Regra dos 3), ameaças por ambiente, técnicas de abrigo/fogo/água/alimentação/primeiros socorros, substituições improvisadas e avisos críticos (`WARNING` / `CAUTION`).
   - Todo o conhecimento foi consolidado e versionado em `data/survival_kg.json`, garantindo rastreabilidade por capítulo e página.

2. **Modelagem em Grafo de Propriedades (Trilha B — Memgraph):**
   - Em vez de apenas guardar texto solto, modelamos o domínio com **6 classes de nós** e **8 relações semânticas** explícitas (documentadas em `data/kg_schema.md`).
   - O script `scripts/load_memgraph.py` limpa o banco, cria índices e carrega todo o grafo de forma 100% reprodutível via Cypher.

3. **Pipeline GraphRAG com LangGraph (`src/graphrag.py`):**
   - **Etapa 1 — `extract`:** Extrai da pergunta em linguagem natural o `ambiente`, os itens do `inventario` e se há `ferido` (usando saída estruturada com Pydantic via Gemini, com fallback automático por palavras-chave no modo offline).
   - **Etapa 2 — `retrieve`:** Executa 4 consultas **Cypher** determinísticas no Memgraph para recuperar: (a) ordem de prioridades, (b) ameaças do ambiente, (c) técnicas aplicáveis cruzadas com o inventário e substituições possíveis, e (d) contraindicações/alertas de segurança.
   - **Etapa 3 — `synthesize`:** Envia **apenas o subgrafo recuperado** para o Gemini (temperatura `0.1`), instruindo-o a gerar um plano de ação sequencial sem inventar informações fora do grafo e citando os capítulos do manual.

4. **Interface Auditável no Terminal (`src/app.py`):**
   - Construída em Python puro (CLI), funciona tanto em **modo interativo** (digitando situações ou escolhendo exemplos `1`–`4`) quanto por **argumentos de linha de comando**, exibindo o plano de ação final, o contexto extraído, os alertas de contraindicação e, opcionalmente, as **queries Cypher exatas** e o **subgrafo JSON** retornado pelo Memgraph.

```text
Pergunta em Linguagem Natural
          │
          ▼
  [1. extract]  ──► Ambiente + Inventário + Estado Clínico (Pydantic)
          │
          ▼
  [2. retrieve] ──► Queries Cypher no Memgraph (PRIORIZA, REQUER, SUBSTITUI, CONTRAINDICADO_EM...)
          │
          ▼
 [3. synthesize] ──► Gemini (ou modo offline) gera plano restrito ao subgrafo
          │
          ▼
  Plano de Ação Auditável + Referências do FM 21-76
```

---

## 2. Métricas do Knowledge Graph

O grafo carregado no Memgraph a partir de `data/survival_kg.json` possui **63 nós** e **95 arestas (relações)**:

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

### Arestas / Relações (Total: 95)

| Tipo de Relação | Quantidade | Papel no Raciocínio |
| :--- | :---: | :--- |
| `:GERA_AMEACA` | 9 | Liga cada ambiente às ameaças clínicas/ambientais predominantes |
| `:PRIORIZA` | 16 | Define a ordem determinística de ação (propriedade `ordem`) por ambiente |
| `:ATENDE` | 14 | Liga técnicas de sobrevivência às necessidades que elas resolvem |
| `:MITIGA` | 12 | Liga técnicas às ameaças que elas previnem ou tratam |
| `:REQUER` | 19 | Indica os recursos/itens necessários para executar cada técnica |
| `:SUBSTITUI` | 5 | Modela improvisação de campo quando falta um recurso ideal |
| `:CONTRAINDICADO_EM` | 8 | Bloqueia ações/consumos letais (ex.: água do mar, urina, cogumelos, neve crua) |
| `:TEM_ALERTA` | 12 | Associa avisos `WARNING`/`CAUTION` do FM 21-76 às técnicas e recursos |
| **Total de Arestas** | **95** | — |

---

## 3. Estrutura do Repositório

```text
sbc_sobrevivencia/
├── docker-compose.yml          # Sobe o Memgraph e o container da aplicação CLI
├── Dockerfile                  # Ambiente Python 3.11 para o pipeline via terminal
├── requirements.txt            # Dependências enxutas (neo4j, langgraph, gemini)
├── .env.example                # Modelo de configuração de variáveis de ambiente
├── data/
│   ├── kg_schema.md            # Documentação detalhada dos labels, propriedades e relações
│   └── survival_kg.json        # Base de conhecimento curada do FM 21-76 (63 nós, 95 arestas)
├── scripts/
│   └── load_memgraph.py        # Script reprodutível de carga do grafo no Memgraph
└── src/
    ├── graphrag.py             # Pipeline completo: Extrator + Cypher/Memgraph + LangGraph + Gemini
    └── app.py                  # Interface de linha de comando (CLI) para demonstração no terminal
```

---

## 4. Como Executar (via Docker)

### Passo 1 — Configurar o `.env`
Copie `.env.example` para `.env`:
```powershell
Copy-Item .env.example .env
```
- Para usar o **Google Gemini**, defina `LLM_PROVIDER=gemini` e cole sua chave em `GOOGLE_API_KEY=...` (gerada gratuitamente em https://aistudio.google.com/api-keys).
- Para testar sem chave de API, defina `LLM_PROVIDER=offline` (o sistema continua executando todas as queries no Memgraph e gera o plano determinístico).

### Passo 2 — Subir o Memgraph e construir a imagem da Aplicação
```powershell
docker compose up -d memgraph
docker compose --profile full build app
```

### Passo 3 — Carregar o Knowledge Graph no Memgraph
```powershell
docker compose --profile full run --rm app python scripts/load_memgraph.py
```
Saída esperada:
```text
Grafo carregado no Memgraph com sucesso: 63 nos e 95 relacoes.
```

### Passo 4 — Executar no Terminal (CLI)
- **Modo interativo (via Docker):**
```powershell
docker compose --profile full run --rm app
```
- **Consulta direta por argumento (via Docker):**
```powershell
docker compose --profile full run --rm app python src/app.py "Estou no deserto com um poncho e plástico transparente."
docker compose --profile full run --rm app python src/app.py --exemplo 1 --cypher
```
- **Execução local (sem container da app, com Memgraph rodando):**
```powershell
python src/app.py
```
- **Memgraph Lab (Opcional — visualização do grafo):** http://localhost:3000
  - No Memgraph Lab, rode `MATCH (n)-[r]->(m) RETURN n, r, m;` para visualizar os 63 nós e 95 arestas.
