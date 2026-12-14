# Esquema do Knowledge Graph — Sistema Especialista de Sobrevivência

Baseado no **FM 21-76 US Army Survival Manual** e modelado para **Trilha B (Grafo de Propriedades — Memgraph / Cypher)**.

## 1. Tipos de Nós (Labels)

| Label | Descrição | Propriedades Principais |
| :--- | :--- | :--- |
| `:Ambiente` | Cenário climático/geográfico da emergência | `nome`, `risco_principal`, `capitulo_ref` |
| `:Necessidade` | Necessidade fisiológica ou tática (Regra dos 3 / Pattern for Survival) | `nome`, `prioridade_base`, `janela_sobrevivencia` |
| `:Ameaca` | Risco clínico ou ambiental imediato | `nome`, `gravidade`, `sintomas`, `capitulo_ref` |
| `:Tecnica` | Procedimento homologado de sobrevivência | `nome`, `categoria`, `resumo`, `gasto_calorico`, `capitulo_ref` |
| `:Recurso` | Item de inventário, ferramenta, material natural ou substância | `nome`, `tipo`, `consumivel` |
| `:AlertaRisco` | Restrição crítica (`WARNING` / `CAUTION` do manual) | `codigo`, `descricao`, `severidade`, `capitulo_ref` |

## 2. Tipos de Relações (Arestas)

| Relação | Origem -> Destino | Propriedades | Semântica |
| :--- | :--- | :--- | :--- |
| `:GERA_AMEACA` | `:Ambiente` -> `:Ameaca` | `probabilidade` | Ameaças predominantes no ambiente |
| `:PRIORIZA` | `:Ambiente` -> `:Necessidade` | `ordem`, `motivo` | Ordem determinística de ação no ambiente |
| `:ATENDE` | `:Tecnica` -> `:Necessidade` | — | Qual necessidade a técnica resolve |
| `:MITIGA` | `:Tecnica` -> `:Ameaca` | — | Qual ameaça a técnica previne ou trata |
| `:REQUER` | `:Tecnica` -> `:Recurso` | `obrigatorio` | Recursos necessários para executar a técnica |
| `:SUBSTITUI` | `:Recurso` -> `:Recurso` | `condicao` | Improvisação: recurso alternativo quando falta o item ideal |
| `:CONTRAINDICADO_EM` | `:Recurso` ou `:Tecnica` -> `:Necessidade` ou `:Ameaca` ou `:Ambiente` | `motivo` | Proibições explícitas para evitar morte/intoxicação |
| `:TEM_ALERTA` | `:Tecnica` ou `:Recurso` -> `:AlertaRisco` | — | Alertas de segurança vinculados |
| `:APLICAVEL_EM` | `:Tecnica` -> `:Ambiente` | — | Ambientes em que a técnica é fisicamente aplicável |
