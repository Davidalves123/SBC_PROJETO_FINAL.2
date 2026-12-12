"""
Pipeline GraphRAG + LLM do Sistema Especialista de Sobrevivência.

Fluxo executado em 3 etapas orquestradas pelo LangGraph:
  1. extract    -> Identifica o ambiente, o inventário e se há ferimento na pergunta.
  2. retrieve   -> Consulta o Knowledge Graph no Memgraph usando Cypher.
  3. synthesize -> Gera o plano de ação restrito estritamente aos fatos do grafo.
"""

import json
import os
from typing import Any, Dict, List, Literal, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, StateGraph
from neo4j import GraphDatabase
from pydantic import BaseModel, Field

# Carrega variáveis de ambiente do arquivo .env (GOOGLE_API_KEY, MEMGRAPH_URI, etc.)
load_dotenv()

# ==============================================================================
# 1. CONFIGURAÇÃO DO LLM (GEMINI) E CONEXÃO COM O MEMGRAPH
# ==============================================================================

VALID_ENVIRONMENTS = ["Frio Extremo", "Deserto", "Selva Tropical", "Alto Mar"]
KNOWN_RESOURCES = [
    "Canivete",
    "Garrafa Plastica",
    "Poncho",
    "Corda",
    "Isqueiro",
    "Metal Match",
    "Pastilhas Purificadoras",
    "Plastico Transparente",
    "Espelho de Sinalizacao",
]


def get_llm():
    """Retorna o modelo Gemini configurado ou None para usar o modo offline."""
    provider = os.getenv("LLM_PROVIDER", "offline").strip().lower()
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()

    if provider == "gemini" and api_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip(),
            google_api_key=api_key,
            temperature=0.1,  # Temperatura baixa para reduzir criatividade/alucinação
        )

    # Sem chave ou modo offline: o sistema continua funcionando de forma determinística
    return None


def _get_memgraph_driver():
    """Cria o driver Bolt (protocolo compatível com Memgraph e Neo4j)."""
    uri = os.getenv("MEMGRAPH_URI", "bolt://localhost:7687")
    user = os.getenv("MEMGRAPH_USER", "")
    password = os.getenv("MEMGRAPH_PASSWORD", "")
    auth = (user, password) if user or password else None
    return GraphDatabase.driver(uri, auth=auth)


# ==============================================================================
# 2. EXTRATOR DE CONTEXTO (LINGUAGEM NATURAL -> DADOS ESTRUTURADOS)
# ==============================================================================


class ScenarioContext(BaseModel):
    """Estrutura padronizada extraída da pergunta do usuário."""

    ambiente: Literal["Frio Extremo", "Deserto", "Selva Tropical", "Alto Mar"] = Field(
        description="Ambiente principal identificado na pergunta."
    )
    inventario: List[str] = Field(
        default_factory=list,
        description="Itens disponíveis normalizados conforme os nós :Recurso do grafo.",
    )
    ferido: bool = Field(
        default=False,
        description="True se houver relato de ferimento, corte ou sangramento.",
    )


def _extract_by_keywords(query: str) -> ScenarioContext:
    """Fallback determinístico por palavras-chave (usado no modo offline ou erro de API)."""
    q = query.lower()

    if any(w in q for w in ["frio", "neve", "gelo", "geada", "hipotermia"]):
        ambiente = "Frio Extremo"
    elif any(w in q for w in ["deserto", "calor", "sol", "arido", "árido", "duna"]):
        ambiente = "Deserto"
    elif any(w in q for w in ["selva", "floresta", "mata", "tropical", "chuva"]):
        ambiente = "Selva Tropical"
    elif any(w in q for w in ["mar", "oceano", "balsa", "naufragio", "naufrágio"]):
        ambiente = "Alto Mar"
    else:
        ambiente = "Frio Extremo"

    # Mapeia sinônimos comuns para os nomes exatos dos nós :Recurso no grafo
    aliases = {
        "Canivete": ["canivete", "faca", "lamina", "lâmina"],
        "Garrafa Plastica": ["garrafa", "cantil", "recipiente"],
        "Poncho": ["poncho", "capa de chuva", "lona"],
        "Corda": ["corda", "paracord", "barbante"],
        "Isqueiro": ["isqueiro", "fosforo", "fósforo"],
        "Metal Match": ["pederneira", "ferrocerio", "metal match"],
        "Pastilhas Purificadoras": ["pastilha", "iodo", "cloro"],
        "Plastico Transparente": ["plastico", "plástico", "saco plastico"],
        "Espelho de Sinalizacao": ["espelho"],
    }
    inventario = [item for item, words in aliases.items() if any(w in q for w in words)]
    ferido = any(w in q for w in ["ferido", "sangue", "sangramento", "corte", "fratura"])

    return ScenarioContext(ambiente=ambiente, inventario=inventario, ferido=ferido)


def extract_context(query: str) -> ScenarioContext:
    """Usa o Gemini com saída estruturada (Pydantic) ou o fallback por palavras-chave."""
    llm = get_llm()
    if llm is None:
        return _extract_by_keywords(query)

    prompt = (
        "Extraia o cenário de sobrevivência da mensagem do usuário.\n"
        f"Ambientes válidos: {VALID_ENVIRONMENTS}\n"
        f"Itens conhecidos: {KNOWN_RESOURCES}\n\n"
        f"Mensagem: {query}"
    )
    try:
        return llm.with_structured_output(ScenarioContext).invoke(prompt)
    except Exception as exc:
        print(f"[AVISO] Falha na extração via Gemini ({exc}); usando fallback por palavras-chave.")
        return _extract_by_keywords(query)


# ==============================================================================
# 3. RECUPERADOR GRAPHRAG (CONSULTAS CYPHER NO MEMGRAPH)
# ==============================================================================

# Busca a ordem de prioridades (Regra dos 3 / Pattern for Survival) para o ambiente
CYPHER_PRIORIDADES = """
MATCH (a:Ambiente {nome: $ambiente})-[p:PRIORIZA]->(n:Necessidade)
RETURN n.nome AS necessidade, p.ordem AS ordem, p.motivo AS motivo, n.janela_sobrevivencia AS janela
ORDER BY p.ordem ASC;
"""

# Busca as principais ameaças clínicas e ambientais do cenário
CYPHER_AMEACAS = """
MATCH (a:Ambiente {nome: $ambiente})-[g:GERA_AMEACA]->(am:Ameaca)
RETURN am.nome AS ameaca, am.gravidade AS gravidade, am.sintomas AS sintomas,
       g.probabilidade AS probabilidade, am.capitulo_ref AS ref;
"""

# Percorre o grafo (Ambiente -> Necessidade <- Tecnica -> Recurso / Substituicao / Alerta)
CYPHER_TECNICAS = """
MATCH (a:Ambiente {nome: $ambiente})-[p:PRIORIZA]->(n:Necessidade)<-[:ATENDE]-(t:Tecnica)
OPTIONAL MATCH (t)-[req:REQUER]->(r:Recurso)
OPTIONAL MATCH (sub:Recurso)-[s:SUBSTITUI]->(r)
OPTIONAL MATCH (t)-[:TEM_ALERTA]->(al:AlertaRisco)
RETURN p.ordem AS ordem,
       n.nome AS necessidade,
       t.nome AS tecnica,
       t.resumo AS resumo,
       t.capitulo_ref AS ref,
       collect(DISTINCT {recurso: r.nome, tipo: r.tipo}) AS requisitos,
       collect(DISTINCT {substituto: sub.nome, alvo: r.nome, condicao: s.condicao}) AS substituicoes,
       collect(DISTINCT {codigo: al.codigo, descricao: al.descricao, severidade: al.severidade}) AS alertas
ORDER BY ordem ASC, tecnica ASC;
"""

# Busca proibições explícitas (toxicidade, fluidos proibidos, riscos do ambiente)
CYPHER_CONTRAINDICACOES = """
MATCH (orig)-[c:CONTRAINDICADO_EM]->(dest)
WHERE dest.nome IN ['Agua Potavel', 'Alimentacao', 'Fogo', $ambiente]
RETURN orig.nome AS item_proibido, dest.nome AS contexto, c.motivo AS motivo
ORDER BY dest.nome ASC;
"""


def retrieve_subgraph(context: ScenarioContext) -> Dict[str, Any]:
    """Executa as queries Cypher no Memgraph e cruza os requisitos com o inventário."""
    driver = _get_memgraph_driver()
    try:
        with driver.session() as session:
            prioridades = [dict(r) for r in session.run(CYPHER_PRIORIDADES, ambiente=context.ambiente)]
            ameacas = [dict(r) for r in session.run(CYPHER_AMEACAS, ambiente=context.ambiente)]
            tecnicas_raw = [dict(r) for r in session.run(CYPHER_TECNICAS, ambiente=context.ambiente)]
            contraindicacoes = [
                dict(r) for r in session.run(CYPHER_CONTRAINDICACOES, ambiente=context.ambiente)
            ]

        # Cruza os recursos exigidos por cada técnica com o inventário do usuário
        inv_set = set(context.inventario)
        tecnicas = []
        for t in tecnicas_raw:
            reqs = [x for x in t["requisitos"] if x.get("recurso")]
            subs = [x for x in t["substituicoes"] if x.get("substituto")]
            alertas = [x for x in t["alertas"] if x.get("codigo")]

            presentes = [x["recurso"] for x in reqs if x["recurso"] in inv_set]
            faltantes = [
                x["recurso"] for x in reqs if x["recurso"] not in inv_set and x.get("tipo") != "natural"
            ]
            subs_possiveis = [s for s in subs if s["substituto"] in inv_set or s["alvo"] in faltantes]

            tecnicas.append(
                {
                    "ordem": t["ordem"],
                    "necessidade": t["necessidade"],
                    "tecnica": t["tecnica"],
                    "resumo": t["resumo"],
                    "ref": t["ref"],
                    "itens_disponiveis": presentes,
                    "itens_faltantes": faltantes,
                    "substituicoes": subs_possiveis,
                    "alertas": alertas,
                }
            )

        return {
            "contexto": context.model_dump(),
            "prioridades": prioridades,
            "ameacas": ameacas,
            "tecnicas": tecnicas,
            "contraindicacoes": contraindicacoes,
            "cypher_executadas": [
                CYPHER_PRIORIDADES.strip(),
                CYPHER_AMEACAS.strip(),
                CYPHER_TECNICAS.strip(),
                CYPHER_CONTRAINDICACOES.strip(),
            ],
        }
    finally:
        driver.close()


# ==============================================================================
# 4. SÍNTESE AUDITÁVEL E ORQUESTRAÇÃO COM LANGGRAPH
# ==============================================================================


class SurvivalState(TypedDict):
    """Estado compartilhado entre os nós do grafo LangGraph."""

    query: str
    context: ScenarioContext
    subgraph: Dict[str, Any]
    answer: str


def _format_offline_answer(subgraph: Dict[str, Any]) -> str:
    """Monta a resposta diretamente a partir do subgrafo quando não há LLM ativo."""
    ctx = subgraph["contexto"]
    lines = [
        f"### Plano de Ação — {ctx['ambiente']}",
        f"**Inventário identificado:** {', '.join(ctx['inventario']) or 'Nenhum item informado'}",
        "",
        "#### 1. Ordem de Prioridades (FM 21-76)",
    ]
    for p in subgraph["prioridades"]:
        lines.append(f"- **{p['ordem']}. {p['necessidade']}**: {p['motivo']} *(Janela: {p['janela']})*")

    lines.append("\n#### 2. Ameaças no Ambiente")
    for a in subgraph["ameacas"]:
        lines.append(f"- **{a['ameaca']}** ({a['gravidade']}): {a['sintomas']} *[{a['ref']}]*")

    lines.append("\n#### 3. Técnicas e Uso do Inventário")
    for t in subgraph["tecnicas"]:
        lines.append(f"- **{t['tecnica']}** (*{t['necessidade']}*, {t['ref']}): {t['resumo']}")
        if t["itens_disponiveis"]:
            lines.append(f"  - Itens que você tem: {', '.join(t['itens_disponiveis'])}")
        if t["substituicoes"]:
            texto_subs = "; ".join(
                f"{s['substituto']} substitui {s['alvo']} ({s['condicao']})" for s in t["substituicoes"]
            )
            lines.append(f"  - Improvisação: {texto_subs}")
        for al in t["alertas"]:
            lines.append(f"  - **ALERTA [{al['severidade']}]:** {al['descricao']}")

    lines.append("\n#### 4. O que NÃO fazer / Contraindicações")
    for c in subgraph["contraindicacoes"]:
        lines.append(f"- **PROIBIDO ({c['item_proibido']} em {c['contexto']}):** {c['motivo']}")

    return "\n".join(lines)


def _node_extract(state: SurvivalState) -> Dict[str, Any]:
    """Nó 1 do LangGraph: extrai ambiente, inventário e estado clínico."""
    return {"context": extract_context(state["query"])}


def _node_retrieve(state: SurvivalState) -> Dict[str, Any]:
    """Nó 2 do LangGraph: recupera o subgrafo relevante no Memgraph."""
    return {"subgraph": retrieve_subgraph(state["context"])}


def _node_synthesize(state: SurvivalState) -> Dict[str, Any]:
    """Nó 3 do LangGraph: sintetiza o guia sequencial restrito ao subgrafo."""
    llm = get_llm()
    subgraph = state["subgraph"]

    if llm is None:
        return {"answer": _format_offline_answer(subgraph)}

    system_prompt = (
        "Você é um Sistema Especialista de Apoio à Sobrevivência baseado no manual FM 21-76.\n"
        "REGRAS ESTRITAS:\n"
        "1. Use EXCLUSIVAMENTE os fatos, prioridades, técnicas, alertas e contraindicações do subgrafo JSON.\n"
        "2. NÃO invente plantas, técnicas, tratamentos ou recomendações fora do subgrafo.\n"
        "3. Se a pergunta do usuário estiver fora do domínio de sobrevivência OU exigir uma informação/técnica "
        "que NÃO existe no subgrafo (ex.: picada de cobra, fratura, navegação por estrelas, receita, etc.), "
        "responda claramente que NÃO consegue responder porque essa informação não consta no subgrafo recuperado "
        "do Memgraph, indicando exatamente o que faltou na base.\n"
        "4. Se apenas parte da pergunta estiver coberta pelo subgrafo, avise explicitamente o que não consta no "
        "subgrafo e responda somente a parte coberta.\n"
        "5. Quando a pergunta for respondível pelo subgrafo, organize em: (a) Ordem de Prioridades, "
        "(b) Plano de Ação usando o inventário/substituições, (c) Alertas Críticos e Contraindicações.\n"
        "6. Cite as referências de capítulo/página presentes no subgrafo."
    )
    user_msg = (
        f"Pergunta do usuário: {state['query']}\n\n"
        f"Subgrafo recuperado do Memgraph:\n{json.dumps(subgraph, ensure_ascii=False, indent=2)}"
    )

    try:
        resp = llm.invoke([("system", system_prompt), ("human", user_msg)])
        content = resp.content
        if isinstance(content, list):
            content = "\n".join(
                block["text"] if isinstance(block, dict) and "text" in block else str(block)
                for block in content
                if not (isinstance(block, dict) and block.get("type") != "text")
            )
        return {"answer": str(content)}
    except Exception as exc:
        print(f"[AVISO] Falha na síntese via Gemini ({exc}); usando formatador offline.")
        return {"answer": _format_offline_answer(subgraph)}


def run_query(query: str) -> Dict[str, Any]:
    """Compila e executa o pipeline LangGraph para uma pergunta em linguagem natural."""
    workflow = StateGraph(SurvivalState)
    workflow.add_node("extract", _node_extract)
    workflow.add_node("retrieve", _node_retrieve)
    workflow.add_node("synthesize", _node_synthesize)

    workflow.set_entry_point("extract")
    workflow.add_edge("extract", "retrieve")
    workflow.add_edge("retrieve", "synthesize")
    workflow.add_edge("synthesize", END)

    pipeline = workflow.compile()
    return pipeline.invoke({"query": query})
