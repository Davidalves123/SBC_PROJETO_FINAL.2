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

# Ambientes válidos no grafo (precisam bater exatamente com os nós :Ambiente)
VALID_ENVIRONMENTS = ["Frio Extremo", "Deserto", "Selva Tropical", "Alto Mar"]
VALID_NEEDS = [
    "Primeiros Socorros",
    "Abrigo Termico",
    "Fogo",
    "Agua Potavel",
    "Sinalizacao",
    "Alimentacao",
]
# Lista de itens conhecidos pelo sistema para orientar o extrator do LLM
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


def obter_llm():
    """Retorna o modelo Gemini configurado ou None para usar o modo offline."""
    # Lê qual provedor está ativo no .env ("gemini" ou "offline")
    provider = os.getenv("LLM_PROVIDER", "offline").strip().lower()
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()

    # Só instancia o Gemini se o provedor for "gemini" E existir uma chave válida
    if provider == "gemini" and api_key:
        # Importação tardia para evitar carregar o SDK do Google se rodar em modo offline
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip(),
            google_api_key=api_key,
            temperature=0.1,  # Temperatura baixa para reduzir criatividade/alucinação
        )

    # Sem chave ou modo offline: o sistema continua funcionando de forma determinística
    return None


def _obter_driver_memgraph():
    """Cria o driver Bolt (protocolo compatível com Memgraph e Neo4j)."""
    # No Docker, MEMGRAPH_URI aponta para "bolt://memgraph:7687"; localmente, localhost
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
    fora_do_escopo: bool = Field(
        default=False,
        description=(
            "True se a mensagem NÃO tiver relação com sobrevivência, bushcraft, primeiros socorros "
            "ou ambientes naturais (ex.: turismo, receitas, capitais, programação)."
        ),
    )
    necessidades_foco: List[
        Literal[
            "Primeiros Socorros",
            "Abrigo Termico",
            "Fogo",
            "Agua Potavel",
            "Sinalizacao",
            "Alimentacao",
        ]
    ] = Field(
        default_factory=list,
        description=(
            "Necessidades específicas perguntadas pelo usuário. "
            "Deixe lista vazia [] quando a pergunta for geral (ex.: 'o que devo priorizar?')."
        ),
    )


def _extrair_por_palavras_chave(query: str) -> ScenarioContext:
    """Fallback determinístico por palavras-chave (usado no modo offline ou erro de API)."""
    q = query.lower()

    # Identifica o ambiente procurando termos-chave na pergunta do usuário
    if any(w in q for w in ["frio", "neve", "gelo", "geada", "hipotermia"]):
        ambiente = "Frio Extremo"
    elif any(w in q for w in ["deserto", "calor", "sol", "arido", "árido", "duna"]):
        ambiente = "Deserto"
    elif any(w in q for w in ["selva", "floresta", "mata", "tropical", "chuva"]):
        ambiente = "Selva Tropical"
    elif any(w in q for w in ["mar", "oceano", "balsa", "naufragio", "naufrágio"]):
        ambiente = "Alto Mar"
    else:
        # Valor padrão caso nenhum termo de ambiente seja reconhecido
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
    # Inclui no inventário todo recurso cujo sinônimo aparecer na frase
    inventario = [item for item, words in aliases.items() if any(w in q for w in words)]
    # Detecta se o usuário relatou algum trauma físico
    ferido = any(w in q for w in ["ferido", "sangue", "sangramento", "corte", "fratura"])

    # Detecta necessidades específicas citadas na pergunta (vazio = pergunta geral)
    need_aliases = {
        "Primeiros Socorros": ["ferido", "sangue", "sangramento", "corte", "fratura", "hipotermia", "insolacao", "insolação"],
        "Abrigo Termico": ["abrigo", "cabana", "dormir", "frio", "calor", "sol", "chuva", "insolacao", "insolação"],
        "Fogo": ["fogo", "fogueira", "acender", "isqueiro", "pederneira"],
        "Agua Potavel": ["agua", "água", "beber", "sede", "desidratacao", "desidratação", "ferver", "purificar", "neve", "urina"],
        "Sinalizacao": ["sinalizar", "sinalizacao", "sinalização", "resgate", "espelho"],
        "Alimentacao": ["comer", "comida", "alimento", "alimentacao", "alimentação", "cogumelo", "planta", "consumir"],
    }
    if any(w in q for w in ["priorizar", "prioridade", "o que fazer", "oque fazer", "o que devo fazer"]):
        necessidades_foco = []
    else:
        necessidades_foco = [need for need, words in need_aliases.items() if any(w in q for w in words)]

    has_env = any(
        w in q
        for w in [
            "frio", "neve", "gelo", "geada", "hipotermia",
            "deserto", "calor", "sol", "arido", "árido", "duna",
            "selva", "floresta", "mata", "tropical", "chuva",
            "mar", "oceano", "balsa", "naufragio", "naufrágio",
            "sobreviv", "perdido", "perdida",
        ]
    )
    fora_do_escopo = not (has_env or inventario or ferido or necessidades_foco)

    return ScenarioContext(
        ambiente=ambiente,
        inventario=inventario,
        ferido=ferido,
        fora_do_escopo=fora_do_escopo,
        necessidades_foco=necessidades_foco,
    )


def extrair_contexto(query: str) -> ScenarioContext:
    """Usa o Gemini com saída estruturada (Pydantic) ou o fallback por palavras-chave."""
    llm = obter_llm()
    # Modo offline: pula a chamada de API e vai direto para o extrator por palavras-chave
    if llm is None:
        return _extrair_por_palavras_chave(query)

    prompt = (
        "Extraia o cenário de sobrevivência da mensagem do usuário.\n"
        f"Ambientes válidos: {VALID_ENVIRONMENTS}\n"
        f"Necessidades válidas para necessidades_foco: {VALID_NEEDS}\n"
        "Se a pergunta NÃO for sobre sobrevivência/emergência em ambiente natural (ex.: turismo, "
        "capitais, receitas, programação), marque fora_do_escopo=True.\n"
        "Use necessidades_foco apenas quando a pergunta focar em tópicos específicos "
        "(ex.: insolação/calor/frio/abrigo -> 'Abrigo Termico'; água/sede/desidratação -> 'Agua Potavel'; "
        "fogo/fogueira -> 'Fogo'; comida/plantas/cogumelos -> 'Alimentacao'; ferimento/sangramento -> 'Primeiros Socorros'). "
        "Se a pergunta pedir prioridades gerais ou um plano amplo ('o que fazer', 'o que priorizar'), "
        "deixe necessidades_foco como [].\n"
        f"Itens conhecidos: {KNOWN_RESOURCES}\n\n"
        f"Mensagem: {query}"
    )
    try:
        # `with_structured_output` força o Gemini a responder já no formato ScenarioContext
        return llm.with_structured_output(ScenarioContext).invoke(prompt)
    except Exception as exc:
        # Se a API falhar (sem internet, cota, chave inválida), não trava o sistema
        print(f"[AVISO] Falha na extração via Gemini ({exc}); usando fallback por palavras-chave.")
        return _extrair_por_palavras_chave(query)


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

# Percorre o grafo filtrando por ambiente aplicável, foco da pergunta e estado de ferimento
CYPHER_TECNICAS = """
MATCH (a:Ambiente {nome: $ambiente})-[p:PRIORIZA]->(n:Necessidade)<-[:ATENDE]-(t:Tecnica)
MATCH (t)-[:APLICAVEL_EM]->(a)
WHERE (size($necessidades) = 0 OR n.nome IN $necessidades)
  AND (n.nome <> 'Primeiros Socorros' OR $ferido = true OR 'Primeiros Socorros' IN $necessidades)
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

# Busca proibições explícitas relevantes apenas para o ambiente e necessidades em foco
CYPHER_CONTRAINDICACOES = """
MATCH (a:Ambiente {nome: $ambiente})-[:PRIORIZA]->(pn:Necessidade)
WITH collect(pn.nome) AS env_needs
MATCH (orig)-[c:CONTRAINDICADO_EM]->(dest)
WHERE (
    (size($necessidades) = 0 AND (dest.nome IN env_needs OR dest.nome = $ambiente))
    OR (size($necessidades) > 0 AND (dest.nome IN $necessidades OR dest.nome = $ambiente))
)
AND NOT (orig.nome = 'Neve ou Gelo' AND $ambiente <> 'Frio Extremo')
AND NOT (orig.nome = 'Agua do Mar' AND $ambiente <> 'Alto Mar')
RETURN DISTINCT orig.nome AS item_proibido, dest.nome AS contexto, c.motivo AS motivo
ORDER BY dest.nome ASC;
"""


def recuperar_subgrafo(context: ScenarioContext) -> Dict[str, Any]:
    """Executa as queries Cypher no Memgraph e cruza os requisitos com o inventário."""
    if context.fora_do_escopo:
        return {
            "contexto": context.model_dump(),
            "prioridades": [],
            "ameacas": [],
            "tecnicas": [],
            "contraindicacoes": [],
            "caminhos_grafo": [],
            "cypher_executadas": [],
        }

    driver = _obter_driver_memgraph()
    try:
        necessidades = list(context.necessidades_foco)
        if context.ferido and necessidades and "Primeiros Socorros" not in necessidades:
            necessidades.append("Primeiros Socorros")

        # Executa as 4 consultas determinísticas passando o ambiente, foco e estado de ferimento
        with driver.session() as session:
            prioridades = [dict(r) for r in session.run(CYPHER_PRIORIDADES, ambiente=context.ambiente)]
            ameacas = [dict(r) for r in session.run(CYPHER_AMEACAS, ambiente=context.ambiente)]
            tecnicas_raw = [
                dict(r)
                for r in session.run(
                    CYPHER_TECNICAS,
                    ambiente=context.ambiente,
                    necessidades=necessidades,
                    ferido=context.ferido,
                )
            ]
            contraindicacoes = [
                dict(r)
                for r in session.run(
                    CYPHER_CONTRAINDICACOES, ambiente=context.ambiente, necessidades=necessidades
                )
            ]

        # Cruza os recursos exigidos por cada técnica com o inventário do usuário
        inv_set = set(context.inventario)
        tecnicas = []
        for t in tecnicas_raw:
            # Remove entradas vazias geradas pelo OPTIONAL MATCH + collect() quando não há relação
            reqs = [x for x in t["requisitos"] if x.get("recurso")]
            subs = [x for x in t["substituicoes"] if x.get("substituto")]
            alertas = [x for x in t["alertas"] if x.get("codigo")]

            # Separa o que o usuário já tem do que está faltando
            presentes = [x["recurso"] for x in reqs if x["recurso"] in inv_set]
            # Recursos do tipo "natural" (ex.: galhos, neve) existem no ambiente, não no inventário
            faltantes = [
                x["recurso"] for x in reqs if x["recurso"] not in inv_set and x.get("tipo") != "natural"
            ]
            # Filtra substituições úteis: ou o usuário tem o substituto, ou ele cobre um item faltante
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

        # Em consultas gerais (sem foco), mantém no máximo 2 técnicas por necessidade,
        # priorizando as que usam itens disponíveis ou substituições do inventário.
        if not necessidades:
            por_necessidade: Dict[str, List[Dict[str, Any]]] = {}
            for tec in tecnicas:
                por_necessidade.setdefault(tec["necessidade"], []).append(tec)
            tecnicas_enxutas: List[Dict[str, Any]] = []
            for grupo in por_necessidade.values():
                grupo_ordenado = sorted(
                    grupo,
                    key=lambda x: (
                        -(len(x["itens_disponiveis"]) * 2 + len(x["substituicoes"])),
                        len(x["itens_faltantes"]),
                    ),
                )
                tecnicas_enxutas.extend(grupo_ordenado[:2])
            tecnicas = tecnicas_enxutas

        caminhos_grafo: List[str] = []
        amb = context.ambiente
        for am in ameacas:
            caminhos_grafo.append(
                f'(:Ambiente "{amb}") -[:GERA_AMEACA {{prob: "{am["probabilidade"]}"}}]-> '
                f'(:Ameaca "{am["ameaca"]}")  [{am["ref"]}]'
            )
        for t in tecnicas:
            caminhos_grafo.append(
                f'(:Ambiente "{amb}") -[:PRIORIZA {{ordem: {t["ordem"]}}}]-> '
                f'(:Necessidade "{t["necessidade"]}") <-[:ATENDE]- '
                f'(:Tecnica "{t["tecnica"]}") -[:APLICAVEL_EM]-> (:Ambiente "{amb}")  [{t["ref"]}]'
            )
            for item in t["itens_disponiveis"]:
                caminhos_grafo.append(
                    f'  (:Tecnica "{t["tecnica"]}") -[:REQUER]-> (:Recurso "{item}")  [DISPONÍVEL]'
                )
            for item in t["itens_faltantes"]:
                caminhos_grafo.append(
                    f'  (:Tecnica "{t["tecnica"]}") -[:REQUER]-> (:Recurso "{item}")  [FALTANTE]'
                )
            for sub in t["substituicoes"]:
                caminhos_grafo.append(
                    f'  (:Recurso "{sub["substituto"]}") -[:SUBSTITUI]-> (:Recurso "{sub["alvo"]}")  '
                    f'[{sub["condicao"]}]'
                )
            for al in t["alertas"]:
                caminhos_grafo.append(
                    f'  (:Tecnica "{t["tecnica"]}") -[:TEM_ALERTA]-> '
                    f'(:AlertaRisco "{al["codigo"]}" [{al["severidade"]}])'
                )
        for c in contraindicacoes:
            dest_label = "Ambiente" if c["contexto"] == amb else "Necessidade"
            caminhos_grafo.append(
                f'(:Recurso "{c["item_proibido"]}") -[:CONTRAINDICADO_EM]-> '
                f'(:{dest_label} "{c["contexto"]}")  [{c["motivo"]}]'
            )

        # Devolve o subgrafo consolidado + caminhos formatados + queries Cypher para auditoria
        return {
            "contexto": context.model_dump(),
            "prioridades": prioridades,
            "ameacas": ameacas,
            "tecnicas": tecnicas,
            "contraindicacoes": contraindicacoes,
            "caminhos_grafo": caminhos_grafo,
            "cypher_executadas": [
                CYPHER_PRIORIDADES.strip(),
                CYPHER_AMEACAS.strip(),
                CYPHER_TECNICAS.strip(),
                CYPHER_CONTRAINDICACOES.strip(),
            ],
        }
    finally:
        # Fecha a conexão Bolt mesmo se ocorrer erro em alguma consulta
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


def _formatar_resposta_offline(subgraph: Dict[str, Any]) -> str:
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


def _no_extrair(state: SurvivalState) -> Dict[str, Any]:
    """Nó 1 do LangGraph: extrai ambiente, inventário e estado clínico."""
    # Atualiza apenas a chave `context` do SurvivalState
    return {"context": extrair_contexto(state["query"])}


def _no_recuperar(state: SurvivalState) -> Dict[str, Any]:
    """Nó 2 do LangGraph: recupera o subgrafo relevante no Memgraph."""
    # Usa o `context` produzido pelo nó anterior e preenche a chave `subgraph`
    return {"subgraph": recuperar_subgrafo(state["context"])}


def _no_sintetizar(state: SurvivalState) -> Dict[str, Any]:
    """Nó 3 do LangGraph: sintetiza o guia sequencial restrito ao subgrafo."""
    context = state["context"]
    subgraph = state["subgraph"]

    if context.fora_do_escopo:
        return {
            "answer": (
                "Não consigo responder porque sua pergunta está fora do domínio de sobrevivência "
                "(manual FM 21-76). Nenhum dado foi recuperado do Memgraph."
            )
        }

    llm = obter_llm()
    # Sem LLM ativo, formata a resposta diretamente dos dados do grafo
    if llm is None:
        return {"answer": _formatar_resposta_offline(subgraph)}

    subgraph_para_llm = {
        k: v for k, v in subgraph.items() if k not in {"cypher_executadas", "caminhos_grafo"}
    }
    tem_foco = bool(context.necessidades_foco)

    if tem_foco:
        instrucao_formato = (
            "3. Como a pergunta tem foco específico, responda de forma DIRETA e CONCISA apenas ao que "
            "foi perguntado (técnicas aplicáveis + inventário/substituições + apenas os alertas/contraindicações "
            "ligados a essas técnicas). Não liste todas as prioridades gerais.\n"
        )
    else:
        instrucao_formato = (
            "3. Organize de forma COMPACTA (tópicos curtos de 1-2 linhas) em: (a) Ordem de Prioridades, "
            "(b) Plano de Ação usando o inventário/substituições, (c) Alertas Críticos e Contraindicações.\n"
        )

    # Prompt de sistema com guarda anti-alucinação: obriga o modelo a se limitar ao subgrafo
    system_prompt = (
        "Você é um Sistema Especialista de Apoio à Sobrevivência baseado no manual FM 21-76.\n"
        "REGRAS ESTRITAS:\n"
        "1. Use EXCLUSIVAMENTE os fatos, prioridades, técnicas, alertas e contraindicações do subgrafo JSON.\n"
        "2. NÃO invente plantas, técnicas, tratamentos ou recomendações fora do subgrafo.\n"
        "Se a pergunta exigir informação que NÃO existe no subgrafo (ex.: picada de cobra, fratura), "
        "informe claramente que não consta na base recuperada.\n"
        f"{instrucao_formato}"
        "4. Cite as referências de capítulo/página presentes no subgrafo."
    )
    user_msg = (
        f"Pergunta do usuário: {state['query']}\n\n"
        f"Subgrafo recuperado do Memgraph:\n{json.dumps(subgraph_para_llm, ensure_ascii=False, indent=2)}"
    )

    try:
        resp = llm.invoke([("system", system_prompt), ("human", user_msg)])
        content = resp.content
        # Alguns modelos do Gemini retornam uma lista de blocos estruturados em vez de string pura
        if isinstance(content, list):
            content = "\n".join(
                block["text"] if isinstance(block, dict) and "text" in block else str(block)
                for block in content
                if not (isinstance(block, dict) and block.get("type") != "text")
            )
        return {"answer": str(content)}
    except Exception as exc:
        # Em caso de falha na API do Gemini, garante resposta usando o formatador determinístico
        print(f"[AVISO] Falha na síntese via Gemini ({exc}); usando formatador offline.")
        return {"answer": _formatar_resposta_offline(subgraph)}


def executar_consulta(query: str) -> Dict[str, Any]:
    """Compila e executa o pipeline LangGraph para uma pergunta em linguagem natural."""
    # Define o grafo de estados do LangGraph com fluxo linear: extract -> retrieve -> synthesize
    workflow = StateGraph(SurvivalState)
    workflow.add_node("extract", _no_extrair)
    workflow.add_node("retrieve", _no_recuperar)
    workflow.add_node("synthesize", _no_sintetizar)

    workflow.set_entry_point("extract")
    workflow.add_edge("extract", "retrieve")
    workflow.add_edge("retrieve", "synthesize")
    workflow.add_edge("synthesize", END)

    # Compila o grafo e executa passando a pergunta inicial no estado
    pipeline = workflow.compile()
    return pipeline.invoke({"query": query})
