"""
Interface web em Streamlit para demonstração ao vivo do Sistema Especialista.

Permite digitar um cenário de emergência em linguagem natural e visualizar:
  - O plano de ação auditável gerado a partir do Knowledge Graph;
  - O contexto extraído (ambiente, inventário e ferimentos);
  - As contraindicações de segurança recuperadas do grafo;
  - As queries Cypher executadas e o subgrafo JSON completo.
"""

import os
import sys
from pathlib import Path
import streamlit as st

# Garante que a pasta raiz do projeto esteja no sys.path para importar `src.graphrag`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.graphrag import run_query  # noqa: E402

# Configuração básica da página Streamlit
st.set_page_config(
    page_title="Sistema Especialista de Sobrevivência (KG + GraphRAG)",
    page_icon="🧭",
    layout="wide",
)

st.title("🧭 Sistema Especialista de Apoio à Sobrevivência")
st.caption("Knowledge Graph (Memgraph / Cypher) + GraphRAG (LangGraph) + FM 21-76")

# Barra lateral: mostra configuração ativa e botões com cenários prontos para demo
with st.sidebar:
    st.header("Configuração Atual")
    provider = os.getenv("LLM_PROVIDER", "offline").upper()
    memgraph_uri = os.getenv("MEMGRAPH_URI", "bolt://localhost:7687")
    st.info(f"**LLM Provider:** `{provider}`\n\n**Memgraph:** `{memgraph_uri}`")

    st.markdown("---")
    st.subheader("Cenários de Exemplo")
    exemplos = [
        "Estou perdido sob frio intenso, disponho de um canivete e uma garrafa plástica vazia; o que priorizar e o que posso consumir?",
        "Estou no deserto com um poncho e plástico transparente. Como evitar insolação e conseguir água?",
        "Estou na selva tropical com um canivete e corda. Posso comer cogumelos ou beber água do rio direto?",
        "Estou em alto mar em uma balsa, sem água doce. Posso beber água do mar ou urina?",
    ]
    for i, texto_ex in enumerate(exemplos, start=1):
        if st.button(f"Exemplo {i}", key=f"ex_{i}", use_container_width=True):
            st.session_state["query_input"] = texto_ex

# Campo de texto principal para entrada em linguagem natural
query = st.text_area(
    "Descreva sua situação de emergência (ambiente, inventário disponível e dúvidas):",
    value=st.session_state.get(
        "query_input",
        "Estou perdido sob frio intenso, disponho de um canivete e uma garrafa plástica vazia; o que priorizar e o que posso consumir?",
    ),
    height=100,
)

# Execução do pipeline GraphRAG ao clicar no botão
if st.button("Analisar Cenário no Grafo", type="primary"):
    if not query.strip():
        st.warning("Digite uma descrição do cenário antes de analisar.")
    else:
        with st.spinner("Extraindo contexto, consultando Memgraph e gerando plano de ação..."):
            try:
                result = run_query(query)
                ctx = result["context"]
                subgraph = result["subgraph"]

                # Layout em duas colunas: plano final à esquerda, auditoria do grafo à direita
                col1, col2 = st.columns([1.2, 1])

                with col1:
                    st.subheader("📋 Plano de Ação Auditável")
                    st.markdown(result["answer"])

                with col2:
                    st.subheader("🔍 Contexto Extraído")
                    st.json(ctx.model_dump())

                    st.subheader("⚠️ Contraindicações Recuperadas")
                    for c in subgraph.get("contraindicacoes", []):
                        st.error(f"**{c['item_proibido']}** ({c['contexto']}): {c['motivo']}")

                # Seção expansível para comprovar que a resposta veio de queries Cypher reais
                with st.expander("🕸️ Subgrafo Completo e Queries Cypher Executadas"):
                    st.markdown("**Queries Cypher enviadas ao Memgraph:**")
                    for q_cypher in subgraph.get("cypher_executadas", []):
                        st.code(q_cypher, language="cypher")
                    st.markdown("**Subgrafo JSON retornado:**")
                    st.json(subgraph)

            except Exception as exc:
                st.error(
                    f"Erro ao executar consulta: {exc}\n\n"
                    "Verifique se o Memgraph está rodando e se o grafo foi carregado "
                    "(`docker exec -it sbc_sobrevivencia_app python scripts/load_memgraph.py`)."
                )
