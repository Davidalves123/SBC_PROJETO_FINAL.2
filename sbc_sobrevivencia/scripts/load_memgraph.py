"""
Script reprodutível de carga do Knowledge Graph no Memgraph.

Lê o arquivo curado `data/survival_kg.json` (extraído do FM 21-76 US Army Survival Manual),
limpa o banco, cria índices por label e insere todos os nós e relações via Cypher.
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase

# Carrega MEMGRAPH_URI, MEMGRAPH_USER e MEMGRAPH_PASSWORD do arquivo .env
load_dotenv()

# Caminho absoluto para o JSON com os dados do grafo
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "survival_kg.json"


def get_driver():
    """Abre conexão Bolt com o Memgraph."""
    uri = os.getenv("MEMGRAPH_URI", "bolt://localhost:7687")
    user = os.getenv("MEMGRAPH_USER", "")
    password = os.getenv("MEMGRAPH_PASSWORD", "")
    auth = (user, password) if user or password else None
    return GraphDatabase.driver(uri, auth=auth)


def create_indexes(session) -> None:
    """Cria índices para acelerar buscas e operações MERGE em cada tipo de nó."""
    index_queries = [
        "CREATE INDEX ON :Ambiente(nome);",
        "CREATE INDEX ON :Necessidade(nome);",
        "CREATE INDEX ON :Ameaca(nome);",
        "CREATE INDEX ON :Tecnica(nome);",
        "CREATE INDEX ON :Recurso(nome);",
        "CREATE INDEX ON :AlertaRisco(codigo);",
    ]
    for query in index_queries:
        try:
            session.run(query)
        except Exception:
            # Ignora caso o índice já tenha sido criado em uma execução anterior
            pass


def load_graph(reset: bool = True) -> dict:
    """Carrega todos os nós e relações do JSON para o Memgraph."""
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        kg = json.load(f)

    driver = get_driver()
    try:
        with driver.session() as session:
            # Limpa o grafo antes da carga para garantir reprodutibilidade total
            if reset:
                session.run("MATCH (n) DETACH DELETE n;")

            create_indexes(session)

            # ------------------------------------------------------------------
            # ETAPA 1: Criação dos Nós (6 labels do esquema)
            # ------------------------------------------------------------------
            for item in kg["ambientes"]:
                session.run(
                    """
                    MERGE (a:Ambiente {nome: $nome})
                    SET a.risco_principal = $risco_principal,
                        a.capitulo_ref = $capitulo_ref
                    """,
                    **item,
                )

            for item in kg["necessidades"]:
                session.run(
                    """
                    MERGE (n:Necessidade {nome: $nome})
                    SET n.prioridade_base = $prioridade_base,
                        n.janela_sobrevivencia = $janela_sobrevivencia
                    """,
                    **item,
                )

            for item in kg["ameacas"]:
                session.run(
                    """
                    MERGE (am:Ameaca {nome: $nome})
                    SET am.gravidade = $gravidade,
                        am.sintomas = $sintomas,
                        am.capitulo_ref = $capitulo_ref
                    """,
                    **item,
                )

            for item in kg["recursos"]:
                session.run(
                    """
                    MERGE (r:Recurso {nome: $nome})
                    SET r.tipo = $tipo,
                        r.consumivel = $consumivel
                    """,
                    **item,
                )

            for item in kg["tecnicas"]:
                session.run(
                    """
                    MERGE (t:Tecnica {nome: $nome})
                    SET t.categoria = $categoria,
                        t.resumo = $resumo,
                        t.gasto_calorico = $gasto_calorico,
                        t.capitulo_ref = $capitulo_ref
                    """,
                    **item,
                )

            for item in kg["alertas"]:
                session.run(
                    """
                    MERGE (al:AlertaRisco {codigo: $codigo})
                    SET al.descricao = $descricao,
                        al.severidade = $severidade,
                        al.capitulo_ref = $capitulo_ref
                    """,
                    **item,
                )

            # ------------------------------------------------------------------
            # ETAPA 2: Criação das Arestas (8 tipos de relações semânticas)
            # ------------------------------------------------------------------
            rel = kg["relacoes"]

            # Ambiente -> Ameaça
            for r in rel["gera_ameaca"]:
                session.run(
                    """
                    MATCH (a:Ambiente {nome: $ambiente}), (am:Ameaca {nome: $ameaca})
                    MERGE (a)-[e:GERA_AMEACA]->(am)
                    SET e.probabilidade = $probabilidade
                    """,
                    **r,
                )

            # Ambiente -> Necessidade (com ordem determinística de prioridade)
            for r in rel["prioriza"]:
                session.run(
                    """
                    MATCH (a:Ambiente {nome: $ambiente}), (n:Necessidade {nome: $necessidade})
                    MERGE (a)-[e:PRIORIZA]->(n)
                    SET e.ordem = $ordem, e.motivo = $motivo
                    """,
                    **r,
                )

            # Técnica -> Necessidade
            for r in rel["atende"]:
                session.run(
                    """
                    MATCH (t:Tecnica {nome: $tecnica}), (n:Necessidade {nome: $necessidade})
                    MERGE (t)-[:ATENDE]->(n)
                    """,
                    **r,
                )

            # Técnica -> Ameaça
            for r in rel["mitiga"]:
                session.run(
                    """
                    MATCH (t:Tecnica {nome: $tecnica}), (am:Ameaca {nome: $ameaca})
                    MERGE (t)-[:MITIGA]->(am)
                    """,
                    **r,
                )

            # Técnica -> Recurso necessário
            for r in rel["requer"]:
                session.run(
                    """
                    MATCH (t:Tecnica {nome: $tecnica}), (rec:Recurso {nome: $recurso})
                    MERGE (t)-[e:REQUER]->(rec)
                    SET e.obrigatorio = $obrigatorio
                    """,
                    **r,
                )

            # Recurso substituto -> Recurso alvo (improvisação em campo)
            for r in rel["substitui"]:
                session.run(
                    """
                    MATCH (s:Recurso {nome: $substituto}), (a:Recurso {nome: $alvo})
                    MERGE (s)-[e:SUBSTITUI]->(a)
                    SET e.condicao = $condicao
                    """,
                    **r,
                )

            # Recurso/Técnica -> Contexto onde é proibido/contraindicado
            for r in rel["contraindicado_em"]:
                session.run(
                    """
                    MATCH (o {nome: $origem}), (d {nome: $destino})
                    MERGE (o)-[e:CONTRAINDICADO_EM]->(d)
                    SET e.motivo = $motivo
                    """,
                    **r,
                )

            # Técnica/Recurso -> Alerta de risco (WARNING/CAUTION do manual)
            for r in rel["tem_alerta"]:
                session.run(
                    """
                    MATCH (ent {nome: $entidade}), (al:AlertaRisco {codigo: $alerta})
                    MERGE (ent)-[:TEM_ALERTA]->(al)
                    """,
                    **r,
                )

            # Retorna a contagem final diretamente do Memgraph para validação
            node_count = session.run("MATCH (n) RETURN count(n) AS total").single()["total"]
            edge_count = session.run("MATCH ()-[r]->() RETURN count(r) AS total").single()["total"]
            return {"nodes": node_count, "edges": edge_count}
    finally:
        driver.close()


if __name__ == "__main__":
    stats = load_graph(reset=True)
    print(f"Grafo carregado no Memgraph com sucesso: {stats['nodes']} nos e {stats['edges']} relacoes.")
