"""
Interface de linha de comando (CLI) para demonstração do Sistema Especialista.

Permite informar um cenário de emergência em linguagem natural (modo interativo
ou via argumento no terminal) e visualizar:
  - O plano de ação auditável gerado a partir do Knowledge Graph;
  - O contexto extraído (ambiente, inventário e ferimentos);
  - As contraindicações de segurança recuperadas do grafo;
  - Opcionalmente, as queries Cypher executadas e o subgrafo JSON completo.
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Garante que a pasta raiz do projeto esteja no sys.path para importar `src.graphrag`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.graphrag import executar_consulta  # noqa: E402

# Cenários prontos para demonstração rápida (podem ser escolhidos por número 1-4 ou via --exemplo)
EXEMPLOS = [
    (
        "Frio intenso com canivete e garrafa plástica",
        "Estou perdido sob frio intenso, disponho de um canivete e uma garrafa plástica vazia; o que priorizar e o que posso consumir?",
    ),
    (
        "Deserto com poncho e plástico transparente",
        "Estou no deserto com um poncho e plástico transparente. Como evitar insolação e conseguir água?",
    ),
    (
        "Selva tropical com canivete e corda",
        "Estou na selva tropical com um canivete e corda. Posso comer cogumelos ou beber água do rio direto?",
    ),
    (
        "Alto mar em balsa sem água doce",
        "Estou em alto mar em uma balsa, sem água doce. Posso beber água do mar ou urina?",
    ),
]

SEPARADOR = "=" * 72
SUBSEPARADOR = "-" * 72


def imprimir_cabecalho() -> None:
    """Mostra o banner inicial com o provedor de LLM ativo e a URI do Memgraph."""
    provider = os.getenv("LLM_PROVIDER", "offline").upper()
    memgraph_uri = os.getenv("MEMGRAPH_URI", "bolt://localhost:7687")
    print(SEPARADOR)
    print("  Sistema Especialista de Apoio à Sobrevivência (KG + GraphRAG)")
    print("  Knowledge Graph (Memgraph / Cypher) + LangGraph + FM 21-76")
    print(f"  LLM Provider: {provider} | Memgraph: {memgraph_uri}")
    print(SEPARADOR)


def imprimir_exemplos() -> None:
    """Lista os cenários de exemplo numerados e instruções de uso no modo interativo."""
    print("\nCenários de exemplo (digite o número para testar):")
    for idx, (titulo, _) in enumerate(EXEMPLOS, start=1):
        print(f"  [{idx}] {titulo}")
    print("  Digite sua própria situação em linguagem natural ou 'sair' para encerrar.\n")


def exibir_auditoria(
    subgraph: dict,
    mostrar_cypher: bool,
    mostrar_json: bool,
    mostrar_grafo: bool = False,
) -> None:
    """Exibe os caminhos do grafo (nós e relações), queries Cypher e/ou subgrafo JSON."""
    if mostrar_grafo:
        print(f"\n{SUBSEPARADOR}")
        print("GRAFO RECUPERADO (NÓS E RELAÇÕES)")
        print(SUBSEPARADOR)
        caminhos = subgraph.get("caminhos_grafo", [])
        if caminhos:
            for linha in caminhos:
                print(linha)
        else:
            print("(Nenhum nó/relação recuperado para esta consulta.)")

    if mostrar_cypher:
        print(f"\n{SUBSEPARADOR}")
        print("QUERIES CYPHER EXECUTADAS NO MEMGRAPH")
        print(SUBSEPARADOR)
        for i, q_cypher in enumerate(subgraph.get("cypher_executadas", []), start=1):
            print(f"\n-- Query {i}:")
            print(q_cypher)

    if mostrar_json:
        print(f"\n{SUBSEPARADOR}")
        print("SUBGRAFO JSON RETORNADO")
        print(SUBSEPARADOR)
        print(json.dumps(subgraph, ensure_ascii=False, indent=2))


def analisar_cenario(
    query: str,
    mostrar_cypher: bool = False,
    mostrar_json: bool = False,
    mostrar_auditoria: bool = False,
    mostrar_grafo: bool = False,
    perguntar_auditoria: bool = False,
) -> None:
    """Executa o pipeline GraphRAG para uma pergunta e imprime o resultado formatado."""
    print(f"\nConsultando cenário: {query}")
    print("Extraindo contexto, consultando Memgraph e gerando plano de ação...\n")

    try:
        # Dispara o fluxo LangGraph: extract -> retrieve -> synthesize
        result = executar_consulta(query)
        ctx = result["context"]
        subgraph = result["subgraph"]

        # 1. Resposta principal gerada pelo Gemini ou pelo formatador offline
        print(SEPARADOR)
        print("PLANO DE AÇÃO AUDITÁVEL")
        print(SEPARADOR)
        print(result["answer"])

        exibir_contexto = mostrar_auditoria or mostrar_cypher or mostrar_json or mostrar_grafo
        if exibir_contexto:
            print(f"\n{SUBSEPARADOR}")
            print("CONTEXTO EXTRAÍDO")
            print(SUBSEPARADOR)
            print(json.dumps(ctx.model_dump(), ensure_ascii=False, indent=2))

            contraindicacoes = subgraph.get("contraindicacoes", [])
            if contraindicacoes:
                print(f"\n{SUBSEPARADOR}")
                print("CONTRAINDICAÇÕES RECUPERADAS")
                print(SUBSEPARADOR)
                for c in contraindicacoes:
                    print(f"- [PROIBIDO] {c['item_proibido']} ({c['contexto']}): {c['motivo']}")

            exibir_auditoria(subgraph, mostrar_cypher, mostrar_json, mostrar_grafo=mostrar_grafo)
        elif perguntar_auditoria:
            try:
                resp = input("\nVer grafo (nós/relações), Cypher e JSON? [s/N]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                resp = ""
            if resp in {"s", "sim", "y", "yes"}:
                print(f"\n{SUBSEPARADOR}")
                print("CONTEXTO EXTRAÍDO")
                print(SUBSEPARADOR)
                print(json.dumps(ctx.model_dump(), ensure_ascii=False, indent=2))
                exibir_auditoria(
                    subgraph, mostrar_cypher=True, mostrar_json=True, mostrar_grafo=True
                )

        print(f"\n{SEPARADOR}\n")

    except Exception as exc:
        # Mensagem amigável orientando a subir/popular o Memgraph caso a conexão falhe
        print(
            f"\n[ERRO] Falha ao executar consulta: {exc}\n"
            "Verifique se o Memgraph está rodando e se o grafo foi carregado:\n"
            "  python scripts/load_memgraph.py\n"
            "  (ou via Docker: docker compose --profile full run --rm app python scripts/load_memgraph.py)\n",
            file=sys.stderr,
        )


def modo_interativo(
    mostrar_cypher: bool, mostrar_json: bool, mostrar_grafo: bool = False
) -> None:
    """Loop interativo no terminal para testar exemplos ou perguntas livres."""
    imprimir_cabecalho()
    imprimir_exemplos()

    while True:
        try:
            entrada = input("Situação (ou 1-4 / 'exemplos' / 'sair') > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEncerrando o sistema.")
            break

        if not entrada:
            continue

        comando = entrada.lower()
        if comando in {"sair", "exit", "quit", "q"}:
            print("Encerrando o sistema.")
            break

        if comando in {"exemplos", "ajuda", "help"}:
            imprimir_exemplos()
            continue

        # Se o usuário digitou um número (1 a 4), usa o texto do cenário correspondente
        if entrada.isdigit():
            indice = int(entrada)
            if 1 <= indice <= len(EXEMPLOS):
                query = EXEMPLOS[indice - 1][1]
            else:
                print(f"Escolha um número entre 1 e {len(EXEMPLOS)}.\n")
                continue
        else:
            query = entrada

        analisar_cenario(
            query,
            mostrar_cypher=mostrar_cypher,
            mostrar_json=mostrar_json,
            mostrar_grafo=mostrar_grafo,
            # Só pergunta se quer ver a auditoria quando nenhuma flag foi passada
            perguntar_auditoria=not (mostrar_cypher or mostrar_json or mostrar_grafo),
        )


def analisar_argumentos() -> argparse.Namespace:
    """Configura e lê os argumentos de linha de comando (CLI)."""
    parser = argparse.ArgumentParser(
        description="Sistema Especialista de Apoio à Sobrevivência (CLI / Terminal)"
    )
    parser.add_argument(
        "query",
        nargs="?",
        help="Descrição da situação de emergência em linguagem natural (opcional; sem ela abre o modo interativo).",
    )
    parser.add_argument(
        "-e",
        "--exemplo",
        type=int,
        choices=range(1, len(EXEMPLOS) + 1),
        help="Executa diretamente um dos cenários de exemplo (1 a 4).",
    )
    parser.add_argument(
        "--grafo",
        action="store_true",
        help="Exibe o subgrafo formatado com os nós e relações que levaram à resposta.",
    )
    parser.add_argument(
        "--auditoria",
        action="store_true",
        help="Exibe o contexto extraído e as contraindicações recuperadas.",
    )
    parser.add_argument(
        "--cypher",
        action="store_true",
        help="Exibe automaticamente as queries Cypher executadas no Memgraph.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Exibe automaticamente o subgrafo JSON retornado pelo Memgraph.",
    )
    return parser.parse_args()


def principal() -> None:
    """Decide entre executar um exemplo, uma query direta ou abrir o modo interativo."""
    args = analisar_argumentos()

    if args.exemplo is not None:
        imprimir_cabecalho()
        query = EXEMPLOS[args.exemplo - 1][1]
        analisar_cenario(
            query,
            mostrar_cypher=args.cypher,
            mostrar_json=args.json,
            mostrar_auditoria=args.auditoria,
            mostrar_grafo=args.grafo,
        )
    elif args.query:
        imprimir_cabecalho()
        analisar_cenario(
            args.query,
            mostrar_cypher=args.cypher,
            mostrar_json=args.json,
            mostrar_auditoria=args.auditoria,
            mostrar_grafo=args.grafo,
        )
    else:
        modo_interativo(
            mostrar_cypher=args.cypher, mostrar_json=args.json, mostrar_grafo=args.grafo
        )


if __name__ == "__main__":
    principal()
