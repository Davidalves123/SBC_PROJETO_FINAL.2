# Sistema Especialista de Apoio à Sobrevivência (Knowledge Graph + GraphRAG)

Repositório do projeto final da disciplina **Sistemas Baseados em Conhecimento (SBC)** — **Trilha B (Memgraph + Cypher)** com **GraphRAG (LangGraph + Google Gemini)** baseado no manual *FM 21-76 US Army Survival Manual*.

- **Integrantes:** David Alves e Caio
- **Código-fonte e instruções completas:** [`sbc_sobrevivencia/`](sbc_sobrevivencia/README.md)
- **Relatório (Artigo SBC em PDF):** [`sbc_sobrevivencia/relatorio sbc_sobrevivencia.pdf`](sbc_sobrevivencia/relatorio%20sbc_sobrevivencia.pdf)

## Execução Rápida

```powershell
cd sbc_sobrevivencia
Copy-Item .env.example .env   # preencha GOOGLE_API_KEY
docker compose up -d memgraph
docker compose --profile full build app
docker compose --profile full run --rm app python scripts/load_memgraph.py
docker compose --profile full run --rm app
```
