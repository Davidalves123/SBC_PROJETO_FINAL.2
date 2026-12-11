# Imagem leve com Python 3.11 para rodar o pipeline GraphRAG e o Streamlit
FROM python:3.11-slim

WORKDIR /app

# Instala apenas as dependências essenciais do projeto
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia os arquivos do projeto para o container
COPY . .

# Porta padrão do Streamlit
EXPOSE 8501

CMD ["streamlit", "run", "src/app.py", "--server.port=8501 --server.address=0.0.0.0"]
