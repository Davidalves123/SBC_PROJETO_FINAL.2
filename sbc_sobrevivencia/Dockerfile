# Imagem leve com Python 3.11 para rodar o pipeline GraphRAG via terminal (CLI)
FROM python:3.11-slim

WORKDIR /app

# Instala apenas as dependências essenciais do projeto
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copia os arquivos do projeto para o container
COPY . .

CMD ["python", "src/app.py"]
