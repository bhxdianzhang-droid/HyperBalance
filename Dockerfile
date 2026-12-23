FROM python:3.10-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HYPERGRAPH_DEVICE=cpu

COPY pyproject.toml requirements.txt README.md LICENSE ./
COPY hyperbalance ./hyperbalance
COPY configs ./configs
COPY scripts ./scripts

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -e .

EXPOSE 8000

CMD ["hyperbalance", "serve", "--host", "0.0.0.0", "--port", "8000"]
