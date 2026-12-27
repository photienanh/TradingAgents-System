# Python 3.13: numpy 2.2.6 không có wheel cho 3.14
FROM python:3.13-slim AS builder
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Tải sẵn embedding model để container không phụ thuộc mạng khi chạy RAG
ENV HF_HOME=/opt/huggingface
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends tzdata && rm -rf /var/lib/apt/lists/*
ENV PATH=/opt/venv/bin:$PATH \
    HF_HOME=/opt/huggingface \
    HF_HUB_OFFLINE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TZ=Asia/Ho_Chi_Minh
RUN useradd --create-home app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/huggingface /opt/huggingface
WORKDIR /srv
COPY tradingagents ./tradingagents
USER app
EXPOSE 8000
# Một worker: phiên đang chạy được giữ trong bộ nhớ của tiến trình
CMD ["uvicorn", "tradingagents.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
