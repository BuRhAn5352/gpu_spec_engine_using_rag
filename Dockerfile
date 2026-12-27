FROM python:3.14-slim
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN pip install --no-cache-dir uv && uv sync --frozen --no-dev
COPY src ./src
COPY static ./static
COPY main.py ./
COPY data/raw_pdfs ./data/raw_pdfs
COPY data/index ./data/index
EXPOSE 8000
CMD ["uv", "run", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
