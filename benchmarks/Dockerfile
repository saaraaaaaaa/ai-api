FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    "fastapi>=0.115,<1" \
    "uvicorn[standard]>=0.30,<1"

COPY mock_llm.py .

EXPOSE 8001

CMD ["uvicorn", "mock_llm:app", "--host", "0.0.0.0", "--port", "8001"]
