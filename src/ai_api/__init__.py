import uvicorn
from fastapi import FastAPI


app = FastAPI(
    title="AI API",
    version="0.1.0",
)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


def main() -> None:
    uvicorn.run(
        "ai_api:app",
        host="127.0.0.1",
        port=8000,
    )
