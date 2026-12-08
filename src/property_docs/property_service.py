from __future__ import annotations

import argparse
import os

import uvicorn
from fastapi import FastAPI, HTTPException

from .property_knowledge import (
    INFRAI_BASE_URL,
    IndexDocumentRequest,
    InfraiBackend,
    InfraiError,
    PropertyKnowledgeDesk,
    QuestionAnswer,
    QuestionRequest,
)


def build_desk() -> PropertyKnowledgeDesk:
    api_key = os.environ["INFRAI_API_KEY"]
    return PropertyKnowledgeDesk(InfraiBackend(api_key, base_url=INFRAI_BASE_URL))


app = FastAPI(title="Property Document Desk")


@app.post("/documents", status_code=201)
def index_document(request: IndexDocumentRequest) -> dict[str, str]:
    try:
        return {"document_id": build_desk().index(request)}
    except InfraiError as exc:
        status = exc.status_code if 400 <= exc.status_code < 500 else 502
        raise HTTPException(status_code=status, detail=exc.detail) from exc


@app.post("/questions", response_model=QuestionAnswer)
def answer_question(request: QuestionRequest) -> QuestionAnswer:
    try:
        return build_desk().answer(request)
    except InfraiError as exc:
        status = exc.status_code if 400 <= exc.status_code < 500 else 502
        raise HTTPException(status_code=status, detail=exc.detail) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the property document API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

