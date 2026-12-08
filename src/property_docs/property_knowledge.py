from __future__ import annotations

import base64
import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import httpx
from openai import OpenAI
from pydantic import BaseModel, Field

INFRAI_BASE_URL = "https://api.infrai.cc/v1"


class InfraiError(RuntimeError):
    def __init__(self, code: str, detail: dict[str, Any], status_code: int) -> None:
        super().__init__(detail.get("message", code))
        self.code = code
        self.detail = detail
        self.status_code = status_code


class MaintenanceRequest(BaseModel):
    kind: Literal["maintenance_request"]
    property_id: str
    request_id: str
    summary: str
    priority: Literal["routine", "urgent", "emergency"]


class TenantDocument(BaseModel):
    kind: Literal["tenant_document"]
    property_id: str
    tenant_id: str
    title: str


class InspectionReminder(BaseModel):
    kind: Literal["inspection_reminder"]
    property_id: str
    inspection_type: str
    due_date: str


DocumentRecord = MaintenanceRequest | TenantDocument | InspectionReminder


class IndexDocumentRequest(BaseModel):
    document: DocumentRecord = Field(discriminator="kind")
    pdf_path: str


class QuestionRequest(BaseModel):
    property_id: str
    question: str = Field(min_length=3)
    document_kind: Literal[
        "maintenance_request", "tenant_document", "inspection_reminder"
    ] | None = None
    top_k: int = Field(default=3, ge=1, le=10)


class AnswerEvidence(BaseModel):
    document_id: str
    document_kind: str
    text: str


class QuestionAnswer(BaseModel):
    answer: str
    evidence: list[AnswerEvidence]


class InfraiBackend:
    def __init__(
        self,
        api_key: str,
        base_url: str = INFRAI_BASE_URL,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._api_root = self._base_url.removesuffix("/v1")
        self._http = httpx.Client(transport=transport, timeout=30.0)
        self._sleep = sleep
        self._openai = OpenAI(api_key=api_key, base_url=base_url)

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        *,
        idempotency_key: str | None = None,
    ) -> Any:
        headers = {"Authorization": f"Bearer {self._api_key}"}
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key

        for attempt in range(4):
            response = self._http.request(
                method=method,
                url=f"{self._api_root}{path}",
                headers=headers,
                json=body if body is not None else None,
            )
            envelope = response.json()
            if response.status_code == 429 and attempt < 3:
                retry_after = response.headers.get("Retry-After")
                delay = float(retry_after) if retry_after else 2**attempt
                self._sleep(delay)
                continue
            if not envelope.get("ok"):
                error = envelope.get("error") or {}
                raise InfraiError(
                    str(error.get("code", "INFRAI_REQUEST_REJECTED")),
                    error,
                    response.status_code,
                )
            response.raise_for_status()
            return envelope.get("data")
        raise RuntimeError("retry loop ended without a response")

    def embed(self, text: str) -> list[float]:
        response = self._openai.embeddings.create(
            model="text-embedding-3-small",
            input=text,
        )
        return response.data[0].embedding

    def ocr(self, pdf: str) -> str:
        data = self._request("POST", "/v1/pdf/ocr", {"pdf": pdf})
        if isinstance(data, dict) and data.get("job_id"):
            job_id = str(data["job_id"])
            while True:
                data = self._request("GET", f"/v1/pdf/job/get/{job_id}")
                if isinstance(data, dict) and data.get("status") in {
                    "completed",
                    "succeeded",
                }:
                    data = data.get("result", data)
                    break
                self._sleep(1.0)
        if isinstance(data, str):
            return data
        return str(data.get("text", ""))

    def create_collection(self, collection: str, dimension: int) -> None:
        body = {
            "collection": collection,
            "dimension": dimension,
            "metric": "cosine",
            "metadata": {"purpose": "property_document_qa"},
        }
        key = hashlib.sha256(f"create:{collection}".encode()).hexdigest()
        self._request(
            "POST", "/v1/vector/collection/create", body, idempotency_key=key
        )

    def upsert(self, collection: str, vectors: list[dict[str, Any]]) -> None:
        digest = hashlib.sha256(repr(vectors).encode()).hexdigest()
        self._request(
            "POST",
            "/v1/vector/upsert",
            {"collection": collection, "vectors": vectors},
            idempotency_key=digest,
        )

    def query(
        self,
        collection: str,
        embedding: list[float],
        top_k: int,
        filters: dict[str, str],
    ) -> list[dict[str, Any]]:
        data = self._request(
            "POST",
            "/v1/vector/query",
            {
                "collection": collection,
                "embedding": embedding,
                "top_k": top_k,
                "filter": filters,
                "include_metadata": True,
            },
        )
        if isinstance(data, list):
            return data
        return list(data.get("matches", []))

    def rerank(self, query: str, candidates: list[str], top_k: int) -> list[int]:
        data = self._request(
            "POST",
            "/v1/ai/rerank",
            {"query": query, "candidates": candidates, "top_k": top_k},
        )
        rows = data if isinstance(data, list) else data.get("results", [])
        return [int(row.get("index", position)) for position, row in enumerate(rows)]


@dataclass
class PropertyKnowledgeDesk:
    backend: Any
    collection: str = "property-documents"

    def prepare(self, dimension: int = 1536) -> None:
        self.backend.create_collection(self.collection, dimension)

    def index(self, request: IndexDocumentRequest) -> str:
        path = Path(request.pdf_path)
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        text = self.backend.ocr(f"data:application/pdf;base64,{encoded}")
        document = request.document
        document_id = self._document_id(document)
        metadata = document.model_dump()
        metadata.update({"document_id": document_id, "text": text})
        self.backend.upsert(
            self.collection,
            [{"id": document_id, "values": self.backend.embed(text), "metadata": metadata}],
        )
        return document_id

    def answer(self, request: QuestionRequest) -> QuestionAnswer:
        filters = {"property_id": request.property_id}
        if request.document_kind:
            filters["kind"] = request.document_kind
        matches = self.backend.query(
            self.collection,
            self.backend.embed(request.question),
            max(request.top_k * 3, request.top_k),
            filters,
        )
        evidence = [self._evidence(match) for match in matches]
        order = self.backend.rerank(
            request.question, [item.text for item in evidence], request.top_k
        )
        selected = [evidence[index] for index in order if 0 <= index < len(evidence)]
        if not selected:
            return QuestionAnswer(
                answer="No matching property document was found.", evidence=[]
            )
        return QuestionAnswer(answer=selected[0].text, evidence=selected)

    @staticmethod
    def _document_id(document: DocumentRecord) -> str:
        if isinstance(document, MaintenanceRequest):
            suffix = document.request_id
        elif isinstance(document, TenantDocument):
            suffix = f"{document.tenant_id}:{document.title}"
        else:
            suffix = f"{document.inspection_type}:{document.due_date}"
        raw = f"{document.property_id}:{document.kind}:{suffix}"
        return hashlib.sha256(raw.encode()).hexdigest()[:24]

    @staticmethod
    def _evidence(match: dict[str, Any]) -> AnswerEvidence:
        metadata = match.get("metadata", {})
        return AnswerEvidence(
            document_id=str(metadata.get("document_id", match.get("id", "unknown"))),
            document_kind=str(metadata.get("kind", "unknown")),
            text=str(metadata.get("text", "")),
        )
