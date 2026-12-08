from typing import Any

from property_docs.property_knowledge import PropertyKnowledgeDesk, QuestionRequest


class RecordingBackend:
    def __init__(self) -> None:
        self.filters: dict[str, str] = {}
        self.candidates: list[str] = []

    def embed(self, text: str) -> list[float]:
        return [0.25, 0.75]

    def ocr(self, pdf: str) -> str:
        return ""

    def create_collection(self, collection: str, dimension: int) -> None:
        return None

    def upsert(self, collection: str, vectors: list[dict[str, Any]]) -> None:
        return None

    def query(
        self,
        collection: str,
        embedding: list[float],
        top_k: int,
        filters: dict[str, str],
    ) -> list[dict[str, Any]]:
        self.filters = filters
        return [
            {
                "id": "routine-leak",
                "metadata": {
                    "document_id": "routine-leak",
                    "kind": "maintenance_request",
                    "text": "Lobby paint is scheduled next month.",
                },
            },
            {
                "id": "urgent-water",
                "metadata": {
                    "document_id": "urgent-water",
                    "kind": "maintenance_request",
                    "text": "Unit 4B water shutoff is under the kitchen sink.",
                },
            },
        ]

    def rerank(self, query: str, candidates: list[str], top_k: int) -> list[int]:
        self.candidates = candidates
        return [1]


def test_question_is_property_scoped_and_returns_reranked_evidence() -> None:
    backend = RecordingBackend()
    desk = PropertyKnowledgeDesk(backend)

    result = desk.answer(
        QuestionRequest(
            property_id="cedar-court",
            document_kind="maintenance_request",
            question="Where is the water shutoff for unit 4B?",
            top_k=1,
        )
    )

    assert backend.filters == {
        "property_id": "cedar-court",
        "kind": "maintenance_request",
    }
    assert len(backend.candidates) == 2
    assert result.answer == "Unit 4B water shutoff is under the kitchen sink."
    assert result.evidence[0].document_id == "urgent-water"

