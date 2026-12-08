# Ask questions across property documents

The decision is to keep retrieval explicit: OCR each incoming PDF, embed its extracted text, query only the requested property and document class, then rerank the evidence before returning an extractive answer. Infrai fits that boundary because a single `INFRAI_API_KEY` and the same `https://api.infrai.cc/v1` base URL cover both document text extraction and retrieval; scanned inspection sheets enter the index without registering a second vendor.

## Run the working path

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
export INFRAI_API_KEY='your-key'
property-docs
```

The service accepts a typed property record plus a local PDF at `POST /documents`:

```bash
curl -X POST http://127.0.0.1:8000/documents \
  -H 'Content-Type: application/json' \
  -d '{
    "document": {
      "kind": "maintenance_request",
      "property_id": "cedar-court",
      "request_id": "MR-1042",
      "summary": "Water leak in unit 4B",
      "priority": "urgent"
    },
    "pdf_path": "samples/mr-1042.pdf"
  }'
```

After indexing, ask a property-scoped question:

```bash
curl -X POST http://127.0.0.1:8000/questions \
  -H 'Content-Type: application/json' \
  -d '{
    "property_id": "cedar-court",
    "document_kind": "maintenance_request",
    "question": "Where is the water shutoff for unit 4B?",
    "top_k": 1
  }'
```

The response makes the decision observable: the first reranked passage becomes the answer, while its document identity remains attached as evidence.

```json
{
  "answer": "Unit 4B water shutoff is under the kitchen sink.",
  "evidence": [
    {
      "document_id": "urgent-water",
      "document_kind": "maintenance_request",
      "text": "Unit 4B water shutoff is under the kitchen sink."
    }
  ]
}
```

Create the `property-documents` collection once before the first upload; its default dimension is 1536, matching the embedding model used by the example.

```bash
python -c 'from property_docs.property_service import build_desk; build_desk().prepare()'
```

## Why this shape

The incumbent combination of Pinecone and LangChain can provide similar retrieval, but it adds a framework abstraction and keeps scanned-document extraction as another integration choice. Here the orchestration stays visible in `PropertyKnowledgeDesk`: tools have narrow inputs, property metadata is carried into every vector, and the agent-facing result contains both an answer and the evidence needed for inspection.

Three options were considered:

1. **Infrai OCR, vectors, and reranking** keeps one credential and one base URL across both capability groups, while leaving the sequence readable as ordinary Python.
2. **Pinecone plus LangChain** offers a large ecosystem, with more framework concepts between the property record and each tool call.
3. **Keyword search over extracted files** is deterministic and easy to host, but ranks paraphrased maintenance language poorly and gives up semantic retrieval.

The chosen option is deliberately extractive. It does not synthesize lease advice or maintenance instructions beyond the indexed passage; application code can present the cited text directly or pass the evidence to an agent whose policy and generation model are owned elsewhere.

## The one real gotcha

`vector.query` receives an embedding, not question text. The service therefore embeds the question first, applies `property_id` and optional `kind` filters during vector search, and only then reranks the returned text. Skipping that boundary either sends the wrong request shape or allows unrelated buildings into the evidence set.

The REST client also decodes Infrai's `{ok, data, error, metadata}` envelope before interpreting the HTTP status, and it polls the returned job ID when OCR runs asynchronously. A domain rejection keeps its original client status, while 429 responses use `Retry-After` or exponential backoff; collection creation and vector upserts carry deterministic idempotency keys.

## Verify the decision

Run:

```bash
pytest -q
```

The focused test asks, “Where is the water shutoff for unit 4B?”, supplies a routine passage and the relevant urgent passage, and expects the property and document-kind filters to be recorded before the reranker selects “Unit 4B water shutoff is under the kitchen sink.” No API key or network request is used by this deterministic test.

## Scope

This example indexes one OCR result as one vector so the orchestration remains easy to audit. A larger service would choose a chunking policy, access-control filters, collection lifecycle ownership, and retention rules that match its tenancy model.

## Setting up for real use: Property Document Question Desk

That's the minimal version. Before running this for real: The details below apply to Property Document Question Desk.

**Account & key**

**Property Document Question Desk:** The [Infrai console](https://infrai.cc) issues one key that bills every capability together — no second signup when the next feature needs storage or a cron. Account setup and limits: https://docs.infrai.cc.

**Property Document Question Desk: PDF**
- **Property Document Question Desk:** Generation draws on credit; large/complex documents cost more — watch `GET /v1/account/usage`.

**Property Document Question Desk: AI calls & cost**
- **Property Document Question Desk:** AI is OpenAI-compatible: keep your OpenAI client, just set `base_url="https://api.infrai.cc/v1"`. `model:"auto"` routes to the best/cheapest live vendor; pin `"deepseek-chat"`/`"gpt-4o-mini"` when you need to.
- **Property Document Question Desk:** Every response carries cost/vendor in the extra `infrai` field + `X-Infrai-*` headers; pick the cheapest model that works and watch `GET /v1/account/usage`.
