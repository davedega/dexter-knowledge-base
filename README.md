# Dega Dexter Knowledge Base

Offline PDF ingestion and cited document retrieval for Dega Dexter.

- CPU-local `BAAI/bge-m3` embeddings
- Persistent Chroma index
- Hybrid semantic/BM25 search
- Source and PDF-page citations
- English and Dutch plugin responses
- No remote embeddings or answer-generation API

Requires Python `3.13`, `uv`, and Apple ARM64 or Linux ARM64.

## Install

```sh
uv sync --frozen --no-dev
uv run --frozen --no-dev knowledge provision
```

Provision downloads the pinned BGE-M3 model (about 2.15 GiB) into the configured
cache. Ingestion and search run offline.

## Use

```sh
export KNOWLEDGE_CHROMA_PATH="$PWD/.chroma"
uv run --frozen --no-dev knowledge ingest /absolute/path/to/pdfs
uv run --frozen --no-dev knowledge search "What does the document say?" --limit 5
```

Search returns JSON with passage text, source, and page. For example:

```json
[
  {
    "chunk": {
      "id": "<chunk hash>",
      "text": "The observatory opened in 1842.",
      "source": "book.pdf",
      "page": 1,
      "chunk_index": 0,
      "document_sha256": "<PDF hash>"
    },
    "distance": 0.25
  }
]
```

Results are ordered by hybrid rank; `distance` is not a comparable confidence
score across all results. PDFs are not included in this repository.

`ingest` accepts a PDF or a non-recursive directory. PDFs need extractable text;
encrypted and image-only PDFs are not supported, and OCR is not performed.
Filenames must be unique within an index. Citations use one-based PDF page numbers.
BM25 scans the index on each search, so search may slow down as the index grows.

## Configuration

| Variable | Default |
| --- | --- |
| `KNOWLEDGE_MODEL_CACHE_DIR` | `~/.cache/huggingface/hub` |
| `KNOWLEDGE_CHROMA_PATH` | `.chroma` |
| `KNOWLEDGE_MAX_TOKENS` | `512` |
| `KNOWLEDGE_CHUNK_TOKENS` | `480` |
| `KNOWLEDGE_OVERLAP_TOKENS` | `64` |
| `KNOWLEDGE_BATCH_SIZE` | `1` |
| `KNOWLEDGE_THREADS` | `2` |

Export variables in the shell; `.env` files are not loaded automatically. The
index contains extracted PDF text and vectors, so protect its directory. Changing
token settings requires re-ingestion. Use one ingestion writer and pause searches
while replacing PDFs.

## Dega Dexter Plugin

Entry point:

```text
dega-knowledge-base = dega_knowledge.plugin:KnowledgePlugin
```

Intent: `document_question`

Routing keywords:

```text
document, documents, pdf, book, books, knowledge base,
documenten, boek, boeken, kennisbank, hermes, trismegistus
```

With [Dega Dexter](https://github.com/davedega/dega-dexter) in a sibling
`../dega-dexter` checkout, install the host's knowledge extra and run it:

```sh
export KNOWLEDGE_CHROMA_PATH="$PWD/.chroma"
cd ../dega-dexter
make install-knowledge
make run-knowledge
```

Use the same model cache and index paths for ingestion and the host. The plugin
returns cited passages, not generated answers.

## Development

```sh
make install
make test
make lint
```

These commands require the sibling Dexter checkout. The real-model integration
test is opt-in. The evaluation questions are included, but their original PDFs
are not; ingest those PDFs before running:

```sh
uv run --frozen --extra dexter knowledge evaluate evaluation/questions.json
uv run --frozen --extra dexter knowledge evaluate evaluation/questions.nl.json
```

## License

Project code: [MIT](LICENSE). Dependencies have separate licenses: PyMuPDF is
[AGPL or commercial](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright);
review its terms before distributing or deploying this project.
