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
uv run --frozen --no-dev knowledge ingest /absolute/path/to/pdfs
uv run --frozen --no-dev knowledge search "What does the document say?"
```

`ingest` accepts a PDF or a non-recursive directory. PDFs need extractable text;
OCR is not supported. Filenames must be unique within an index. Citations use
one-based PDF page numbers.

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

Export variables in the shell; `.env` files are not loaded automatically. Changing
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
cd ../dega-dexter
make install-knowledge
export KNOWLEDGE_CHROMA_PATH="/absolute/path/to/your/index"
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
test is opt-in. Evaluation requires the original PDFs, which are not included:

```sh
uv run --frozen --extra dexter knowledge evaluate evaluation/questions.json
uv run --frozen --extra dexter knowledge evaluate evaluation/questions.nl.json
```

## License

Project code: [MIT](LICENSE). Dependencies have separate licenses: PyMuPDF is
[AGPL or commercial](https://pymupdf.readthedocs.io/en/latest/about.html#license-and-copyright);
review its terms before distributing or deploying this project.
