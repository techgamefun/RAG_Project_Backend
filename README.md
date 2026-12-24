# Backend document extraction

The extraction pipeline combines:

- Apache Tika for broad-format text extraction and document metadata.
- Unstructured for typed document elements such as titles, paragraphs, and tables.
- Docling for layout-aware extraction from PDFs, images, and Office documents, including OCR for scanned content.

## Setup

Install the Python dependencies from this directory:

```powershell
python -m pip install -r requirements.txt
```

Apache Tika also needs a Java runtime. Docling may download its OCR/layout models on first use.
LlamaIndex uses a local Hugging Face embedding model by default; the model is downloaded and cached on first use. The RAG index is stored in PostgreSQL using its `pgvector` extension.

## Use

Extract a document to JSON:

```powershell
python -m app.main path\to\document.pdf
```

The reusable function is `app.extraction.extract_document(file_path)`. Its result contains the extracted `text`, Tika `metadata` and `content_type`, Unstructured `elements`, and an `extractors` map identifying the source of each result. Tika and Unstructured run for every supported input; Docling supplies the text for PDFs, raster images, and Office documents, while Tika supplies text for other formats.

## PostgreSQL/pgvector RAG index

Ingest one document:

```powershell
python -m app.rag_cli ingest path\to\document.pdf
```

Ask a question against the indexed documents:

```powershell
python -m app.rag_cli query "What are the main findings?"
```

The index stores Unstructured elements as separate LlamaIndex documents, preserving element types and extraction metadata for retrieval. If no typed elements are returned, it indexes the extracted document text instead. Re-ingesting a file replaces its previous chunks. Answers are synthesized by Groq from retrieved source chunks and include the chunks and metadata.
Set `GROQ_API_KEY` to enable synthesis; `GROQ_MODEL` defaults to `openai/gpt-oss-120b`,
and `RAG_MAX_CONTEXT_CHARS` defaults to `12000`.

Set `POSTGRESQL_DB` to the PostgreSQL connection URL, `PGVECTOR_TABLE_NAME` to change the vector table name, and `LLAMAINDEX_EMBED_MODEL` to choose another Hugging Face embedding model. The default model produces 384-dimensional embeddings; if you change the model, set `LLAMAINDEX_EMBED_DIM` to its output dimension. The database must have the `vector` extension available and the configured user must be able to create the index table. This setup generates embeddings locally and does not send document content to an external embedding API.

The backend separates each extraction integration under `app/extractors/`, with `app/extraction.py` coordinating them. The RAG code is split by responsibility: `app/rag/config.py` handles configuration, `app/rag/documents.py` adapts extracted output to LlamaIndex documents, `app/rag/storage.py` manages pgvector and index operations, and `app/rag/service.py` coordinates ingestion and queries. Use the public `ingest_file` and `query_index` functions exported by `app.rag`.

## Document management API

Start the API from the `Backend` directory. `--env-file .env` tells Uvicorn to load local configuration; never commit `.env`:

```powershell
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000 --env-file .env
```

Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `POST` | `/documents` | Upload and index a multipart field named `file` |
| `GET` | `/documents` | List managed documents (`limit` and `offset` supported) |
| `GET` | `/documents/{id}` | Get a document's status and metadata |
| `POST` | `/documents/{id}/retry` | Retry indexing a failed document from its stored file |
| `DELETE` | `/documents/{id}` | Remove its indexed chunks, stored file, and registry record |
| `POST` | `/chat` | Ask a question against indexed documents and receive an answer with source chunks |

Send `{"question":"What are the main findings?","similarity_top_k":5}` to `/chat`.
The response includes `answer`, `synthesized_answer`, and `sources`; an empty index
returns `409 Conflict`.

For example:

```powershell
curl.exe -F "file=@path\to\document.pdf" http://127.0.0.1:8000/documents
```

The document registry and pgvector index use the PostgreSQL database configured by `POSTGRESQL_DB`, for example `postgresql://USER:PASSWORD@HOST:5432/DATABASE`; URL-encode special characters in the username or password. The registry uses local SQLite only when the variable is unset, but RAG indexing requires PostgreSQL. PostgreSQL uses the `psycopg` driver. Existing SQLite registries are migrated in place when SQLite remains selected; switching to PostgreSQL does not automatically copy existing registry rows.

Uploads use Backblaze B2 when `B2_S3_ENDPOINT` is configured, or when `DOCUMENT_STORAGE_BACKEND=b2` is set. Configure `B2_KEY_ID`, `B2_APP_KEY`, `B2_REGION`, and `B2_BUCKET_NAME` as well; the bucket must already exist. Set `DOCUMENT_STORAGE_BACKEND=local` to force local file storage instead. The backend persists the selected storage backend and key per document so deletion targets the right store. Staging files are temporary; indexed vectors are stored in the configured PostgreSQL database.

`DOCUMENT_DATA_DIR` changes the registry and staging data directory. When PostgreSQL and Backblaze B2 are configured, staging defaults to the operating-system temporary directory instead of `Backend/data`; `DOCUMENT_MAX_UPLOAD_MB` sets the upload size limit (default: 50 MB). Uploaded objects receive generated names, while their original basenames are retained in PostgreSQL. Failed processing is reported with the document ID and leaves a `failed` record that can be retried from its stored file or deleted. The API has no authentication; keep it bound to localhost unless access control is added.

API code is separated into `app/api/` for HTTP routes and schemas, and `app/document_manager/` for upload handling, provider adapters, configuration, and the registry. The API manages documents uploaded through these endpoints; documents ingested directly through the CLI are not included in its registry.