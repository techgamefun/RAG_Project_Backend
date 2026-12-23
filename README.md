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
LlamaIndex uses a local Hugging Face embedding model by default; the model is downloaded and cached on first use. Chroma stores the vector index locally under `Backend/data/chroma`.

## Use

Extract a document to JSON:

```powershell
python -m app.main path\to\document.pdf
```

The reusable function is `app.extraction.extract_document(file_path)`. Its result contains the extracted `text`, Tika `metadata` and `content_type`, Unstructured `elements`, and an `extractors` map identifying the source of each result. Tika and Unstructured run for every supported input; Docling supplies the text for PDFs, raster images, and Office documents, while Tika supplies text for other formats.

## Local RAG index

Ingest one document:

```powershell
python -m app.rag_cli ingest path\to\document.pdf
```

Ask a question against the indexed documents:

```powershell
python -m app.rag_cli query "What are the main findings?"
```

The index stores Unstructured elements as separate LlamaIndex documents, preserving element types and extraction metadata for retrieval. If no typed elements are returned, it indexes the extracted document text instead. Re-ingesting a file replaces its previous chunks. Answers include the retrieved source chunks and metadata.

Set `CHROMA_PERSIST_DIR` to change the local index directory, or `LLAMAINDEX_EMBED_MODEL` to choose another Hugging Face embedding model. This setup generates embeddings locally and does not send document content to an external embedding API.

The backend separates each extraction integration under `app/extractors/`, with `app/extraction.py` coordinating them. The RAG code is split by responsibility: `app/rag/config.py` handles configuration, `app/rag/documents.py` adapts extracted output to LlamaIndex documents, `app/rag/storage.py` manages Chroma and index operations, and `app/rag/service.py` coordinates ingestion and queries. Use the public `ingest_file` and `query_index` functions exported by `app.rag`.