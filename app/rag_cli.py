import argparse
import json

from app.rag import ingest_file, query_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents and query the local RAG index.")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest_parser = commands.add_parser("ingest", help="Extract and index a document")
    ingest_parser.add_argument("file", help="Path to the document to ingest")

    query_parser = commands.add_parser("query", help="Ask a question about indexed documents")
    query_parser.add_argument("question", help="Question to answer")
    query_parser.add_argument("--top-k", type=int, default=5, help="Number of source chunks")

    args = parser.parse_args()
    if args.command == "ingest":
        result = ingest_file(args.file)
    else:
        result = query_index(args.question, similarity_top_k=args.top_k)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
