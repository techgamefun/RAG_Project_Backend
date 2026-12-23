import argparse
import json

from app.extraction import extract_document


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract text and structure from a document.")
    parser.add_argument("file", help="Path to the document to extract")
    args = parser.parse_args()

    result = extract_document(args.file)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
