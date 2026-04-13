import os
import sys
import base64
from pathlib import Path
from datetime import datetime, timezone

from dotenv import load_dotenv
from elasticsearch import Elasticsearch
from elasticsearch.helpers import bulk

load_dotenv()

ES_HOST = os.getenv("ES_HOST")
ES_API_KEY = os.getenv("ES_API_KEY")
INDEX_NAME = os.getenv("INDEX_NAME", "file-uploads")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "5"))
FILES_DIR = Path(__file__).parent / "files"


def get_es_client() -> Elasticsearch:
    if not ES_HOST or not ES_API_KEY:
        sys.exit("ES_HOST and ES_API_KEY must be set in .env")
    return Elasticsearch(
        ES_HOST,
        api_key=ES_API_KEY,
        request_timeout=120,
    )


def collect_files() -> list[Path]:
    if not FILES_DIR.is_dir():
        sys.exit(f"Directory '{FILES_DIR}' does not exist. Create it and add files.")
    files = [f for f in FILES_DIR.rglob("*") if f.is_file()]
    if not files:
        sys.exit(f"No files found in '{FILES_DIR}'. Add files and try again.")
    return sorted(files)


def generate_actions(files: list[Path]):
    for filepath in files:
        raw = filepath.read_bytes()
        encoded = base64.b64encode(raw).decode("ascii")
        yield {
            "_index": INDEX_NAME,
            "_source": {
                "data": encoded,
                "filename": filepath.name,
                "file_extension": filepath.suffix.lstrip(".").lower(),
                "upload_date": datetime.now(timezone.utc).isoformat(),
            },
        }


def main():
    print("=" * 60)
    print("Elasticsearch File Upload")
    print("=" * 60)
    print()

    es = get_es_client()

    info = es.info()
    print(f"Connected to Elasticsearch {info['version']['number']} at {ES_HOST}")
    print()

    files = collect_files()
    print(f"Found {len(files)} file(s) to upload:")
    for f in files:
        size_kb = f.stat().st_size / 1024
        print(f"  - {f.name} ({size_kb:.1f} KB)")
    print()

    print(f"Uploading in batches of {BATCH_SIZE} ...")
    success_count, errors = bulk(
        es.options(request_timeout=180),
        generate_actions(files),
        chunk_size=BATCH_SIZE,
        raise_on_error=False,
    )

    print()
    if errors:
        print(f"Completed with {success_count} success(es) and {len(errors)} error(s):")
        for err in errors:
            print(f"  ERROR: {err}")
    else:
        print(f"Successfully uploaded {success_count} file(s) to index '{INDEX_NAME}'.")

    print()
    print("=" * 60)
    print("Upload complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
