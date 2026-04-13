import os
import sys
import json
import time

import requests
from dotenv import load_dotenv
from elasticsearch import Elasticsearch

load_dotenv()

ES_HOST = os.getenv("ES_HOST")
ES_API_KEY = os.getenv("ES_API_KEY")
KIBANA_HOST = os.getenv("KIBANA_HOST")
KIBANA_API_KEY = os.getenv("KIBANA_API_KEY")
INFERENCE_MODEL = os.getenv("INFERENCE_MODEL", ".elser-2-elasticsearch")
INDEX_NAME = os.getenv("INDEX_NAME", "file-uploads")

PIPELINE_NAME = "file-attachment-pipeline"
TEMPLATE_NAME = f"{INDEX_NAME}-template"


def get_es_client() -> Elasticsearch:
    if not ES_HOST or not ES_API_KEY:
        sys.exit("ES_HOST and ES_API_KEY must be set in .env")
    return Elasticsearch(ES_HOST, api_key=ES_API_KEY)


def kibana_request(method: str, path: str, body: dict | None = None) -> requests.Response:
    if not KIBANA_HOST or not KIBANA_API_KEY:
        sys.exit("KIBANA_HOST and KIBANA_API_KEY must be set in .env")
    url = f"{KIBANA_HOST}{path}"
    headers = {
        "Authorization": f"ApiKey {KIBANA_API_KEY}",
        "kbn-xsrf": "true",
        "Content-Type": "application/json",
    }
    return requests.request(method, url, headers=headers, json=body, timeout=30)


def ensure_inference_endpoint(es: Elasticsearch):
    print(f"[1/6] Checking inference endpoint '{INFERENCE_MODEL}' ...")
    try:
        es.inference.get(inference_id=INFERENCE_MODEL)
        print(f"      Inference endpoint '{INFERENCE_MODEL}' already exists.")
    except Exception:
        print(f"      Creating inference endpoint '{INFERENCE_MODEL}' ...")
        try:
            es.inference.put(
                inference_id=INFERENCE_MODEL,
                task_type="sparse_embedding",
                inference_config={
                    "service": "elasticsearch",
                    "service_settings": {
                        "num_allocations": 1,
                        "num_threads": 1,
                        "model_id": ".elser_model_2_linux-x86_64",
                    },
                },
            )
            print("      Waiting for model deployment ...")
            time.sleep(10)
            print(f"      Inference endpoint '{INFERENCE_MODEL}' created.")
        except Exception as e:
            print(f"      Warning: Could not create inference endpoint: {e}")
            print("      The endpoint may need to be created manually or may auto-provision.")


def create_ingest_pipeline(es: Elasticsearch):
    print(f"[2/6] Creating ingest pipeline '{PIPELINE_NAME}' ...")
    es.ingest.put_pipeline(
        id=PIPELINE_NAME,
        body={
            "description": "Extract file content via attachment processor, copy to semantic field",
            "processors": [
                {
                    "attachment": {
                        "field": "data",
                        "target_field": "attachment",
                        "remove_binary": True,
                    }
                },
                {
                    "set": {
                        "field": "semantic_content",
                        "copy_from": "attachment.content",
                    }
                },
                {
                    "remove": {
                        "field": "data",
                        "ignore_missing": True,
                    }
                },
            ],
        },
    )
    print(f"      Pipeline '{PIPELINE_NAME}' created.")


def create_index_template(es: Elasticsearch):
    print(f"[3/6] Creating index template '{TEMPLATE_NAME}' ...")
    es.indices.put_index_template(
        name=TEMPLATE_NAME,
        body={
            "index_patterns": [INDEX_NAME],
            "template": {
                "settings": {
                    "default_pipeline": PIPELINE_NAME,
                },
                "mappings": {
                    "properties": {
                        "semantic_content": {
                            "type": "semantic_text",
                            "inference_id": INFERENCE_MODEL,
                        },
                        "attachment": {
                            "properties": {
                                "content": {"type": "text"},
                                "content_type": {"type": "keyword"},
                                "language": {"type": "keyword"},
                                "title": {"type": "text"},
                                "author": {"type": "text"},
                                "date": {"type": "date"},
                                "content_length": {"type": "long"},
                            }
                        },
                        "filename": {"type": "keyword"},
                        "file_extension": {"type": "keyword"},
                        "upload_date": {"type": "date"},
                    }
                },
            },
        },
    )
    print(f"      Index template '{TEMPLATE_NAME}' created.")


def create_index(es: Elasticsearch):
    print(f"[4/6] Creating index '{INDEX_NAME}' ...")
    if es.indices.exists(index=INDEX_NAME):
        print(f"      Index '{INDEX_NAME}' already exists, skipping.")
        return
    es.indices.create(index=INDEX_NAME)
    print(f"      Index '{INDEX_NAME}' created.")


TOOL_ID = "file-semantic-search"
AGENT_ID = "file-search-agent"


def create_esql_tool():
    print("[5/6] Creating ES|QL tool for semantic file search ...")

    esql_query = (
        f"FROM {INDEX_NAME} "
        "| WHERE MATCH(semantic_content, ?query) "
        "| KEEP filename, semantic_content, attachment.content, attachment.title, attachment.content_type "
        "| LIMIT 10"
    )

    tool_body = {
        "id": TOOL_ID,
        "type": "esql",
        "description": (
            "Search through uploaded documents using semantic/natural-language search. "
            "Use this tool to find relevant file content based on a user's question."
        ),
        "tags": ["search", "files", "semantic"],
        "configuration": {
            "query": esql_query,
            "params": {
                "query": {
                    "type": "text",
                    "description": "The natural language search query to find relevant documents",
                }
            },
        },
    }

    resp = kibana_request("POST", "/api/agent_builder/tools", tool_body)
    if resp.status_code in (200, 201):
        print(f"      ES|QL tool '{TOOL_ID}' created.")
    elif resp.status_code == 409:
        print(f"      ES|QL tool '{TOOL_ID}' already exists, updating ...")
        del tool_body["id"]
        del tool_body["type"]
        resp = kibana_request("PUT", f"/api/agent_builder/tools/{TOOL_ID}", tool_body)
        if resp.status_code in (200, 201):
            print(f"      ES|QL tool '{TOOL_ID}' updated.")
        else:
            print(f"      Warning: Could not update tool: {resp.status_code} {resp.text}")
    else:
        print(f"      Warning: Could not create tool: {resp.status_code} {resp.text}")


def create_agent():
    print("[6/6] Creating Agent Builder agent 'File Search Agent' ...")

    agent_body = {
        "id": AGENT_ID,
        "name": "File Search Agent",
        "description": (
            "Searches uploaded files using semantic search powered by ELSER. "
            "Ask me anything about the content of your uploaded documents."
        ),
        "configuration": {
            "instructions": (
                "You are a helpful assistant that searches through uploaded documents to answer user questions. "
                f"Use the '{TOOL_ID}' tool to perform semantic search across the file-uploads index. "
                "Always cite the filename when presenting information from a document."
            ),
            "tools": [
                {"tool_ids": [TOOL_ID]}
            ],
        },
    }

    resp = kibana_request("POST", "/api/agent_builder/agents", agent_body)
    if resp.status_code in (200, 201):
        print(f"      Agent '{AGENT_ID}' created successfully.")
    elif resp.status_code == 409:
        print(f"      Agent '{AGENT_ID}' already exists, updating ...")
        body = {k: v for k, v in agent_body.items() if k not in ("id",)}
        resp = kibana_request("PUT", f"/api/agent_builder/agents/{AGENT_ID}", body)
        if resp.status_code in (200, 201):
            print(f"      Agent '{AGENT_ID}' updated.")
        else:
            print(f"      Warning: Could not update agent: {resp.status_code} {resp.text}")
    else:
        print(f"      Warning: Could not create agent: {resp.status_code} {resp.text}")


def main():
    print("=" * 60)
    print("Elasticsearch File Upload - Setup")
    print("=" * 60)
    print()

    es = get_es_client()

    info = es.info()
    print(f"Connected to Elasticsearch {info['version']['number']} at {ES_HOST}")
    print()

    ensure_inference_endpoint(es)
    create_ingest_pipeline(es)
    create_index_template(es)
    create_index(es)
    create_esql_tool()
    create_agent()

    print()
    print("=" * 60)
    print("Setup complete. Run upload.py to upload files.")
    print("=" * 60)


if __name__ == "__main__":
    main()
