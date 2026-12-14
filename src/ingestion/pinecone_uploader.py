
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "mba-knowledge-index")

DIMENSION = 1536
METRIC = "cosine"
CLOUD = "aws"
REGION = "us-east-1"

INPUT_FILE = Path("data/processed/mba_embeddings.jsonl")

# --------------------------------------------------
# VALIDATE CONFIGURATION
# --------------------------------------------------

if not API_KEY:
    raise ValueError(
        "PINECONE_API_KEY is missing. Check your project .env file."
    )

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Embeddings file not found: {INPUT_FILE}"
    )

# --------------------------------------------------
# CONNECT TO PINECONE
# --------------------------------------------------

print("\nConnecting to Pinecone...")

pc = Pinecone(api_key=API_KEY)

existing_indexes = pc.list_indexes().names()

# Create the index only if it does not already exist.
if INDEX_NAME not in existing_indexes:
    print(f"Creating index: {INDEX_NAME}")

    pc.create_index(
        name=INDEX_NAME,
        dimension=DIMENSION,
        metric=METRIC,
        spec=ServerlessSpec(
            cloud=CLOUD,
            region=REGION
        )
    )

    print("Index creation requested.")
else:
    print(f"Index already exists: {INDEX_NAME}")

# Wait until the index is ready.
while True:
    description = pc.describe_index(INDEX_NAME)

    if description.status["ready"]:
        break

    print("Waiting for Pinecone index...")
    time.sleep(5)

if description.dimension != DIMENSION:
    raise ValueError(
        f"Index dimension is {description.dimension}, "
        f"but Gemini embeddings require {DIMENSION}. "
        "Do not upload until the dimensions match."
    )

index = pc.Index(INDEX_NAME)

print("Pinecone index is ready.")

# --------------------------------------------------
# READ GEMINI EMBEDDINGS
# --------------------------------------------------

print("\nReading Gemini embeddings...")

records = []

with INPUT_FILE.open("r", encoding="utf-8") as file:
    for line_number, line in enumerate(file, start=1):
        if not line.strip():
            continue

        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"Invalid JSON on line {line_number}: {error}"
            )

        # Accept common vector field names.
        vector = (
            record.get("embedding")
            or record.get("vector")
            or record.get("values")
        )

        if not isinstance(vector, list):
            raise ValueError(
                f"No embedding vector found on line {line_number}. "
                f"Available fields: {list(record.keys())}"
            )

        if len(vector) != DIMENSION:
            raise ValueError(
                f"Line {line_number} has {len(vector)} dimensions; "
                f"expected {DIMENSION}."
            )

        chunk_id = (
            record.get("chunk_id")
            or record.get("id")
        )

        if not chunk_id:
            raise ValueError(
                f"Missing chunk ID on line {line_number}."
            )

        # Keep useful source information and the chunk text
        # so the chatbot can cite and display retrieved passages.
        metadata = {}

        for key in [
            "source_file",
            "file_type",
            "location",
            "chunk_index",
            "word_count",
            "text"
        ]:
            value = record.get(key)

            if value is not None and isinstance(
                value, (str, int, float, bool)
            ):
                metadata[key] = value

        records.append({
            "id": str(chunk_id),
            "values": [float(value) for value in vector],
            "metadata": metadata
        })

if not records:
    raise ValueError("No valid embedding records were found.")

print(f"Total embeddings loaded: {len(records)}")

# --------------------------------------------------
# UPLOAD VECTORS
# --------------------------------------------------

print("\nUploading vectors to Pinecone...")
print("Please keep this terminal open until upload finishes.")

response = index.upsert(
    vectors=records,
    namespace="mba-documents",
    batch_size=50,
    max_concurrency=2,
    show_progress=True
)

print("\nUpload request completed.")

# --------------------------------------------------
# VERIFY UPLOAD
# --------------------------------------------------

time.sleep(3)

stats = index.describe_index_stats()

print("\n--------------------------------")
print("PINECONE UPLOAD SUMMARY")
print("--------------------------------")
print(f"Index name: {INDEX_NAME}")
print(f"Dimension: {DIMENSION}")
print(f"Namespace: mba-documents")
print(f"Uploaded in this run: {len(records)}")
print(f"Total vectors in index: {stats.total_vector_count}")
print("--------------------------------")

print("\nStage 7 completed successfully.")
