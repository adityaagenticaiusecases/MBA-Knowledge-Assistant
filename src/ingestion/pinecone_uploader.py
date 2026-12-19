
import os
import json
from pathlib import Path

from dotenv import load_dotenv
from pinecone import Pinecone

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

API_KEY = os.getenv("PINECONE_API_KEY")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "mba-knowledge-index")
NAMESPACE = "mba-documents"

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "mba_embeddings_clean.jsonl"
)

BATCH_SIZE = 50

if not API_KEY:
    raise ValueError("PINECONE_API_KEY missing in .env")

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Embedding file not found: {INPUT_FILE}")


# --------------------------------------------------
# CONNECT TO PINECONE
# --------------------------------------------------

pc = Pinecone(api_key=API_KEY)

index = pc.Index(INDEX_NAME)


# --------------------------------------------------
# LOAD AND UPLOAD VECTORS
# --------------------------------------------------

def load_records():

    records = []

    with open(INPUT_FILE, "r", encoding="utf-8") as file:

        for line in file:

            if line.strip():
                records.append(json.loads(line))

    return records


def upload_vectors():

    records = load_records()

    print("\nPINECONE MBA KNOWLEDGE UPLOADER")
    print("--------------------------------")
    print("Index:", INDEX_NAME)
    print("Namespace:", NAMESPACE)
    print("Total records:", len(records))

    stats = index.describe_index_stats()

    dimension = stats.dimension

    if dimension != 1536:
        raise ValueError(
            f"Index dimension mismatch. Expected 1536, got {dimension}"
        )

    uploaded = 0

    for start in range(0, len(records), BATCH_SIZE):

        batch = records[start:start + BATCH_SIZE]

        vectors = []

        for record in batch:

            vector = {
                "id": record["chunk_id"],
                "values": record["embedding"],
                "metadata": {
                    "source_file": str(record["source_file"]),
                    "file_type": str(record["file_type"]),
                    "location": str(record["location"]),
                    "chunk_index": int(record["chunk_index"]),
                    "word_count": int(record["word_count"]),
                    "text": str(record["text"])
                }
            }

            vectors.append(vector)

        index.upsert(
            vectors=vectors,
            namespace=NAMESPACE
        )

        uploaded += len(vectors)

        print(
            f"Uploaded {uploaded}/{len(records)} vectors"
        )

    print("\nUpload requests completed.")
    print("Verifying Pinecone vector count...")

    # Allow the vector index to reflect recent upserts.
    import time
    time.sleep(5)

    final_stats = index.describe_index_stats()

    namespace_stats = (
        final_stats.namespaces.get(NAMESPACE)
    )

    final_count = (
        namespace_stats.vector_count
        if namespace_stats else 0
    )

    print("Pinecone namespace vector count:", final_count)

    if final_count >= len(records):
        print("\nSUCCESS: All expected vectors are present.")
    else:
        print("\nWARNING: Vector count is lower than expected.")
        print("Check Pinecone indexing and retry verification.")


if __name__ == "__main__":
    upload_vectors()

