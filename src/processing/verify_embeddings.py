
import json
import math
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

CHUNKS_FILE = BASE_DIR / "data" / "processed" / "mba_chunks.jsonl"
EMBEDDINGS_FILE = BASE_DIR / "data" / "processed" / "mba_embeddings_clean.jsonl"

EXPECTED_DIMENSIONS = 1536
EXPECTED_MODEL = "gemini-embedding-001"


def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if line.strip():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON at {path.name}, line {line_number}: {error}"
                    )
    return records


def main():
    print("\nMBA KNOWLEDGE ASSISTANT")
    print("EMBEDDING VERIFICATION")
    print("=" * 40)

    chunks = load_jsonl(CHUNKS_FILE)
    embeddings = load_jsonl(EMBEDDINGS_FILE)

    chunk_ids = [item.get("chunk_id") for item in chunks]
    embedding_ids = [item.get("chunk_id") for item in embeddings]

    chunk_set = set(chunk_ids)
    embedding_set = set(embedding_ids)

    duplicate_chunks = len(chunk_ids) - len(chunk_set)
    duplicate_embeddings = len(embedding_ids) - len(embedding_set)

    missing_ids = chunk_set - embedding_set
    extra_ids = embedding_set - chunk_set

    invalid_vectors = 0
    wrong_dimensions = 0
    wrong_models = 0
    missing_metadata = 0

    for record in embeddings:
        vector = record.get("embedding")

        if not isinstance(vector, list):
            invalid_vectors += 1
            continue

        if len(vector) != EXPECTED_DIMENSIONS:
            wrong_dimensions += 1
            continue

        if not all(
            isinstance(value, (int, float))
            and math.isfinite(value)
            for value in vector
        ):
            invalid_vectors += 1

        if record.get("embedding_model") != EXPECTED_MODEL:
            wrong_models += 1

        if not all(record.get(field) is not None for field in [
            "source_file", "file_type", "location", "text"
        ]):
            missing_metadata += 1

    print("Total chunks:", len(chunks))
    print("Total embedding records:", len(embeddings))
    print("Unique chunk IDs:", len(chunk_set))
    print("Unique embedding IDs:", len(embedding_set))
    print("Duplicate chunk IDs:", duplicate_chunks)
    print("Duplicate embedding IDs:", duplicate_embeddings)
    print("Missing embeddings:", len(missing_ids))
    print("Extra embeddings:", len(extra_ids))
    print("Wrong dimensions:", wrong_dimensions)
    print("Invalid vectors:", invalid_vectors)
    print("Wrong embedding model:", wrong_models)
    print("Records with missing metadata:", missing_metadata)

    passed = (
        len(chunks) == 4511
        and len(embeddings) == 4511
        and duplicate_chunks == 0
        and duplicate_embeddings == 0
        and not missing_ids
        and not extra_ids
        and wrong_dimensions == 0
        and invalid_vectors == 0
        and wrong_models == 0
        and missing_metadata == 0
    )

    print("\n" + "=" * 40)

    if passed:
        print("SUCCESS: ALL EMBEDDINGS VERIFIED.")
        print("Ready for Pinecone upload.")
    else:
        print("VERIFICATION FAILED.")
        print("Do not upload until the issues are resolved.")


if __name__ == "__main__":
    main()
