
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

MODEL = "gemini-embedding-001"
DIMENSION = 1536
BATCH_SIZE = 10

CHUNKS_FILE = Path("data/processed/mba_chunks.jsonl")
OUTPUT_FILE = Path("data/processed/mba_embeddings.jsonl")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY missing in .env")

if not CHUNKS_FILE.exists():
    raise FileNotFoundError(f"Missing file: {CHUNKS_FILE}")

client = genai.Client(api_key=API_KEY)

# --------------------------------------------------
# LOAD CHUNKS
# --------------------------------------------------

print("\nLoading MBA chunks...")

chunks = []

with CHUNKS_FILE.open("r", encoding="utf-8") as file:
    for line in file:
        if line.strip():
            chunks.append(json.loads(line))

print("Total chunks:", len(chunks))

# --------------------------------------------------
# LOAD EXISTING EMBEDDINGS
# --------------------------------------------------

completed_ids = set()

if OUTPUT_FILE.exists():

    with OUTPUT_FILE.open("r", encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)

            vector = record.get("embedding", [])

            if len(vector) != DIMENSION:
                raise ValueError(
                    f"Existing embedding has invalid dimensions: "
                    f"{record.get('chunk_id')}"
                )

            if record.get("embedding_model") != MODEL:
                raise ValueError(
                    "Existing embeddings use a different model. "
                    "Do not mix embedding models in one Pinecone index."
                )

            completed_ids.add(record["chunk_id"])

print("Already completed:", len(completed_ids))

remaining = [
    chunk for chunk in chunks
    if chunk["chunk_id"] not in completed_ids
]

print("Remaining chunks:", len(remaining))

if not remaining:
    print("\nAll chunks already have embeddings.")
    raise SystemExit(0)

# --------------------------------------------------
# PROCESS BATCHES
# --------------------------------------------------

success_count = 0
failed = False

for start in range(0, len(remaining), BATCH_SIZE):

    batch = remaining[start:start + BATCH_SIZE]
    batch_number = start // BATCH_SIZE + 1

    texts = [item["text"] for item in batch]

    print(
        f"\nBatch {batch_number}: "
        f"processing {len(batch)} chunks..."
    )

    response = None

    for attempt in range(1, 4):

        try:

            response = client.models.embed_content(
                model=MODEL,
                contents=texts,
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dimensionality=DIMENSION
                )
            )

            break

        except Exception as error:

            error_text = str(error)

            print(f"Attempt {attempt} failed: {error_text[:500]}")

            if (
                "429" in error_text
                or "RESOURCE_EXHAUSTED" in error_text
                or "quota" in error_text.lower()
            ):
                print(
                    "\nGemini quota limit reached. "
                    "Stopping safely."
                )
                failed = True
                break

            if attempt < 3:
                time.sleep(5 * attempt)

    if failed:
        break

    if response is None:
        print("Batch failed after retries. Stopping.")
        break

    embeddings = response.embeddings

    if len(embeddings) != len(batch):
        raise ValueError(
            "Embedding count does not match batch size."
        )

    # Save successful batch immediately.
    with OUTPUT_FILE.open("a", encoding="utf-8") as file:

        for chunk, embedding in zip(batch, embeddings):

            vector = embedding.values

            if len(vector) != DIMENSION:
                raise ValueError(
                    f"Invalid vector dimensions for {chunk['chunk_id']}"
                )

            record = {
                **chunk,
                "embedding_model": MODEL,
                "embedding_dimensions": DIMENSION,
                "embedding": vector
            }

            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

        file.flush()

    success_count += len(batch)

    print(
        f"Batch saved successfully. "
        f"New embeddings: {success_count}"
    )

    # Small pause between requests.
    time.sleep(1)

# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n--------------------------------")
print("EMBEDDING PROCESS SUMMARY")
print("--------------------------------")

print("Previously completed:", len(completed_ids))
print("Newly completed:", success_count)
print("Total saved:", len(completed_ids) + success_count)
print("Remaining:", len(remaining) - success_count)

if failed:
    print("\nStopped because of API quota.")
else:
    print("\nProcessing session completed.")

print("--------------------------------")
