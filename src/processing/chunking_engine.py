
import json
import hashlib
import csv
from pathlib import Path


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "extracted_documents.jsonl"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_FILE = OUTPUT_DIR / "mba_chunks.jsonl"

REPORT_FILE = OUTPUT_DIR / "chunking_report.csv"

CHUNK_SIZE = 1000       # Maximum words per chunk
CHUNK_OVERLAP = 150     # Words repeated between adjacent chunks


# ==================================================
# 2. TEXT CHUNKING FUNCTION
# ==================================================

def split_into_chunks(text):

    words = text.split()

    if not words:
        return []

    chunks = []

    start = 0

    while start < len(words):

        end = min(start + CHUNK_SIZE, len(words))

        chunk_words = words[start:end]

        chunk_text = " ".join(chunk_words)

        chunks.append(chunk_text)

        if end == len(words):
            break

        start = end - CHUNK_OVERLAP

    return chunks


# ==================================================
# 3. GENERATE UNIQUE CHUNK ID
# ==================================================

def generate_chunk_id(source, location, index, text):

    raw_id = f"{source}|{location}|{index}|{text}"

    return hashlib.sha256(
        raw_id.encode("utf-8")
    ).hexdigest()[:20]


# ==================================================
# 4. PROCESS ONE EXTRACTED RECORD
# ==================================================

def process_record(record):

    source_file = record.get("source_file", "Unknown")

    file_type = record.get("file_type", "Unknown")

    location = record.get("location", "Unknown")

    text = record.get("text", "").strip()

    if not text:
        return []

    text_chunks = split_into_chunks(text)

    processed_chunks = []

    for index, chunk_text in enumerate(text_chunks, start=1):

        chunk_id = generate_chunk_id(
            source_file,
            location,
            index,
            chunk_text
        )

        chunk = {
            "chunk_id": chunk_id,
            "source_file": source_file,
            "file_type": file_type,
            "location": location,
            "chunk_index": index,
            "word_count": len(chunk_text.split()),
            "text": chunk_text
        }

        processed_chunks.append(chunk)

    return processed_chunks


# ==================================================
# 5. MAIN CHUNKING PROCESS
# ==================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Stage 4 output not found: {INPUT_FILE}. "
            "Run document_extractor.py first."
        )

    print("\n====================================")
    print("MBA INTELLIGENT CHUNKING ENGINE")
    print("====================================")

    print(f"\nChunk size: {CHUNK_SIZE} words")
    print(f"Overlap: {CHUNK_OVERLAP} words")

    all_chunks = []

    records_processed = 0

    records_empty = 0

    with open(
        INPUT_FILE,
        "r",
        encoding="utf-8"
    ) as input_file:

        for line_number, line in enumerate(input_file, start=1):

            if not line.strip():
                continue

            try:

                record = json.loads(line)

                records_processed += 1

                chunks = process_record(record)

                if not chunks:
                    records_empty += 1

                all_chunks.extend(chunks)

            except json.JSONDecodeError as error:

                print(
                    f"Invalid JSON on line {line_number}: {error}"
                )

    # Save all chunks
    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as output_file:

        for chunk in all_chunks:

            output_file.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False
                ) + "\n"
            )

    # Generate report
    with open(
        REPORT_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as report_file:

        fieldnames = [
            "chunk_id",
            "source_file",
            "file_type",
            "location",
            "chunk_index",
            "word_count"
        ]

        writer = csv.DictWriter(
            report_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for chunk in all_chunks:

            writer.writerow({
                key: chunk[key]
                for key in fieldnames
            })

    # Summary
    total_words = sum(
        chunk["word_count"]
        for chunk in all_chunks
    )

    print("\n====================================")
    print("CHUNKING SUMMARY")
    print("====================================")

    print(f"Records processed: {records_processed}")

    print(f"Empty records: {records_empty}")

    print(f"Total chunks created: {len(all_chunks)}")

    print(f"Total words in chunks: {total_words}")

    print(f"\nChunk data saved at:\n{OUTPUT_FILE}")

    print(f"\nChunk report saved at:\n{REPORT_FILE}")

    print("\nStage 5 completed.")


if __name__ == "__main__":
    main()
