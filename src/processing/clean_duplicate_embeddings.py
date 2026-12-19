
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "processed" / "mba_embeddings.jsonl"

OUTPUT_FILE = BASE_DIR / "data" / "processed" / "mba_embeddings_clean.jsonl"


def main():

    records_by_id = {}
    duplicate_count = 0
    conflicting_ids = []

    with open(INPUT_FILE, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            record = json.loads(line)
            chunk_id = record.get("chunk_id")

            if not chunk_id:
                raise ValueError(
                    f"Missing chunk_id at line {line_number}"
                )

            if chunk_id not in records_by_id:

                records_by_id[chunk_id] = record

            else:

                duplicate_count += 1

                # Only remove a duplicate if the entire record
                # is identical to the previously saved record.
                if record != records_by_id[chunk_id]:

                    conflicting_ids.append(chunk_id)

    print("\nDUPLICATE AUDIT")
    print("--------------------------")
    print("Original unique records:", len(records_by_id))
    print("Duplicate records:", duplicate_count)
    print("Conflicting chunk IDs:", len(set(conflicting_ids)))

    if conflicting_ids:

        print("\nWARNING: Some duplicate records contain different data.")
        print("No cleaned file has been created.")

        for chunk_id in sorted(set(conflicting_ids)):
            print("Conflict:", chunk_id)

        return

    # Write a separate clean file. Original remains untouched.
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        for record in records_by_id.values():

            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    print("\nCLEANING SUCCESSFUL")
    print("--------------------------")
    print("Clean records:", len(records_by_id))
    print("Output file:", OUTPUT_FILE.name)
    print("Original file preserved.")


if __name__ == "__main__":
    main()
