
import csv
import json
import traceback
from pathlib import Path

import fitz
from docx import Document
from pptx import Presentation
from openpyxl import load_workbook


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw"

MANIFEST_FILE = (
    BASE_DIR / "data" / "manifests"
    / "drive_download_manifest.csv"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_JSONL = OUTPUT_DIR / "extracted_documents.jsonl"

REPORT_FILE = OUTPUT_DIR / "extraction_report.csv"


# ==================================================
# 2. HELPER FUNCTIONS
# ==================================================

def clean_text(text):
    """Clean extracted text without removing meaningful content."""

    if not text:
        return ""

    lines = [line.strip() for line in text.splitlines()]

    lines = [line for line in lines if line]

    return "\n".join(lines)


def save_record(records, source_file, file_type, location, text):
    """Save one extracted content record."""

    text = clean_text(text)

    if not text:
        return

    records.append({
        "source_file": source_file,
        "file_type": file_type,
        "location": location,
        "text": text
    })


# ==================================================
# 3. PDF EXTRACTION
# ==================================================

def extract_pdf(file_path, records):

    pdf = fitz.open(file_path)

    try:
        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text")

            save_record(
                records,
                file_path.name,
                "PDF",
                f"Page {page_number}",
                text
            )

    finally:
        pdf.close()


# ==================================================
# 4. WORD DOCUMENT EXTRACTION
# ==================================================

def extract_docx(file_path, records):

    document = Document(file_path)

    content = []

    # Extract paragraphs
    for paragraph in document.paragraphs:

        if paragraph.text.strip():
            content.append(paragraph.text)

    # Extract tables
    for table_number, table in enumerate(
        document.tables, start=1
    ):

        content.append(f"\nTABLE {table_number}")

        for row in table.rows:

            row_values = [
                cell.text.strip()
                for cell in row.cells
            ]

            content.append(" | ".join(row_values))

    save_record(
        records,
        file_path.name,
        "DOCX",
        "Document",
        "\n".join(content)
    )


# ==================================================
# 5. POWERPOINT EXTRACTION
# ==================================================

def extract_pptx(file_path, records):

    presentation = Presentation(file_path)

    for slide_number, slide in enumerate(
        presentation.slides, start=1
    ):

        slide_content = []

        for shape in slide.shapes:

            # Text boxes
            if shape.has_text_frame:

                if shape.text.strip():
                    slide_content.append(shape.text)

            # Tables
            if shape.has_table:

                for row in shape.table.rows:

                    values = [
                        cell.text.strip()
                        for cell in row.cells
                    ]

                    slide_content.append(
                        " | ".join(values)
                    )

        save_record(
            records,
            file_path.name,
            "PPTX",
            f"Slide {slide_number}",
            "\n".join(slide_content)
        )


# ==================================================
# 6. EXCEL EXTRACTION
# ==================================================

def extract_xlsx(file_path, records):

    workbook = load_workbook(
        file_path,
        read_only=True,
        data_only=True
    )

    try:
        for sheet in workbook.worksheets:

            sheet_content = []

            for row in sheet.iter_rows(values_only=True):

                values = [
                    str(value).strip()
                    if value is not None else ""
                    for value in row
                ]

                # Ignore completely empty rows
                if any(values):

                    sheet_content.append(
                        " | ".join(values)
                    )

            save_record(
                records,
                file_path.name,
                "XLSX",
                f"Sheet: {sheet.title}",
                "\n".join(sheet_content)
            )

    finally:
        workbook.close()


# ==================================================
# 7. CSV EXTRACTION
# ==================================================

def extract_csv(file_path, records):

    content = []

    with open(
        file_path,
        "r",
        encoding="utf-8-sig",
        errors="replace",
        newline=""
    ) as csv_file:

        reader = csv.reader(csv_file)

        for row in reader:

            if any(str(value).strip() for value in row):

                content.append(
                    " | ".join(str(value) for value in row)
                )

    save_record(
        records,
        file_path.name,
        "CSV",
        "CSV data",
        "\n".join(content)
    )


# ==================================================
# 8. TEXT AND MARKDOWN EXTRACTION
# ==================================================

def extract_text_file(file_path, records):

    text = file_path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )

    save_record(
        records,
        file_path.name,
        file_path.suffix.upper().replace(".", ""),
        "Document",
        text
    )


# ==================================================
# 9. PROCESS ONE FILE
# ==================================================

def process_file(file_path):

    records = []

    extension = file_path.suffix.lower()

    if extension == ".pdf":

        extract_pdf(file_path, records)

    elif extension == ".docx":

        extract_docx(file_path, records)

    elif extension == ".pptx":

        extract_pptx(file_path, records)

    elif extension == ".xlsx":

        extract_xlsx(file_path, records)

    elif extension == ".csv":

        extract_csv(file_path, records)

    elif extension in [".txt", ".md"]:

        extract_text_file(file_path, records)

    else:

        raise ValueError(
            f"Unsupported file extension: {extension}"
        )

    return records


# ==================================================
# 10. LOAD DOWNLOADED FILES FROM MANIFEST
# ==================================================

def load_manifest():

    if not MANIFEST_FILE.exists():

        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_FILE}"
        )

    files = []

    with open(
        MANIFEST_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as csv_file:

        reader = csv.DictReader(csv_file)

        for row in reader:

            if row.get("status") not in [
                "DOWNLOADED",
                "ALREADY_EXISTS"
            ]:
                continue

            local_path = row.get("local_path", "").strip()

            if not local_path:
                continue

            file_path = Path(local_path)

            if not file_path.is_absolute():
                file_path = BASE_DIR / file_path

            if file_path.exists():

                files.append(file_path)

            else:

                print(
                    f"WARNING: File not found: {file_path}"
                )

    return files


# ==================================================
# 11. MAIN EXTRACTION PROCESS
# ==================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n====================================")
    print("MBA DOCUMENT EXTRACTION ENGINE")
    print("====================================")

    print("\nLoading download manifest...")

    files = load_manifest()

    print(f"Files available for extraction: {len(files)}")

    all_records = []

    report_rows = []

    for index, file_path in enumerate(files, start=1):

        print(
            f"\n[{index}/{len(files)}] "
            f"Processing: {file_path.name}"
        )

        try:

            records = process_file(file_path)

            all_records.extend(records)

            if records:

                status = "SUCCESS"

            else:

                status = "EMPTY"

            note = ""

            print(
                f"    Extracted records: {len(records)}"
            )

        except Exception as error:

            status = "ERROR"

            note = str(error)

            print(f"    ERROR: {note}")

            traceback.print_exc()

            records = []

        report_rows.append({

            "file_name": file_path.name,

            "file_type": file_path.suffix.lower(),

            "status": status,

            "extracted_records": len(records),

            "note": note

        })

    # Save extracted content in JSONL format
    with open(
        OUTPUT_JSONL,
        "w",
        encoding="utf-8"
    ) as output_file:

        for record in all_records:

            output_file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                ) + "\n"
            )

    # Save extraction report
    with open(
        REPORT_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as report_file:

        fieldnames = [
            "file_name",
            "file_type",
            "status",
            "extracted_records",
            "note"
        ]

        writer = csv.DictWriter(
            report_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(report_rows)

    # Final statistics
    successful = sum(
        1 for row in report_rows
        if row["status"] == "SUCCESS"
    )

    empty = sum(
        1 for row in report_rows
        if row["status"] == "EMPTY"
    )

    errors = sum(
        1 for row in report_rows
        if row["status"] == "ERROR"
    )

    print("\n====================================")
    print("EXTRACTION SUMMARY")
    print("====================================")

    print(f"Files processed: {len(files)}")

    print(f"Successful files: {successful}")

    print(f"Empty files: {empty}")

    print(f"Failed files: {errors}")

    print(f"Extracted records: {len(all_records)}")

    print("\nExtracted data saved at:")

    print(OUTPUT_JSONL)

    print("\nExtraction report saved at:")

    print(REPORT_FILE)

    print("\nStage 4 completed.")


if __name__ == "__main__":
    main()
