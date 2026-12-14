
import csv
import re
from pathlib import Path

from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

CREDENTIALS_FILE = BASE_DIR / "credentials" / "credentials.json"
TOKEN_FILE = BASE_DIR / "credentials" / "token.json"

DOWNLOAD_DIR = BASE_DIR / "data" / "raw"
MANIFEST_DIR = BASE_DIR / "data" / "manifests"
MANIFEST_FILE = MANIFEST_DIR / "drive_download_manifest.csv"

# YOUR SELECTED GOOGLE DRIVE FOLDER
ROOT_FOLDER_ID = "1DOEW1F-4FyS7HVz_dEoQ687MFKVF50AP"

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

# Google Workspace export formats
EXPORT_FORMATS = {
    "application/vnd.google-apps.document": (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".docx"
    ),
    "application/vnd.google-apps.presentation": (
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ".pptx"
    ),
    "application/vnd.google-apps.spreadsheet": (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".xlsx"
    ),
    "application/vnd.google-apps.drawing": (
        "application/pdf",
        ".pdf"
    )
}

FOLDER_MIME_TYPE = "application/vnd.google-apps.folder"


# ==================================================
# 2. GOOGLE DRIVE AUTHENTICATION
# ==================================================

def authenticate():

    if not CREDENTIALS_FILE.exists():
        raise FileNotFoundError(
            f"Credentials not found: {CREDENTIALS_FILE}"
        )

    creds = None

    if TOKEN_FILE.exists():
        creds = Credentials.from_authorized_user_file(
            str(TOKEN_FILE), SCOPES
        )

    if not creds or not creds.valid:

        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())

        else:
            flow = InstalledAppFlow.from_client_secrets_file(
                str(CREDENTIALS_FILE), SCOPES
            )

            creds = flow.run_local_server(
                port=0,
                access_type="offline",
                prompt="consent"
            )

        TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)

        TOKEN_FILE.write_text(
            creds.to_json(),
            encoding="utf-8"
        )

    return build(
        "drive",
        "v3",
        credentials=creds
    )


# ==================================================
# 3. CLEAN FILE NAMES
# ==================================================

def clean_filename(name):

    name = re.sub(r'[<>:"/\\|?*]', "_", name)

    name = name.strip().strip(".")

    return name[:150] or "unnamed_file"


# ==================================================
# 4. VERIFY SELECTED FOLDER
# ==================================================

def verify_root_folder(service):

    folder = service.files().get(
        fileId=ROOT_FOLDER_ID,
        fields="id,name,mimeType",
        supportsAllDrives=True
    ).execute()

    if folder.get("mimeType") != FOLDER_MIME_TYPE:
        raise ValueError(
            "The supplied Google Drive ID is not a folder."
        )

    print(f"\nSelected folder: {folder['name']}")
    print(f"Folder ID: {ROOT_FOLDER_ID}")

    return folder


# ==================================================
# 5. GET FILES ONLY FROM SELECTED FOLDER TREE
# ==================================================

def get_all_files(service, root_folder_id):

    all_files = []

    folders_to_check = [root_folder_id]

    visited_folders = set()

    while folders_to_check:

        current_folder = folders_to_check.pop()

        if current_folder in visited_folders:
            continue

        visited_folders.add(current_folder)

        page_token = None

        while True:

            response = service.files().list(
                q=f"'{current_folder}' in parents and trashed = false",
                pageSize=1000,
                pageToken=page_token,
                includeItemsFromAllDrives=True,
                supportsAllDrives=True,
                fields=(
                    "nextPageToken,files("
                    "id,name,mimeType,modifiedTime,size,webViewLink)"
                )
            ).execute()

            for file in response.get("files", []):

                all_files.append(file)

                # Add nested folders for recursive scanning
                if file.get("mimeType") == FOLDER_MIME_TYPE:

                    folders_to_check.append(file["id"])

            page_token = response.get("nextPageToken")

            if not page_token:
                break

    return all_files


# ==================================================
# 6. DOWNLOAD OR EXPORT A FILE
# ==================================================

def download_file(service, file):

    file_id = file["id"]

    file_name = file.get("name", "unnamed_file")

    mime_type = file.get("mimeType", "")

    # Skip folders
    if mime_type == FOLDER_MIME_TYPE:
        return "SKIPPED", "", "Folder"

    # Skip shortcuts for now
    if mime_type == "application/vnd.google-apps.shortcut":
        return "SKIPPED", "", "Google Drive shortcut"

    safe_name = clean_filename(file_name)

    # Export Google Docs, Slides, Sheets and Drawings
    if mime_type in EXPORT_FORMATS:

        export_mime, extension = EXPORT_FORMATS[mime_type]

        output_name = f"{file_id}_{safe_name}{extension}"

        output_path = DOWNLOAD_DIR / output_name

        if output_path.exists():
            return "ALREADY_EXISTS", str(output_path), ""

        content = service.files().export_media(
            fileId=file_id,
            mimeType=export_mime
        ).execute()

        output_path.write_bytes(content)

        return "DOWNLOADED", str(output_path), ""

    # Skip unsupported Google-native formats
    if mime_type.startswith("application/vnd.google-apps."):

        return (
            "SKIPPED",
            "",
            f"Unsupported Google format: {mime_type}"
        )

    # Download normal uploaded files
    if not Path(safe_name).suffix:
        safe_name += ".bin"

    output_name = f"{file_id}_{safe_name}"

    output_path = DOWNLOAD_DIR / output_name

    if output_path.exists():
        return "ALREADY_EXISTS", str(output_path), ""

    request = service.files().get_media(
        fileId=file_id,
        supportsAllDrives=True
    )

    with open(output_path, "wb") as file_handle:

        downloader = MediaIoBaseDownload(
            file_handle,
            request
        )

        done = False

        while not done:

            status, done = downloader.next_chunk()

            if status:
                print(
                    f"    Progress: {int(status.progress() * 100)}%",
                    end="\r"
                )

    return "DOWNLOADED", str(output_path), ""


# ==================================================
# 7. MAIN PROCESS
# ==================================================

def main():

    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    print("\nConnecting to Google Drive...")

    service = authenticate()

    # Verify the selected folder
    root_folder = verify_root_folder(service)

    print("\nScanning ONLY the selected folder and its subfolders...")

    files = get_all_files(
        service,
        ROOT_FOLDER_ID
    )

    print(f"\nTotal items found: {len(files)}")

    print("\nStarting downloads...\n")

    manifest_rows = []

    for index, file in enumerate(files, start=1):

        name = file.get("name", "Unnamed")

        print(f"[{index}/{len(files)}] {name}")

        try:

            status, local_path, note = download_file(
                service,
                file
            )

        except Exception as error:

            status = "ERROR"

            local_path = ""

            note = str(error)

            print(f"    ERROR: {note}")

        manifest_rows.append({

            "file_id": file.get("id", ""),

            "file_name": name,

            "mime_type": file.get("mimeType", ""),

            "modified_time": file.get("modifiedTime", ""),

            "size_bytes": file.get("size", ""),

            "status": status,

            "local_path": local_path,

            "drive_link": file.get("webViewLink", ""),

            "note": note

        })

    # Save download manifest
    fieldnames = [
        "file_id",
        "file_name",
        "mime_type",
        "modified_time",
        "size_bytes",
        "status",
        "local_path",
        "drive_link",
        "note"
    ]

    with open(
        MANIFEST_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        writer.writerows(manifest_rows)

    # Summary
    downloaded = sum(
        1 for row in manifest_rows
        if row["status"] == "DOWNLOADED"
    )

    existing = sum(
        1 for row in manifest_rows
        if row["status"] == "ALREADY_EXISTS"
    )

    skipped = sum(
        1 for row in manifest_rows
        if row["status"] == "SKIPPED"
    )

    errors = sum(
        1 for row in manifest_rows
        if row["status"] == "ERROR"
    )

    print("\n===================================")

    print("MBA FOLDER DOWNLOAD SUMMARY")

    print("===================================")

    print(f"Selected folder: {root_folder['name']}")

    print(f"Total items: {len(files)}")

    print(f"Downloaded: {downloaded}")

    print(f"Already downloaded: {existing}")

    print(f"Skipped: {skipped}")

    print(f"Errors: {errors}")

    print("\nDownload location:")

    print(DOWNLOAD_DIR)

    print("\nManifest location:")

    print(MANIFEST_FILE)

    print("\nStage 3 download process completed.")


if __name__ == "__main__":
    main()
