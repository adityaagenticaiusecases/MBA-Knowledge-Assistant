
from pathlib import Path
import csv
from collections import Counter

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# Read-only permission: list and download files from your Drive.
SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]

# Project locations
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CREDENTIALS_DIR = PROJECT_ROOT / "credentials"
CLIENT_SECRET_FILE = CREDENTIALS_DIR / "credentials.json"
TOKEN_FILE = CREDENTIALS_DIR / "token.json"
INVENTORY_FILE = PROJECT_ROOT / "data" / "drive_inventory.csv"


def authenticate_google_drive():
    """Authenticate the user's Google account."""

    if not CLIENT_SECRET_FILE.exists():
        raise FileNotFoundError(
            f"OAuth credentials not found: {CLIENT_SECRET_FILE}"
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
                str(CLIENT_SECRET_FILE), SCOPES
            )
            creds = flow.run_local_server(
                port=0,
                access_type="offline",
                prompt="consent"
            )

        TOKEN_FILE.write_text(creds.to_json(), encoding="utf-8")

    service = build("drive", "v3", credentials=creds)
    return service


def get_all_drive_files(service):
    """Retrieve all non-trashed files accessible in the user's Drive."""

    all_files = []
    page_token = None

    while True:
        response = service.files().list(
            q="trashed = false",
            pageSize=1000,
            pageToken=page_token,
            orderBy="name",
            includeItemsFromAllDrives=True,
            supportsAllDrives=True,
            fields=(
                "nextPageToken,"
                "files(id,name,mimeType,modifiedTime,"
                "webViewLink,size,parents,driveId)"
            )
        ).execute()

        all_files.extend(response.get("files", []))
        page_token = response.get("nextPageToken")

        if not page_token:
            break

    return all_files


def save_inventory(files):
    """Save Drive file metadata to a CSV inventory."""

    INVENTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "id",
        "name",
        "mimeType",
        "modifiedTime",
        "webViewLink",
        "size",
        "parents",
        "driveId"
    ]

    with open(
        INVENTORY_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as csvfile:

        writer = csv.DictWriter(
            csvfile,
            fieldnames=fields,
            extrasaction="ignore"
        )

        writer.writeheader()

        for file in files:
            row = file.copy()
            row["parents"] = ",".join(row.get("parents", []))
            writer.writerow(row)


def main():
    print("\nConnecting to Google Drive...")

    try:
        service = authenticate_google_drive()

        print("Authentication successful!")
        print("\nFetching your Drive inventory...")

        files = get_all_drive_files(service)

        save_inventory(files)

        mime_counts = Counter(
            file.get("mimeType", "Unknown")
            for file in files
        )

        folders = sum(
            1 for file in files
            if file.get("mimeType") ==
            "application/vnd.google-apps.folder"
        )

        print("\n================================")
        print("GOOGLE DRIVE CONNECTION SUCCESS")
        print("================================")

        print(f"Total items found: {len(files)}")
        print(f"Folders found: {folders}")
        print(f"Other files found: {len(files) - folders}")

        print("\nFile type breakdown:")

        for mime_type, count in mime_counts.most_common():
            print(f"{mime_type}: {count}")

        print("\nInventory saved at:")
        print(INVENTORY_FILE)

        print("\nStage 2 Drive connection test completed.")

    except HttpError as error:
        print(f"\nGoogle Drive API error: {error}")

    except Exception as error:
        print(f"\nConnection failed: {error}")
        raise


if __name__ == "__main__":
    main()
