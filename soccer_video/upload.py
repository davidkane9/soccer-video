"""Upload videos to YouTube and remember what was uploaded."""

from __future__ import annotations

import json
from pathlib import Path

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def _credentials(client_secret: str, token: str):
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    creds = None
    if Path(token).exists():
        creds = Credentials.from_authorized_user_file(token, SCOPES)
    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except Exception:
            creds = None  # refresh token no longer accepted; sign in again
    if not creds or not creds.valid:
        if not Path(client_secret).exists():
            raise SystemExit(f"{client_secret} not found. See 'YouTube setup' in README.md.")
        flow = InstalledAppFlow.from_client_secrets_file(client_secret, SCOPES)
        creds = flow.run_local_server(port=0)
    Path(token).write_text(creds.to_json())
    return creds


def upload(path: Path, title: str, description: str, cfg: dict) -> str:
    """Upload one file and return its YouTube video id."""
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    y = cfg["youtube"]
    youtube = build("youtube", "v3", credentials=_credentials(y["client_secret"], y["token"]))
    body = {
        "snippet": {"title": title[:100], "description": description, "categoryId": str(y["category_id"])},
        "status": {"privacyStatus": y["privacy"], "selfDeclaredMadeForKids": False},
    }
    media = MediaFileUpload(str(path), chunksize=16 * 1024 * 1024, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        status, response = request.next_chunk(num_retries=5)
        if status:
            print(f"  upload {path.name}: {status.progress():.0%}", flush=True)
    return response["id"]


def upload_all(out_dir: Path, videos: dict[str, tuple[Path, str]], description: str, cfg: dict) -> dict:
    """Upload each video once; ids are kept in uploads.json so a re-run skips them."""
    record_path = out_dir / "uploads.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    for key, (path, title) in videos.items():
        if not path.exists():
            continue
        stamp = path.stat().st_mtime
        if key in record and record[key].get("mtime") == stamp:
            print(f"{path.name} already uploaded: https://youtu.be/{record[key]['id']}")
            continue
        video_id = upload(path, title, description, cfg)
        record[key] = {"id": video_id, "mtime": stamp, "title": title}
        record_path.write_text(json.dumps(record, indent=2))
        print(f"Uploaded {path.name}: https://youtu.be/{video_id}")
    return record
