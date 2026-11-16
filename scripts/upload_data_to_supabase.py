"""Upload the existing local data directory to the configured Supabase bucket."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.storage import storage


SUPPORTED_SUFFIXES = {".json", ".csv", ".parquet", ".joblib"}
SKIPPED_NAMES = {"__pycache__", ".pytest_cache", ".git", ".venv", "venv", "node_modules"}


def should_skip(path: Path) -> bool:
    if any(part in SKIPPED_NAMES for part in path.parts):
        return True
    if path.name.startswith("."):
        return True
    if path.suffix.lower() not in SUPPORTED_SUFFIXES:
        return True
    return False


def main() -> int:
    if storage.mode != "supabase":
        print("STORAGE_MODE is not 'supabase'. Set STORAGE_MODE=supabase and configure Supabase credentials.")
        return 2
    if not storage.connection_status()["connected"]:
        print("Supabase Storage is unavailable.")
        print(storage.connection_status().get("connection_error") or "Check the Supabase URL and credentials.")
        return 2

    local_data = ROOT_DIR / "data"
    if not local_data.is_dir():
        print(f"Local data directory not found: {local_data}")
        return 2

    files = sorted(
        path for path in local_data.rglob("*")
        if path.is_file() and not should_skip(path.relative_to(ROOT_DIR))
    )
    successful = 0
    failed = 0
    skipped = sum(
        1 for path in local_data.rglob("*")
        if path.is_file() and should_skip(path.relative_to(ROOT_DIR))
    )

    print(f"Uploading {len(files)} supported files to Supabase bucket '{storage.bucket}'...")
    for index, path in enumerate(files, start=1):
        object_key = path.relative_to(local_data).as_posix()
        try:
            storage.upload_file(object_key, path)
            successful += 1
            print(f"[{index}/{len(files)}] Uploaded {object_key}")
        except Exception as exc:
            failed += 1
            print(f"[{index}/{len(files)}] FAILED {object_key}: {exc}")

    print("\nUpload summary")
    print(f"  Successful: {successful}")
    print(f"  Failed:     {failed}")
    print(f"  Skipped:    {skipped}")
    print(f"  Bucket:     {storage.bucket}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
