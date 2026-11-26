"""Storage abstraction — local filesystem or Supabase Storage bucket."""

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.config import BASE_DIR, STORAGE_CONFIG
from src.utils import logger

STORAGE_MODE = str(STORAGE_CONFIG.get("mode", "local")).lower()
SUPABASE_URL = str(STORAGE_CONFIG.get("supabase_url", "")).strip()
SUPABASE_KEY = str(STORAGE_CONFIG.get("supabase_service_role_key", "")).strip()
SUPABASE_BUCKET = str(STORAGE_CONFIG.get("supabase_bucket", "aqi-data")).strip() or "aqi-data"
LOCAL_BASE_DIR = (BASE_DIR / str(STORAGE_CONFIG.get("local_dir", "data"))).resolve()


class StorageManager:
    """Read/write JSON, Parquet, and bytes to local disk or Supabase Storage."""

    def __init__(
        self,
        mode: str = STORAGE_MODE,
        bucket: str = SUPABASE_BUCKET,
        supabase_url: str = SUPABASE_URL,
        service_role_key: str = SUPABASE_KEY,
    ):
        self.mode = str(mode).lower()
        if self.mode not in {"local", "supabase"}:
            raise ValueError(f"Unsupported STORAGE_MODE '{mode}'. Use 'local' or 'supabase'.")
        self.bucket = bucket or "aqi-data"
        self.supabase_url = supabase_url.strip()
        self.service_role_key = service_role_key.strip()
        self.connection_error: Optional[str] = None
        self._supabase = None
        self._bucket_client = None

        if self.mode == "local":
            LOCAL_BASE_DIR.mkdir(parents=True, exist_ok=True)
            logger.info("Storage: local (%s)", LOCAL_BASE_DIR)
            return

        if not self.supabase_url:
            self.connection_error = "SUPABASE_URL is missing."
            logger.error(self.connection_error)
            return
        if not self.service_role_key:
            self.connection_error = "SUPABASE_SERVICE_ROLE_KEY is missing."
            logger.error(self.connection_error)
            return

        try:
            from supabase import create_client
            self._supabase = create_client(self.supabase_url, self.service_role_key)
            self._bucket_client = self._supabase.storage.from_(self.bucket)
            logger.info("Storage: Supabase bucket '%s'", self.bucket)
        except Exception as exc:
            self.connection_error = f"Could not connect to Supabase: {exc}"
            logger.error(self.connection_error)

    # --- helpers ---
    def _clean(self, key: str) -> str:
        return str(key).lstrip("/").replace("\\", "/")

    def _local_path(self, key: str) -> Path:
        p = LOCAL_BASE_DIR / self._clean(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def is_connected(self) -> bool:
        if self.mode == "local":
            return True
        return self.connection_error is None and self._bucket_client is not None

    def connection_status(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "connected": self.is_connected,
            "bucket": self.bucket if self.mode == "supabase" else None,
            "connection_error": self.connection_error,
        }

    # --- save / load ---
    def save_json(self, key: str, data: Any) -> None:
        payload = json.dumps(data, indent=2, default=str).encode("utf-8")
        k = self._clean(key)
        if self.mode == "supabase":
            self._upload(k, payload, "application/json")
        else:
            self._local_path(k).write_text(payload.decode(), encoding="utf-8")

    def load_json(self, key: str) -> Optional[Any]:
        raw = self.load_bytes(self._clean(key))
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None

    def save_parquet(self, key: str, df: pd.DataFrame) -> None:
        k = self._clean(key)
        if not k.endswith(".parquet"):
            k += ".parquet"
        buf = io.BytesIO()
        df.to_parquet(buf, engine="pyarrow", index=False)
        if self.mode == "supabase":
            self._upload(k, buf.getvalue(), "application/vnd.apache.parquet")
        else:
            df.to_parquet(self._local_path(k), engine="pyarrow", index=False)

    def load_parquet(self, key: str) -> Optional[pd.DataFrame]:
        k = self._clean(key)
        if not k.endswith(".parquet"):
            k += ".parquet"
        raw = self.load_bytes(k)
        if raw is None:
            return None
        try:
            return pd.read_parquet(io.BytesIO(raw), engine="pyarrow")
        except Exception as exc:
            logger.error("Failed to read parquet '%s': %s", k, exc)
            return None

    def save_bytes(self, key: str, data: bytes) -> None:
        k = self._clean(key)
        if self.mode == "supabase":
            self._upload(k, data, "application/octet-stream")
        else:
            self._local_path(k).write_bytes(data)

    def load_bytes(self, key: str) -> Optional[bytes]:
        k = self._clean(key)
        if self.mode == "local":
            p = self._local_path(k)
            return p.read_bytes() if p.is_file() else None
        if self._bucket_client is None:
            p = self._local_path(k)
            return p.read_bytes() if p.is_file() else None
        try:
            resp = self._bucket_client.download(k)
            if isinstance(resp, bytes):
                return resp
            if hasattr(resp, "read"):
                return resp.read()
            return bytes(resp)
        except Exception:
            p = self._local_path(k)
            return p.read_bytes() if p.is_file() else None

    def _upload(self, key: str, data: bytes, content_type: str) -> None:
        if self._bucket_client is None:
            logger.warning("Supabase storage not connected (%s). Saving locally.", self.connection_error)
            self._local_path(key).write_bytes(data)
            return
        opts = {"content-type": content_type, "upsert": "true"}
        try:
            self._bucket_client.upload(key, data, file_options=opts)
        except Exception as exc:
            msg = str(exc)
            if "Duplicate" in msg or "already exists" in msg.lower():
                self._bucket_client.update(key, data, file_options=opts)
            else:
                logger.warning("Supabase upload failed (%s). Saving locally.", exc)
                self._local_path(key).write_bytes(data)

    def upload_file(self, key: str, local_path: Path) -> None:
        p = Path(local_path)
        if not p.is_file():
            raise FileNotFoundError(f"File not found: {p}")
        ct_map = {
            ".json": "application/json",
            ".csv": "text/csv",
            ".parquet": "application/vnd.apache.parquet",
            ".joblib": "application/octet-stream",
        }
        self._upload(self._clean(key), p.read_bytes(), ct_map.get(p.suffix.lower(), "application/octet-stream"))

    def file_exists(self, key: str) -> bool:
        k = self._clean(key)
        if self.mode == "local":
            return self._local_path(k).is_file()
        if self._bucket_client is None:
            return False
        try:
            parent = str(Path(k).parent).replace("\\", "/")
            name = Path(k).name
            items = self._bucket_client.list(path=parent, options={"limit": 1000, "search": name})
            return any(i.get("name") == name for i in items)
        except Exception:
            return False

    def list_keys(self, prefix: str = "") -> List[str]:
        p = self._clean(prefix)
        if self.mode == "local":
            base = LOCAL_BASE_DIR if not p else LOCAL_BASE_DIR / p
            if not base.exists():
                return []
            if base.is_file():
                return [p]
            return [f.relative_to(LOCAL_BASE_DIR).as_posix() for f in base.rglob("*") if f.is_file()]
        if self._bucket_client is None:
            return []
        keys: List[str] = []
        try:
            folders = [p.rstrip("/")] if p else [""]
            while folders:
                folder = folders.pop()
                page = 0
                while True:
                    items = self._bucket_client.list(path=folder, options={"limit": 1000, "offset": page * 1000})
                    if not items:
                        break
                    for item in items:
                        name = item.get("name")
                        if not name:
                            continue
                        full = f"{folder}/{name}".strip("/") if folder else name
                        if item.get("id") is None:
                            folders.append(full)
                        else:
                            keys.append(full)
                    if len(items) < 1000:
                        break
                    page += 1
        except Exception as exc:
            logger.error("list_keys failed: %s", exc)
        return keys


storage = StorageManager()
