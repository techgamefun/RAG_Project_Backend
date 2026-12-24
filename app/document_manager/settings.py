import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit


_BACKEND_DIR = Path(__file__).resolve().parents[2]
_DEFAULT_DATA_DIR = _BACKEND_DIR / "data" / "documents"
_REMOTE_DATA_DIR = Path(tempfile.gettempdir()) / "rag-project" / "documents"
_DEFAULT_MAX_UPLOAD_BYTES = 50 * 1024 * 1024


@dataclass(frozen=True)
class B2Settings:
    endpoint: str
    key_id: str = field(repr=False)
    app_key: str = field(repr=False)
    region: str
    bucket_name: str


@dataclass(frozen=True)
class DocumentManagerSettings:
    data_dir: Path
    max_upload_bytes: int = _DEFAULT_MAX_UPLOAD_BYTES
    database_url: str | None = field(default=None, repr=False)
    storage_backend: str = "local"
    b2: B2Settings | None = field(default=None, repr=False)

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def staging_dir(self) -> Path:
        return self.data_dir / "staging"

    @property
    def registry_path(self) -> Path:
        return self.data_dir / "registry.sqlite3"

    @classmethod
    def from_env(cls) -> "DocumentManagerSettings":
        configured_dir = os.getenv("DOCUMENT_DATA_DIR")
        try:
            max_upload_mb = int(os.getenv("DOCUMENT_MAX_UPLOAD_MB", "50"))
        except ValueError as error:
            raise ValueError(
                "DOCUMENT_MAX_UPLOAD_MB must be a positive integer."
            ) from error
        if max_upload_mb < 1:
            raise ValueError("DOCUMENT_MAX_UPLOAD_MB must be a positive integer.")

        configured_backend = os.getenv("DOCUMENT_STORAGE_BACKEND")
        if configured_backend:
            storage_backend = configured_backend.strip().lower()
        elif os.getenv("B2_S3_ENDPOINT"):
            storage_backend = "b2"
        else:
            storage_backend = "local"
        if storage_backend not in {"local", "b2"}:
            raise ValueError("DOCUMENT_STORAGE_BACKEND must be 'local' or 'b2'.")

        b2 = cls._b2_settings() if storage_backend == "b2" else None
        database_url = cls._postgres_url(os.getenv("POSTGRESQL_DB"))
        if configured_dir:
            data_dir = Path(configured_dir).expanduser()
        elif database_url and storage_backend == "b2":
            data_dir = _REMOTE_DATA_DIR
        else:
            data_dir = _DEFAULT_DATA_DIR
        return cls(
            data_dir=data_dir.resolve(),
            max_upload_bytes=max_upload_mb * 1024 * 1024,
            database_url=database_url,
            storage_backend=storage_backend,
            b2=b2,
        )

    @staticmethod
    def _postgres_url(value: str | None) -> str | None:
        if not value:
            return None
        if value.startswith("postgres://"):
            return "postgresql+psycopg://" + value[len("postgres://") :]
        if value.startswith("postgresql://"):
            return "postgresql+psycopg://" + value[len("postgresql://") :]
        if value.startswith("postgresql+psycopg://"):
            return value
        raise ValueError(
            "POSTGRESQL_DB must be a PostgreSQL connection URL "
            "(postgresql://user:password@host:5432/database)."
        )

    @staticmethod
    def _b2_settings() -> B2Settings:
        def required(name: str) -> str:
            value = os.getenv(name)
            if not value:
                raise ValueError(
                    f"Backblaze B2 storage is selected but {name} is missing."
                )
            return value

        endpoint = required("B2_S3_ENDPOINT")
        endpoint_url = urlsplit(endpoint)
        if endpoint_url.scheme != "https" or not endpoint_url.netloc:
            raise ValueError("B2_S3_ENDPOINT must be an HTTPS URL.")
        return B2Settings(
            endpoint=endpoint,
            key_id=required("B2_KEY_ID"),
            app_key=required("B2_APP_KEY"),
            region=required("B2_REGION"),
            bucket_name=required("B2_BUCKET_NAME"),
        )
