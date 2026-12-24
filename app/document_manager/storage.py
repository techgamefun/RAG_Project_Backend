import re
import shutil
from pathlib import Path
from typing import Protocol

from app.document_manager.settings import B2Settings, DocumentManagerSettings


_OBJECT_PREFIX = "documents"
_SAFE_CONTENT_TYPE = re.compile(r"[A-Za-z0-9!#$&^_.+-]+/[A-Za-z0-9!#$&^_.+-]+\Z")


class DocumentFileStorage(Protocol):
    backend: str

    def store(
        self,
        source_path: Path,
        document_id: str,
        filename: str,
        content_type: str | None,
    ) -> str: ...

    def download(self, storage_key: str, destination_path: Path) -> None: ...

    def delete(self, storage_key: str) -> None: ...

    def close(self) -> None: ...


class LocalFileStorage:
    backend = "local"

    def __init__(self, uploads_dir: Path) -> None:
        self.uploads_dir = uploads_dir.resolve()

    def store(
        self,
        source_path: Path,
        document_id: str,
        filename: str,
        content_type: str | None,
    ) -> str:
        extension = Path(filename).suffix.lower()
        destination = self.uploads_dir / f"{document_id}{extension}"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        created = False
        try:
            with source_path.open("rb") as source, destination.open("xb") as target:
                created = True
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
        except Exception:
            if created and destination.exists():
                destination.unlink()
            raise
        return str(destination.resolve())

    def download(self, storage_key: str, destination_path: Path) -> None:
        path = Path(storage_key).resolve()
        if path.parent != self.uploads_dir:
            raise ValueError("Registered local file is outside the upload directory.")
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination_path)

    def delete(self, storage_key: str) -> None:
        path = Path(storage_key).resolve()
        if path.parent != self.uploads_dir:
            raise ValueError("Registered local file is outside the upload directory.")
        if path.exists():
            path.unlink()

    def close(self) -> None:
        return None


class B2FileStorage:
    backend = "b2"

    def __init__(self, settings: B2Settings) -> None:
        import boto3
        from botocore.config import Config

        self.bucket_name = settings.bucket_name
        self.client = boto3.client(
            "s3",
            endpoint_url=settings.endpoint,
            aws_access_key_id=settings.key_id,
            aws_secret_access_key=settings.app_key,
            region_name=settings.region,
            config=Config(
                signature_version="s3v4",
                retries={"max_attempts": 3, "mode": "standard"},
            ),
        )

    def store(
        self,
        source_path: Path,
        document_id: str,
        filename: str,
        content_type: str | None,
    ) -> str:
        extension = Path(filename).suffix.lower()
        object_key = f"{_OBJECT_PREFIX}/{document_id}/{document_id}{extension}"
        safe_content_type = (
            content_type
            if content_type and _SAFE_CONTENT_TYPE.fullmatch(content_type)
            else "application/octet-stream"
        )
        self.client.upload_file(
            str(source_path),
            self.bucket_name,
            object_key,
            ExtraArgs={"ContentType": safe_content_type},
        )
        return object_key

    def download(self, storage_key: str, destination_path: Path) -> None:
        if not storage_key.startswith(f"{_OBJECT_PREFIX}/"):
            raise ValueError("Registered B2 object key is outside the documents prefix.")
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        self.client.download_file(
            self.bucket_name, storage_key, str(destination_path)
        )

    def delete(self, storage_key: str) -> None:
        if not storage_key.startswith(f"{_OBJECT_PREFIX}/"):
            raise ValueError("Registered B2 object key is outside the documents prefix.")
        self.client.delete_object(Bucket=self.bucket_name, Key=storage_key)

    def close(self) -> None:
        self.client.close()


def create_file_storage(
    backend: str, settings: DocumentManagerSettings
) -> DocumentFileStorage:
    if backend == "local":
        return LocalFileStorage(settings.uploads_dir)
    if backend == "b2" and settings.b2 is not None:
        return B2FileStorage(settings.b2)
    raise ValueError(f"File storage backend is not configured: {backend}")
