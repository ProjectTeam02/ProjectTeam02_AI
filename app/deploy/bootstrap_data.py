# 파일 역할: 컨테이너 시작 시 S3의 읽기 전용 자료를 로컬 경로로 내려받습니다.
from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

from app.core.config import Settings, get_settings

# (S3 URI setting, local target path setting). Environment variable names are
# the upper-cased field names, e.g. BOK_TERMS_S3_URI -> BOK_TERMS_PATH.
DOWNLOADS = (
    ("bok_terms_s3_uri", "bok_terms_path"),
    ("bok_source_s3_uri", "bok_source_path"),
    ("question_evidence_s3_uri", "question_evidence_path"),
    ("question_approval_label_s3_uri", "question_approval_label_path"),
)


def planned_downloads(settings: Settings) -> list[tuple[str, Path]]:
    """Return (s3_uri, target_path) for every configured S3 source."""
    planned: list[tuple[str, Path]] = []
    for uri_field, path_field in DOWNLOADS:
        uri = getattr(settings, uri_field)
        if not uri:
            continue
        target = getattr(settings, path_field)
        if not target:
            raise ValueError(
                f"{path_field.upper()} is required when {uri_field.upper()} is set"
            )
        planned.append((uri, Path(target)))
    return planned


def main(settings: Settings | None = None, client=None) -> None:
    configured = planned_downloads(settings or get_settings())
    if not configured:
        return

    if client is None:
        # Import lazily so local Docker/pytest runs do not need AWS credentials
        # or an active S3 connection when no S3 URI is configured.
        import boto3

        client = boto3.client("s3")
    for uri, target in configured:
        bucket, key = _parse_s3_uri(uri)
        target.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(bucket, key, str(target))


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri!r}")
    return parsed.netloc, parsed.path.lstrip("/")


if __name__ == "__main__":
    main()
