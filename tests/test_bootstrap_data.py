from __future__ import annotations

import sys

import pytest

from app.core.config import Settings
from app.deploy import bootstrap_data


class FakeS3:
    def __init__(self):
        self.calls = []

    def download_file(self, bucket, key, target):
        self.calls.append((bucket, key, target))


def test_no_s3_uri_downloads_nothing_and_never_imports_boto3(monkeypatch):
    monkeypatch.setitem(sys.modules, "boto3", None)  # import would fail
    bootstrap_data.main(Settings(_env_file=None))


def test_configured_uris_download_to_settings_paths(tmp_path):
    settings = Settings(
        _env_file=None,
        bok_terms_s3_uri="s3://leren-ops/ai/bok_terms.jsonl",
        bok_terms_path=str(tmp_path / "data" / "terms.jsonl"),
        question_evidence_s3_uri="s3://leren-ops/ai/evidence.jsonl",
        question_evidence_path=str(tmp_path / "evidence.jsonl"),
    )
    client = FakeS3()
    bootstrap_data.main(settings, client=client)
    assert client.calls == [
        ("leren-ops", "ai/bok_terms.jsonl", str(tmp_path / "data" / "terms.jsonl")),
        ("leren-ops", "ai/evidence.jsonl", str(tmp_path / "evidence.jsonl")),
    ]
    assert (tmp_path / "data").is_dir()


def test_environment_variable_names_are_unchanged(monkeypatch, tmp_path):
    monkeypatch.setenv("BOK_SOURCE_S3_URI", "s3://bucket/source.json")
    monkeypatch.setenv("BOK_SOURCE_PATH", str(tmp_path / "source.json"))
    planned = bootstrap_data.planned_downloads(Settings(_env_file=None))
    assert planned == [("s3://bucket/source.json", tmp_path / "source.json")]


def test_s3_uri_without_target_path_is_rejected():
    settings = Settings(
        _env_file=None,
        question_approval_label_s3_uri="s3://bucket/labels.xlsx",
        question_approval_label_path=None,
    )
    with pytest.raises(ValueError, match="QUESTION_APPROVAL_LABEL_PATH"):
        bootstrap_data.planned_downloads(settings)


@pytest.mark.parametrize("uri", ["https://bucket/key", "s3://bucket", "s3:///key"])
def test_invalid_s3_uri_is_rejected(uri, tmp_path):
    settings = Settings(
        _env_file=None, bok_terms_s3_uri=uri, bok_terms_path=str(tmp_path / "t")
    )
    with pytest.raises(ValueError, match="invalid S3 URI"):
        bootstrap_data.main(settings, client=FakeS3())
