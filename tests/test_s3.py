"""S3ArtifactStore tests against an in-memory fake boto3 client."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from src.config import AWSSettings, RaceContext
from src.storage.s3 import S3ArtifactStore, S3StorageError


class FakeS3:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.fail = False

    def put_object(self, Bucket, Key, Body, ContentType=None):  # noqa: N803
        if self.fail:
            raise RuntimeError("boom")
        self.objects[Key] = Body

    def upload_file(self, filename, bucket, key, ExtraArgs=None):  # noqa: N803
        self.objects[key] = open(filename, "rb").read()

    def get_object(self, Bucket, Key):  # noqa: N803
        if Key not in self.objects:
            err = RuntimeError("missing")
            err.response = {"Error": {"Code": "NoSuchKey"}}
            raise err
        return {"Body": io.BytesIO(self.objects[Key])}


@pytest.fixture()
def store(monkeypatch):
    monkeypatch.setenv("DELTAPACE_USE_S3", "true")
    s = S3ArtifactStore(AWSSettings(s3_bucket="bkt", s3_prefix="dp"))
    s._client = FakeS3()
    return s


RACE = RaceContext(2023, "Monza", "R")
DF = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})


def test_roundtrip_dataframe(store):
    assert store.upload_dataframe(DF, "dp/x.csv") is True
    pd.testing.assert_frame_equal(store.download_dataframe("dp/x.csv"), DF)


def test_missing_key_downloads_none(store):
    assert store.download_dataframe("dp/nope.csv") is None


def test_session_artifacts_use_the_documented_layout(store):
    strategy = pd.DataFrame({"Stops": [1], "StintLaps": [[30, 27]], "Compounds": [["HARD", "MEDIUM"]]})
    res = store.upload_session_artifacts(
        RACE, laps=DF, weather=DF, features=DF, degradation=DF, team_summary=DF, stints=DF, strategy=strategy
    )
    assert all(res.values()) and len(res) == 7
    keys = set(store._client.objects)
    assert "dp/processed/2023/monza/R/laps.csv" in keys
    assert "dp/processed/2023/monza/R/strategy.csv" in keys
    flat = pd.read_csv(io.BytesIO(store._client.objects["dp/processed/2023/monza/R/strategy.csv"]))
    assert flat.loc[0, "StintLaps"] == "30|27"  # list cells flattened, not repr()'d


def test_report_and_local_file_upload(store, tmp_path):
    assert store.upload_report(RACE, "# hi") is True
    assert store._client.objects["dp/reports/2023/monza/R/report.md"] == b"# hi"
    png = tmp_path / "c.png"
    png.write_bytes(b"png")
    assert store.upload_local_file(png, "dp/reports/c.png") is True
    assert store.upload_local_file(tmp_path / "missing.png", "k") is False


def test_disabled_store_is_a_no_op(monkeypatch):
    monkeypatch.setenv("DELTAPACE_USE_S3", "false")
    s = S3ArtifactStore(AWSSettings(s3_bucket="bkt"))
    s._client = FakeS3()
    assert s.upload_dataframe(DF, "k") is False
    assert s._client.objects == {}


def test_failures_are_swallowed_unless_strict(store):
    store._client.fail = True
    assert store.upload_dataframe(DF, "k") is False
    store.strict = True
    with pytest.raises(S3StorageError):
        store.upload_dataframe(DF, "k")
