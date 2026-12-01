"""Legacy single-POST training upload: correctness and security fixes."""

import io
import json
import os
import tarfile
import tempfile

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from cray_infra.training import upload_training_data as utd


def _configure(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    (tmp_path / "ml").mkdir()
    (tmp_path / "ml" / "placeholder.txt").write_text("ml")
    cfg = tmp_path / "cray-config.yaml"
    cfg.write_text(f"training_job_directory: {json.dumps(str(jobs))}\n")
    monkeypatch.setenv("SCALARLM_CONFIG_PATH", str(cfg))
    # Isolate temp files so leftovers are detectable.
    tmpdir = tmp_path / "tmp"
    tmpdir.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmpdir))
    return jobs, tmpdir


def _client():
    app = FastAPI()

    @app.post("/train")
    async def train(request: Request):
        path, args = await utd.upload_training_data(request)
        return {"path": path, "job_directory": args["job_directory"]}

    return TestClient(app)


def _archive(members):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_temp_paths_are_unique(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch)
    a, b = utd.get_temp_filepath(), utd.get_temp_filepath()
    assert a != b
    os.remove(a)
    os.remove(b)


def test_upload_extracts_and_cleans_temp(tmp_path, monkeypatch):
    jobs, tmpdir = _configure(tmp_path, monkeypatch)
    data = _archive([("dataset.jsonlines", b'{"input":"a","output":"b"}\n')])

    r = _client().post(
        "/train",
        files={"file": ("dataset.tar.gz", data)},
        data={"params": json.dumps({"llm_name": "m"})},
    )

    assert r.status_code == 200, r.text
    assert os.path.exists(r.json()["path"])
    assert r.json()["job_directory"].startswith(str(jobs))
    assert os.listdir(tmpdir) == []


def test_invalid_params_json_is_400_and_cleans_temp(tmp_path, monkeypatch):
    _, tmpdir = _configure(tmp_path, monkeypatch)
    data = _archive([("dataset.jsonlines", b"{}\n")])

    r = _client().post(
        "/train", files={"file": ("d.tar.gz", data)}, data={"params": "{not json"}
    )

    assert r.status_code == 400
    assert os.listdir(tmpdir) == []


def test_traversal_archive_rejected(tmp_path, monkeypatch):
    _, tmpdir = _configure(tmp_path, monkeypatch)
    data = _archive([("../../../pwned.txt", b"x")])

    r = _client().post(
        "/train", files={"file": ("d.tar.gz", data)}, data={"params": json.dumps({"llm_name": "m"})}
    )

    assert r.status_code == 400
    assert "Rejected training archive" in r.json()["detail"]
    assert not list(tmp_path.rglob("pwned.txt"))
    assert os.listdir(tmpdir) == []
