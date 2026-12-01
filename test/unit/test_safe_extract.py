"""Security tests for cray_infra.util.safe_extract (training upload archives)."""

import io
import os
import tarfile

import pytest

from cray_infra.util.safe_extract import UnsafeArchiveError, safe_extractall


def _tar(tmp_path, members, name="a.tar.gz"):
    """members: list of (TarInfo, bytes|None)."""
    path = tmp_path / name
    with tarfile.open(path, "w:gz") as tar:
        for info, data in members:
            tar.addfile(info, io.BytesIO(data) if data is not None else None)
    return str(path)


def _file(name, data=b"x"):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    return info, data


def _link(name, target, kind=tarfile.SYMTYPE):
    info = tarfile.TarInfo(name)
    info.type = kind
    info.linkname = target
    return info, None


def test_extracts_regular_files_and_dirs(tmp_path):
    d = tarfile.TarInfo("ml")
    d.type = tarfile.DIRTYPE
    archive = _tar(tmp_path, [_file("dataset.jsonlines", b'{"a":1}\n'), (d, None), _file("ml/x.py")])
    dest = tmp_path / "job"

    safe_extractall(archive, str(dest))

    assert (dest / "dataset.jsonlines").read_bytes() == b'{"a":1}\n'
    assert (dest / "ml" / "x.py").exists()


@pytest.mark.parametrize(
    "member",
    [
        _file("../escape.txt"),
        _file("a/../../escape.txt"),
        _file("/abs/escape.txt"),
        _link("evil", "/etc/passwd"),
        _link("evil", "../../outside"),
        _link("hard", "/etc/passwd", kind=tarfile.LNKTYPE),
    ],
    ids=["dotdot", "nested-dotdot", "absolute", "symlink-abs", "symlink-rel", "hardlink"],
)
def test_rejects_unsafe_members_and_writes_nothing(tmp_path, member):
    archive = _tar(tmp_path, [_file("ok.txt"), member])
    dest = tmp_path / "job"

    with pytest.raises(UnsafeArchiveError):
        safe_extractall(archive, str(dest))

    # Validation happens before extraction: not even the safe member lands.
    assert not (dest / "ok.txt").exists()
    assert not (tmp_path / "escape.txt").exists()


def test_rejects_device_and_fifo(tmp_path):
    fifo = tarfile.TarInfo("pipe")
    fifo.type = tarfile.FIFOTYPE
    archive = _tar(tmp_path, [(fifo, None)])

    with pytest.raises(UnsafeArchiveError):
        safe_extractall(archive, str(tmp_path / "job"))


def test_rejects_sibling_prefix_escape(tmp_path):
    # "/jobs/abc" must not accept "/jobs/abc-evil/..." via a naive prefix check.
    dest = tmp_path / "abc"
    archive = _tar(tmp_path, [_file("../abc-evil/x")])

    with pytest.raises(UnsafeArchiveError):
        safe_extractall(archive, str(dest))
    assert not (tmp_path / "abc-evil").exists()
