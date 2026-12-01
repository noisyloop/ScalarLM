"""Safe extraction of user-supplied tar archives.

Training uploads arrive as tarballs from API clients. ``TarFile.extractall``
without a filter trusts every member name, so an archive containing
``../../etc/cron.d/x``, an absolute path, or a symlink pointing outside the
job directory could write anywhere the API process can write.

``safe_extractall`` validates every member *before* writing anything:

- regular files and directories are allowed;
- symlinks and hard links are rejected (training archives never need them);
- device files, FIFOs and other special members are rejected;
- every resolved destination must stay inside ``destination``.

On Python versions that provide tar extraction filters (3.12+, and
security backports of 3.8-3.11) the stdlib ``"data"`` filter is applied as
well, which also strips setuid bits and unsafe permissions.
"""

import os
import tarfile


class UnsafeArchiveError(ValueError):
    """Raised when an archive member would escape the destination or is not
    a plain file/directory."""


def _is_within(base: str, target: str) -> bool:
    base = os.path.realpath(base)
    target = os.path.realpath(target)
    return target == base or target.startswith(base + os.sep)


def validate_members(tar: tarfile.TarFile, destination: str):
    """Return the list of members, raising UnsafeArchiveError on the first
    unsafe one. Nothing is written to disk."""
    members = tar.getmembers()
    for member in members:
        name = member.name
        if not name or "\x00" in name:
            raise UnsafeArchiveError(f"Archive member has an invalid name: {name!r}")
        if os.path.isabs(name) or name.startswith(("/", "\\")):
            raise UnsafeArchiveError(f"Archive member has an absolute path: {name!r}")
        if member.issym() or member.islnk():
            raise UnsafeArchiveError(f"Archive member is a link, which is not allowed: {name!r}")
        if not (member.isfile() or member.isdir()):
            raise UnsafeArchiveError(f"Archive member is not a regular file or directory: {name!r}")
        if not _is_within(destination, os.path.join(destination, name)):
            raise UnsafeArchiveError(f"Archive member escapes the destination directory: {name!r}")
    return members


def safe_extractall(tar_path: str, destination: str) -> None:
    """Extract ``tar_path`` into ``destination`` after validating every member.

    Raises UnsafeArchiveError (a ValueError) if any member is unsafe; in that
    case nothing is extracted.
    """
    os.makedirs(destination, exist_ok=True)
    with tarfile.open(tar_path, "r:*") as tar:
        members = validate_members(tar, destination)
        if hasattr(tarfile, "data_filter"):
            tar.extractall(destination, members=members, filter="data")
        else:  # pragma: no cover - only on unpatched old interpreters
            tar.extractall(destination, members=members)
