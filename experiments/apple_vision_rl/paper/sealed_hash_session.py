"""Deduplicate SHA-256 reads in one offline process without trusting a disk cache."""

from contextlib import contextmanager
from pathlib import Path
import stat
from unittest.mock import patch

from . import approach_capture


def identity(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@contextmanager
def sealed_hash_session():
    original = approach_capture.file_hash
    memo = {}

    def same_file(path):
        path = Path(path)
        before = identity(path)
        if not stat.S_ISREG(before[2]):
            return original(path)
        record = memo.get(path)
        if record is not None and record[0] == before:
            return record[1]
        verified = original(path)
        if identity(path) != before:
            raise ValueError("A sealed input changed while it was being read")
        memo[path] = (before, verified)
        return verified

    with patch.object(approach_capture, "file_hash", same_file):
        yield
