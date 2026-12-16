"""Durable small records; raw events are append-only."""

import hashlib
import json
import os
from pathlib import Path


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def atomic_bytes(path: Path, data: bytes):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def write_json(path: Path, value):
    atomic_bytes(path, canonical(value))


def append_json(path: Path, value):
    with Path(path).open("ab") as stream:
        stream.write(canonical(value) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_events(path: Path):
    if not Path(path).exists():
        return [], False
    raw = Path(path).read_bytes()
    lines = raw.splitlines(keepends=True)
    incomplete_tail = bool(lines and not lines[-1].endswith(b"\n"))
    if incomplete_tail:
        lines = lines[:-1]
    return [json.loads(line) for line in lines], incomplete_tail
