"""Shared serialization, identities and fail-closed checks. No model imports."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import TypedDict

from utils.llms.constant import COMMIT_TYPES, RANDOM_SEED

SEEDS = tuple(RANDOM_SEED + offset for offset in (0, 1000000, 2000000))
TYPES = tuple(sorted(COMMIT_TYPES))
ARMS = "ABC"
MODELS = ("base", "detect")
REVISION = "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
REPO = Path(__file__).resolve().parents[3]
BASE_SHA = "aeca6febbf300750529b9edbaef405192e715398"


class Hunk(TypedDict):
    file: str
    patch: str


class CoreInput(TypedDict):
    message: str
    files: dict[str, list[str]]
    hunks: dict[str, Hunk]


class Prompt(CoreInput, total=False):
    original_group_count: int
    predicted_types: list[str]


class Group(TypedDict):
    ids: list[str]
    type: str


class Answer(TypedDict):
    groups: list[Group]


class Gold(TypedDict):
    id: str
    row: int
    repo: str
    map: dict[str, str]
    truth: Answer
    category: str
    shas: list[str]
    hunks: int
    files: int


class Budget(TypedDict):
    id: str
    arm: str
    seed: int
    I: int
    O: int
    prompt_hash: str
    ids: int


class IntegrityError(RuntimeError):
    pass


def require(condition: object, reason: str) -> None:
    if not condition:
        raise IntegrityError(reason)


def encode(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def token(value: object) -> str:
    return hashlib.sha256(encode(value).encode()).hexdigest()


def checksum(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024**2), b""):
            h.update(b)
    return h.hexdigest()


def files_hash(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): checksum(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


def atomic(path: Path | str, data: str) -> None:
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix="." + path.name + ".")
    try:
        with os.fdopen(fd, "w", encoding="utf8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        Path(tmp).unlink(missing_ok=True)


def save(path: Path | str, value: object) -> None:
    atomic(path, encode(value) + "\n")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def read_rows(path):
    with Path(path).open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def write_rows(path, rows):
    atomic(path, "".join(encode(r) + "\n" for r in rows))


def validate_groups(payload, ids):
    if (
        not isinstance(payload, dict)
        or set(payload) != {"groups"}
        or not isinstance(payload["groups"], list)
        or not payload["groups"]
    ):
        return ["schema"]
    used = []
    for g in payload["groups"]:
        if (
            not isinstance(g, dict)
            or set(g) != {"ids", "type"}
            or g["type"] not in TYPES
            or not isinstance(g["ids"], list)
            or not g["ids"]
            or any(type(i) != str for i in g["ids"])
        ):
            return ["schema"]
        used.extend(g["ids"])
    out = []
    if len(used) != len(set(used)):
        out.append("duplicate")
    if set(ids) - set(used):
        out.append("missing")
    if set(used) - set(ids):
        out.append("unknown")
    return out


def parse_output(raw, ids, limit=False):
    def no_duplicate_keys(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate key")
        return dict(pairs)

    errors = ["token_limit"] if limit else []
    try:
        payload = json.loads(raw, object_pairs_hook=no_duplicate_keys)
    except (ValueError, RecursionError):
        return None, errors + ["json"]
    errors += validate_groups(payload, ids)
    return (None if errors else payload), errors
