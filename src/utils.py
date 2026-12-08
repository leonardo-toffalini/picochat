import json
from pathlib import Path


def ensure_parent_dir(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def write_jsonl(records, path: Path):
    ensure_parent_dir(path)
    with path.open("w", encoding="utf-8") as fp:
        for record in records:
            fp.write(json.dumps(record) + "\n")


def write_json(data, path: Path):
    ensure_parent_dir(path)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2)


def append_jsonl(records, path: Path):
    ensure_parent_dir(path)
    with path.open("a", encoding="utf-8") as fp:
        for record in records:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")
