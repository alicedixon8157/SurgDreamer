import json
from pathlib import Path
from typing import Iterator

from surgdreamer.types import DemonstrationRecord, VideoRecord


def read_jsonl(path: Path) -> Iterator[dict[str, object]]:
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if stripped:
                yield json.loads(stripped)


def load_video_records(path: Path) -> list[VideoRecord]:
    records = []
    for row in read_jsonl(path):
        records.append(
            VideoRecord(
                path=Path(str(row["path"])),
                start=int(row["start"]),
                stop=int(row["stop"]),
                fps=float(row["fps"]),
                source=str(row["source"]),
            )
        )
    return records


def load_demonstrations(path: Path) -> list[DemonstrationRecord]:
    records = []
    for row in read_jsonl(path):
        records.append(
            DemonstrationRecord(
                path=Path(str(row["path"])),
                task=str(row["task"]),
                seed=int(row["seed"]),
                length=int(row["length"]),
            )
        )
    return records


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
