import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def parser() -> argparse.ArgumentParser:
    instance = argparse.ArgumentParser(prog="surgdreamer-prepare")
    instance.add_argument("--videos", type=Path, required=True)
    instance.add_argument("--output", type=Path, required=True)
    instance.add_argument("--source", required=True)
    return instance


def video_metadata(path: Path) -> tuple[int, float]:
    """Read actual decoded frame count and frame rate from the video stream."""
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=nb_read_frames,avg_frame_rate", "-of", "json", str(path),
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        stream = json.loads(result.stdout)["streams"][0]
        count = int(stream["nb_read_frames"])
        numerator, denominator = (int(v) for v in stream["avg_frame_rate"].split("/"))
        fps = numerator / denominator
    except (OSError, subprocess.CalledProcessError, KeyError, IndexError, ValueError, ZeroDivisionError) as error:
        raise ValueError(f"Cannot read video metadata for {path}: {error}") from error
    if count <= 0 or fps <= 0:
        raise ValueError(f"Invalid frame count or frame rate for {path}")
    return count, fps


def main() -> None:
    arguments = parser().parse_args()
    videos = sorted(arguments.videos.rglob("*.mp4"))
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("w", encoding="utf-8") as stream:
        for video in videos:
            frame_count, fps = video_metadata(video)
            row = {
                "path": str(video.resolve()),
                "source": arguments.source,
                "sha256": digest(video),
                "start": 0,
                "stop": frame_count,
                "fps": fps,
            }
            stream.write(json.dumps(row, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
