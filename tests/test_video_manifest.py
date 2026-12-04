import json
import shutil
import subprocess
import sys

import pytest


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="ffmpeg required")
def test_manifest_contains_real_frame_metadata(tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    video = videos / "sample.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=16x16:rate=5:duration=1",
        "-c:v", "mpeg4", str(video),
    ], check=True)
    manifest = tmp_path / "manifest.jsonl"
    subprocess.run([
        sys.executable, "-m", "surgdreamer.cli.prepare", "--videos", str(videos),
        "--output", str(manifest), "--source", "test",
    ], check=True)
    row = json.loads(manifest.read_text())
    assert row["start"] == 0 and row["stop"] == 5
    assert row["fps"] == 5
    assert len(row["sha256"]) == 64
