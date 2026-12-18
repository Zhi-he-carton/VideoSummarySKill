"""Make an audio track accessible to hosts that require a video container."""

import argparse
import json
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path


def prepare(source: Path, directory: Path) -> Path:
    source = source.expanduser().resolve(strict=True)
    if not source.is_file():
        raise ValueError("Expected a local media file")
    directory = directory.expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "audio-preview.mp4"
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    with tempfile.TemporaryDirectory(dir=directory) as staging:
        preview = Path(staging) / target.name
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-f",
                "lavfi",
                "-i",
                "color=black:s=320x180:r=2",
                "-protocol_whitelist",
                "file,pipe",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-shortest",
                "-movflags",
                "+faststart",
                str(preview),
            ],
            check=True,
        )
        # Publish only a complete file, without replacing a concurrent result.
        target.hardlink_to(preview)
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        path = prepare(args.source, args.output_dir)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(json.dumps({"status": "error", "message": str(exc)}))
        return 1
    print(json.dumps({"status": "ready", "path": str(path), "modalities": ["audio"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
