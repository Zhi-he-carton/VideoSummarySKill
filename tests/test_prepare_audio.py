import json
import shutil
import subprocess
from pathlib import Path

import pytest
from scripts import cli, prepare_audio


def test_missing_input(tmp_path, capsys):
    args = ["prepare-audio", str(tmp_path / "missing"), "--output-dir", str(tmp_path)]
    assert cli.main(args) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "error"
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg"
)
def test_audio_preview(tmp_path, capsys):
    source = tmp_path / "test tone.mp3"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=3", str(source)],
        check=True,
    )
    original = source.read_bytes()
    assert cli.main(["prepare-audio", str(source), "--output-dir", str(tmp_path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["modalities"] == ["audio"]
    preview = Path(result["path"])
    streams = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(preview)]
        )
    )["streams"]
    assert {s["codec_type"] for s in streams} == {"audio", "video"}
    track = next(s for s in streams if s["codec_type"] == "audio")
    assert float(track["duration"]) == pytest.approx(3, abs=0.1)
    with pytest.raises(FileExistsError):
        prepare_audio.prepare(source, tmp_path)
    assert source.read_bytes() == original
