from __future__ import annotations

from pathlib import Path

import pytest

from songslice.evaluation.corpus import Track, iter_tracks, load_manifest


def _write_manifest(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def test_load_manifest_parses_all_tracks(tmp_path):
    audio_a = tmp_path / "a.wav"
    annot_a = tmp_path / "a.lab"
    audio_a.write_bytes(b"")
    annot_a.write_text("0.0 2.0 verse\n", encoding="utf-8")
    manifest = _write_manifest(
        tmp_path / "m.toml",
        f"""
[[tracks]]
id = "track-a"
audio = "{audio_a.as_posix()}"
annotations = "{annot_a.as_posix()}"
format = "isophonics"
""",
    )

    tracks = load_manifest(manifest)

    assert tracks == [
        Track(
            id="track-a",
            audio_path=audio_a,
            annotation_path=annot_a,
            format="isophonics",
        )
    ]


def test_load_manifest_rejects_missing_keys(tmp_path):
    manifest = _write_manifest(
        tmp_path / "m.toml",
        """
[[tracks]]
id = "track-a"
audio = "x.wav"
""",
    )

    with pytest.raises(ValueError, match="annotations"):
        load_manifest(manifest)


def test_load_manifest_rejects_unknown_format(tmp_path):
    manifest = _write_manifest(
        tmp_path / "m.toml",
        """
[[tracks]]
id = "track-a"
audio = "x.wav"
annotations = "x.lab"
format = "mystery"
""",
    )

    with pytest.raises(ValueError, match="format"):
        load_manifest(manifest)


def test_iter_tracks_skips_missing_files_and_warns(tmp_path, caplog):
    present_audio = tmp_path / "ok.wav"
    present_annot = tmp_path / "ok.lab"
    present_audio.write_bytes(b"")
    present_annot.write_text("0.0 2.0 verse\n", encoding="utf-8")
    manifest = _write_manifest(
        tmp_path / "m.toml",
        f"""
[[tracks]]
id = "ok"
audio = "{present_audio.as_posix()}"
annotations = "{present_annot.as_posix()}"
format = "isophonics"

[[tracks]]
id = "missing-audio"
audio = "{(tmp_path / 'nope.wav').as_posix()}"
annotations = "{present_annot.as_posix()}"
format = "isophonics"
""",
    )

    with caplog.at_level("WARNING"):
        seen = list(iter_tracks(manifest))

    ids = [track.id for track in seen]
    assert ids == ["ok"]
    assert any("missing-audio" in message for message in caplog.messages)
