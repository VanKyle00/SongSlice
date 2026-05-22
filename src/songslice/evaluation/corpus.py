from __future__ import annotations

import logging
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Literal

logger = logging.getLogger(__name__)


TrackFormat = Literal["salami", "isophonics"]
_VALID_FORMATS = ("salami", "isophonics")
_REQUIRED_KEYS = ("id", "audio", "annotations", "format")


@dataclass(frozen=True)
class Track:
    id: str
    audio_path: Path
    annotation_path: Path
    format: TrackFormat


def load_manifest(path: str | Path) -> list[Track]:
    manifest_path = Path(path)
    data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    raw_tracks = data.get("tracks", [])
    if not isinstance(raw_tracks, list):
        raise ValueError("manifest must contain a [[tracks]] array")

    tracks: list[Track] = []
    for index, entry in enumerate(raw_tracks):
        for key in _REQUIRED_KEYS:
            if key not in entry:
                raise ValueError(
                    f"track entry #{index + 1} in {manifest_path.name} is missing required key {key!r}"
                )
        fmt = entry["format"]
        if fmt not in _VALID_FORMATS:
            raise ValueError(
                f"track entry #{index + 1} in {manifest_path.name} has unknown format {fmt!r}; "
                f"expected one of {_VALID_FORMATS}"
            )
        tracks.append(
            Track(
                id=str(entry["id"]),
                audio_path=Path(entry["audio"]),
                annotation_path=Path(entry["annotations"]),
                format=fmt,
            )
        )
    return tracks


def iter_tracks(manifest_path: str | Path) -> Iterator[Track]:
    for track in load_manifest(manifest_path):
        if not track.audio_path.is_file():
            logger.warning("skipping %s: audio not found at %s", track.id, track.audio_path)
            continue
        if not track.annotation_path.is_file():
            logger.warning("skipping %s: annotations not found at %s", track.id, track.annotation_path)
            continue
        yield track
