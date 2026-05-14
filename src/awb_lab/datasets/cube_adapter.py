"""Cube/Cube+ layout varies; use CSV manifest produced from official metadata."""

from __future__ import annotations

from pathlib import Path

from awb_lab.datasets.base import Sample, read_manifest_csv


def load_cube_manifest(csv_path: str | Path) -> list[Sample]:
    return read_manifest_csv(csv_path)
