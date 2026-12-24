"""Serialization of result metadata/provenance only; no scientific operations."""

from __future__ import annotations

import json
from pathlib import Path


def save_execution_result_manifest(result, path):
    payload = {
        "channels": sorted(result.channels),
        "diagnostics": dict(result.diagnostics),
        "compilation": dict(result.compilation),
        "performance": dict(result.performance),
        "provenance": result.provenance.to_dict(),
    }
    Path(path).write_text(json.dumps(payload, indent=2, default=str) + "\n")


def load_execution_result_manifest(path):
    return json.loads(Path(path).read_text())
