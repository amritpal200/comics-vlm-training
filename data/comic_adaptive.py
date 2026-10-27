"""Small, bounded task-family reweighting from validation, with exact resume.
The same versioned file also carries the hierarchical sampling phase (set_phase).

The trainer (rank 0) appends a version to a JSON history after a validation; data
workers read the latest version for new samples and record the version id in each
sample's restore key, so a restored sample is re-created with the same weights.

Rule: progress_f = L_f(now) / L_f(reference), reference = first validation. A
family that improved less than the (geometric) average gets a slightly larger
sampling multiplier: m_f *= clip((progress_f / mean)^rate, 1 - step, 1 + step),
then m_f is clipped to [1 / max_ratio, max_ratio] of its configured weight.
Families whose loss is largely irreducible (masked-content guessing) are excluded.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

# Variant families are derived from catalog families at load time and have no own
# sampling weight; masked-caption families have high irreducible loss.
NOT_ADAPTED = {"panel_masked_caption", "sequence_panel_masked_caption", "sequence_masked_caption",
               "identity_retrieval_crop", "identity_pairs", "speaker_pairs", "tail_pairs", "detection_multi"}


def empty_history():
    return {"reference": None, "versions": [{"version": 0, "step": 0, "multipliers": {}}]}


def save_history(path, history):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(history, indent=2, sort_keys=True))
    temporary.replace(path)


def family_losses(metrics):
    return {key.split("/")[2]: float(value) for key, value in metrics.items()
            if key.startswith("val/family/") and key.endswith("/loss") and math.isfinite(float(value))}


def update(history, metrics, step, *, rate=0.5, max_step=0.1, max_ratio=1.5, exclude=()):
    """Append one version from validation metrics; returns the new multipliers.
    The first call only records the reference losses."""
    losses = family_losses(metrics)
    if history["reference"] is None:
        history["reference"] = losses
        return dict(history["versions"][-1]["multipliers"])
    skip = NOT_ADAPTED | set(exclude)
    progress = {f: losses[f] / history["reference"][f] for f in losses
                if f not in skip and history["reference"].get(f, 0) > 0 and losses[f] > 0}
    previous = history["versions"][-1]["multipliers"]
    if not progress:
        return dict(previous)
    mean = math.exp(sum(math.log(v) for v in progress.values()) / len(progress))
    multipliers = dict(previous)
    for family, value in progress.items():
        change = min(1 + max_step, max(1 - max_step, (value / mean) ** rate))
        multipliers[family] = min(max_ratio, max(1 / max_ratio, previous.get(family, 1.0) * change))
    history["versions"].append({"version": history["versions"][-1]["version"] + 1, "step": step,
                                "multipliers": multipliers,
                                "phase": history["versions"][-1].get("phase", "main")})
    return dict(multipliers)


def set_phase(history, phase, step):
    """Append a version that switches the hierarchical sampling phase (same multipliers).
    Returns True when a version was added."""
    last = history["versions"][-1]
    if last.get("phase", "main") == phase:
        return False
    history["versions"].append({"version": last["version"] + 1, "step": step,
                                "multipliers": dict(last["multipliers"]), "phase": phase})
    return True


class AdaptiveWeights:
    """Worker-side reader. Rechecks the file at most every `interval` seconds."""

    def __init__(self, path, interval=10.0):
        self.path, self.interval = Path(path), interval
        self.versions = {0: {}}
        self.phases = {0: "main"}
        self._checked, self._mtime = 0.0, None

    def _reload(self):
        try:
            mtime = os.stat(self.path).st_mtime_ns
        except FileNotFoundError:
            return
        if mtime != self._mtime:
            data = json.loads(self.path.read_text())
            self.versions = {v["version"]: v["multipliers"] for v in data["versions"]}
            self.phases = {v["version"]: v.get("phase", "main") for v in data["versions"]}
            self._mtime = mtime

    def latest(self):
        now = time.monotonic()
        if now - self._checked >= self.interval:
            self._checked = now
            self._reload()
        return max(self.versions)

    def get(self, version):
        if version not in self.versions:
            self._reload()
        if version not in self.versions:
            raise ValueError(f"Adaptive weight version {version} missing from {self.path}")
        return self.versions[version]

    def phase(self, version):
        """Hierarchical sampling phase of a version ("main" before the late phase)."""
        self.get(version)
        return self.phases.get(version, "main")
