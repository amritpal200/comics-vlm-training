"""Rank-zero checkpoint completion, best selection and conservative retention."""
import json
import math
from pathlib import Path
import re
import shutil


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


class CheckpointPolicy:
    def __init__(self, root, keep_last=0, save_best=False, metric="val/macro_family_loss",
                 protected_steps=()):
        if keep_last < 0:
            raise ValueError("checkpoint_keep_last must be nonnegative")
        if any(step < 1 for step in protected_steps):
            raise ValueError("Protected checkpoint steps must be positive")
        self.protected_steps = set(protected_steps)
        self.root = Path(root).resolve()
        self.keep_last, self.save_best, self.metric = keep_last, save_best, metric
        self.best = None

    def restore(self, checkpoint):
        # Restore the selection state AT the resumed step, not a later run state.
        path = Path(checkpoint) / "checkpoint_complete.json"
        if path.exists():
            self.best = json.loads(path.read_text()).get("best")

    def complete(self, step, metrics=None):
        checkpoint = self.root / f"checkpoint-step-{step}"
        if not checkpoint.is_dir() or checkpoint.is_symlink():
            raise ValueError("Expected a real checkpoint directory")
        metrics = metrics or {}
        if self.save_best and metrics and self.metric not in metrics:
            raise ValueError(f"Validation did not return best-checkpoint metric: {self.metric}")
        value = metrics.get(self.metric)
        identity = metrics.get("val/manifest_sha256")
        if self.save_best and value is not None and math.isfinite(float(value)):
            if not identity:
                raise ValueError("Best selection requires fixed validation manifest identity")
            comparable = (self.best and self.best["metric"] == self.metric
                          and self.best["manifest_sha256"] == identity
                          and (Path(self.best["path"]) / "checkpoint_complete.json").is_file())
            if not comparable or float(value) < self.best["value"]:
                self.best = {"step": step, "path": str(checkpoint), "metric": self.metric,
                             "value": float(value), "manifest_sha256": identity}
        record = {"version": 1, "step": step, "best": self.best, "validation": metrics}
        atomic_json(checkpoint / "checkpoint_complete.json", record)
        if self.best:
            atomic_json(self.root / "best_checkpoint.json", self.best)
        if not self.keep_last:
            return []
        managed = []
        for path in self.root.iterdir():
            match = re.fullmatch(r"checkpoint-step-(\d+)", path.name)
            if not match or path.is_symlink() or not path.is_dir():
                continue
            marker = path / "checkpoint_complete.json"
            if not marker.is_file() or marker.is_symlink():
                continue
            metadata = json.loads(marker.read_text())
            number = int(match[1])
            if metadata.get("version") == 1 and metadata.get("step") == number:
                managed.append((number, path))
        protected = {p for _, p in sorted(managed, reverse=True)[:self.keep_last]}
        protected |= {p for number, p in managed if number in self.protected_steps}
        protected.add(checkpoint)
        if self.best:
            protected.add(Path(self.best["path"]))
        removed = []
        for _, path in sorted(managed):
            if path not in protected:
                shutil.rmtree(path)
                removed.append(str(path))
        return removed
