"""Training supervision excludes legacy old_annotations references."""
from comic_maestro.instructions.compact import CompactResolver


class TrainingCompactResolver(CompactResolver):
    def decode(self, value):
        if isinstance(value, dict) and (set(value) == {"$ref"} or set(value) == {"$box"}):
            reference = next(iter(value.values()))
            path = self.tasks["annotation_paths"][reference]
            if path == "/old_annotations" or path.startswith("/old_annotations/"):
                from data.comic_tasks import NoTask
                raise NoTask("legacy_annotation_reference")
        return super().decode(value)
