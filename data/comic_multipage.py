"""Extend legacy catalog recipes to four pages without rewriting their metadata."""
from data.comic_resolver import TrainingCompactResolver
from comic_maestro.instructions.multipage import MultiPageResolver, consecutive


class TrainingMultiPageResolver(MultiPageResolver):
    def __init__(self, documents, catalog, *, context_sizer=None):
        if len(documents) not in (2, 3, 4):
            raise ValueError("Training multi-page tasks require 2, 3 or 4 pages")
        if any(not consecutive(a, b) for a, b in zip(documents, documents[1:])):
            raise ValueError("Pages must be consecutive and in the same sequence")
        # Reuse the installed data package's initialization and dynamic task
        # implementations. Its legacy constructor accepts at most three pages.
        # available() is lazy, so append page four before any tasks are resolved.
        super().__init__(documents[:3], catalog, context_sizer=context_sizer)
        self.resolvers = [TrainingCompactResolver(document, catalog) for document in documents]
        if len(documents) == 4:
            self.data.append(documents[3]["tasks"]["multi_page"])
