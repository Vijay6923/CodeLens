"""Exception hierarchy. Catch ``CodeLensError`` to handle any expected failure."""


class CodeLensError(Exception):
    """Base class for all expected CodeLens errors."""


class InvalidRepositoryError(CodeLensError):
    """The repository URL or local path is invalid or unsafe."""


class RepositoryCloneError(CodeLensError):
    """Cloning a repository failed."""


class RepositoryTooLargeError(CodeLensError):
    """The repository exceeds a configured file-count or size limit."""


class EmbeddingError(CodeLensError):
    """Generating embeddings failed."""


class GenerationError(CodeLensError):
    """The LLM call failed or is not configured."""


class VectorStoreError(CodeLensError):
    """A vector-store operation failed or the index is inconsistent with the request."""
