"""Version-aware search, comparison, and feature-availability analysis (Stage 7)."""

from docsearch.versioning.compare import (
    VersionComparison,
    check_feature_availability,
    compare_versions,
)
from docsearch.versioning.detector import detect_version_intent

__all__ = [
    "VersionComparison",
    "check_feature_availability",
    "compare_versions",
    "detect_version_intent",
]
