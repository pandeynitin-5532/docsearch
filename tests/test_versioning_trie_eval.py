from docsearch.autocomplete.trie import AutocompleteTrie
from docsearch.evaluation.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from docsearch.hybrid.rrf import HybridRetriever
from docsearch.versioning.compare import check_feature_availability, compare_versions
from docsearch.versioning.detector import detect_version_intent


def test_version_intent_detection():
    intent = detect_version_intent("What changed between Python 3.11 and 3.12?", ["3.11", "3.12", "3.13"])
    assert intent.is_comparison is True
    assert intent.mentioned_versions == ["3.11", "3.12"]

    avail = detect_version_intent("Is JIT available in 3.13?", ["3.11", "3.12", "3.13"])
    assert avail.is_availability_check is True
    assert avail.suggested_filter == "3.13"


def test_compare_versions_detects_modifications(sample_hybrid: HybridRetriever):
    comp = compare_versions(sample_hybrid, "match statement", "3.11", "3.12")
    assert comp.status == "modified"
    assert 0.5 < comp.similarity_ratio < 1.0
    assert len(comp.unified_diff) > 0


def test_feature_availability_matrix(sample_hybrid: HybridRetriever):
    matrix = check_feature_availability(sample_hybrid, "JIT compiler", ["3.11", "3.12", "3.13"])
    by_ver = {row["version"]: row for row in matrix}
    assert by_ver["3.13"]["documented"] is True
    assert by_ver["3.11"]["documented"] is False


def test_trie_prefix_autocomplete_ranks_by_weight():
    trie = AutocompleteTrie()
    trie.insert("pathlib", weight=2)
    trie.insert("pattern matching", weight=10)
    trie.insert("partial", weight=5)
    sug = trie.suggest("pat", limit=5)
    assert sug[0]["term"] == "pattern matching"
    assert all(s["term"].lower().startswith("pat") for s in sug)


def test_ir_metrics_math():
    rels = [0, 2, 1, 0, 0]
    assert precision_at_k(rels, 5) == 0.4
    assert recall_at_k(rels, 2, 5) == 1.0
    assert reciprocal_rank(rels) == 0.5
    assert 0.0 < ndcg_at_k(rels, [2, 1], 5) < 1.0
    assert ndcg_at_k([2, 1], [2, 1], 2) == 1.0
