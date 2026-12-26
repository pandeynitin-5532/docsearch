from fastapi.testclient import TestClient

from docsearch.api.main import app


def test_health_and_meta_endpoints():
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.headers.get("X-Content-Type-Options") == "nosniff"
    data = r.json()
    assert data["status"] == "ok"
    assert data["indexed_docs"] > 0

    meta = client.get("/api/meta")
    assert meta.status_code == 200
    assert "3.12" in meta.json()["versions"]


def test_search_autocomplete_rag_and_compare_flow():
    client = TestClient(app)

    s = client.post("/api/search", json={"query": "pattern matching", "mode": "hybrid", "version": "3.12", "top_k": 5})
    assert s.status_code == 200
    payload = s.json()
    assert payload["total"] > 0
    assert all(item["version"] == "3.12" for item in payload["results"])

    ac = client.get("/api/autocomplete?q=pat&limit=5")
    assert ac.status_code == 200
    assert len(ac.json()["suggestions"]) > 0

    rag = client.post("/api/rag", json={"question": "How do I use pattern matching?", "version": "3.12", "use_llm": False})
    assert rag.status_code == 200
    rag_json = rag.json()
    assert rag_json["mode"] == "extractive_fallback"
    assert rag_json["invalid_citation_markers"] == []
    assert len(rag_json["citations"]) > 0

    comp = client.post("/api/compare", json={"query": "tomllib", "version_a": "3.11", "version_b": "3.13"})
    assert comp.status_code == 200
    assert comp.json()["status"] in {"unchanged", "modified", "only_in_a", "only_in_b", "not_found"}

    bad_comp = client.post("/api/compare", json={"query": "tomllib", "version_a": "3.12", "version_b": "3.12"})
    assert bad_comp.status_code == 400

    bad_search = client.post("/api/search", json={"query": "", "mode": "hybrid"})
    assert bad_search.status_code == 422

    hist = client.get("/api/history?limit=10")
    assert hist.status_code == 200
    assert len(hist.json()["items"]) >= 1
