import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from server import app  # noqa: E402


def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_pages_render():
    c = client()
    for url in ("/", "/evaluate", "/runs", "/playground"):
        assert c.get(url).status_code == 200, url


def test_ask_api_with_reference():
    r = client().post("/api/ask", json={"question": "How long does Kafka keep messages by default?",
                                        "reference": "Seven days by default.", "retriever": "bm25", "k": 3})
    data = r.get_json()
    assert r.status_code == 200
    assert "seven days" in data["answer"].lower()
    assert set(data["scores"]) == {"faithfulness", "answer_relevancy", "context_precision",
                                   "context_recall", "answer_correctness"}
    assert len(data["contexts"]) == 3


def test_ask_requires_question():
    assert client().post("/api/ask", json={"question": ""}).status_code == 400


def test_unknown_run_404():
    assert client().get("/runs/does-not-exist").status_code == 404
