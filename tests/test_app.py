"""Run the Streamlit app without a browser. Search and model are replaced."""
import pytest
from streamlit.testing.v1 import AppTest

from src import config, rag_pipeline, vector_store
from src.prompts import NOT_FOUND

HIT = {"document": "demo.pdf", "page_number": 2, "chunk_id": "demo-p2-c1",
       "text": "Fee text.", "score": 0.7, "is_demo": True, "number": 1}


@pytest.mark.parametrize("result", [
    rag_pipeline.Result("answered", "The fee is 1.5 percent [1].", [HIT], [HIT]),
    rag_pipeline.Result("not_found", NOT_FOUND),
])
def test_question_shows_the_result(monkeypatch, result):
    monkeypatch.setattr(vector_store, "load_store", lambda _: (None, []))
    monkeypatch.setattr(rag_pipeline, "answer_question", lambda *_: result)
    app = AppTest.from_file(str(config.ROOT_DIR / "app.py"), default_timeout=60).run()
    app.chat_input[0].set_value("What is the fee?").run()

    assert not app.exception
    shown = app.markdown if result.status == "answered" else app.info
    assert any(result.answer in element.value for element in shown)