"""Streamlit chat interface. Run: streamlit run app.py"""
import streamlit as st

from src import config, indexer, rag_pipeline, vector_store
from src.llm_client import LLMError

COLLECTIONS = {"Demo policies (fictional)": "sample", "My uploaded PDFs": "uploads"}


def show_passage(hit: dict, label: str) -> None:
    with st.expander(f"{label} {hit['document']}, page {hit['page_number']}"):
        if hit["is_demo"]:
            st.caption("Fictional demo document, not real bank policy")
        st.caption(f"Chunk {hit['chunk_id']} | similarity {hit['score']:.3f}")
        st.code(hit["text"], language=None, wrap_lines=True)  # shown as plain text


def show_result(result) -> None:
    if result.status == "answered":
        st.markdown(result.answer.replace("$", r"\$"))  # "$" would start a formula
        for hit in result.sources:
            show_passage(hit, f"[{hit['number']}]")
    elif result.status == "not_found":
        st.info(result.answer)
    else:
        st.warning(result.answer)
        for hit in result.retrieved:
            show_passage(hit, "Retrieved:")


def upload_panel() -> None:
    files = st.file_uploader("PDF files", type="pdf", accept_multiple_files=True)
    st.caption("Indexing replaces your previous uploads. Scanned PDFs are not supported.")
    if st.button("Index these files", disabled=not files):
        try:
            with st.spinner("Indexing..."):
                indexer.save_uploads([(f.name, f.getvalue()) for f in files], config.UPLOAD_DIR)
                pages, count, warnings = indexer.build_from_folder(
                    config.UPLOAD_DIR, config.INDEX_DIR / "uploads"
                )
        except (ValueError, OSError) as error:
            st.error(str(error))
            return
        for warning in warnings:
            st.warning(warning)
        st.success(f"Indexed {pages} pages into {count} chunks.")
        st.session_state.get("history", {}).pop("uploads", None)  # old answers are stale


def main() -> None:
    st.set_page_config(page_title="Banking FAQ Assistant")
    st.title("Banking FAQ & Policy Assistant")
    st.caption("Answers come from the selected documents. Check the sources. "
               "Each question is answered on its own.")

    with st.sidebar:
        folder = COLLECTIONS[st.radio("Documents", list(COLLECTIONS))]
        if folder == "uploads":
            upload_panel()

    history = st.session_state.setdefault("history", {}).setdefault(folder, [])
    for question, result in history:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            show_result(result)

    question = st.chat_input("Ask about a policy")
    if question and question.strip():
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching and answering..."):
                    index, chunks = vector_store.load_store(config.INDEX_DIR / folder)
                    result = rag_pipeline.answer_question(question, index, chunks)
            except FileNotFoundError:
                st.error("No index yet. For demo policies run `python -m scripts.ingest`; "
                         "for your own files, upload and index them first.")
            except (ValueError, LLMError) as error:
                st.error(str(error))
            else:
                show_result(result)
                history.append((question, result))


main()