"""Streamlit UI for Book-Grounded Verbatim PYQ Answering & Figure Box Review (§12, §13)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import pymupdf
import streamlit as st

from src.config import settings
from src.db import CorpusDB
from src.ingest.figures import save_figure_clip
from src.query.diagrams import render_page_png
from src.query.export import export_answers_markdown, export_answers_pdf
from src.query.pipeline import AnswerResult, answer_question
from src.query.pyq_parser import parse_pyq_paper, split_pyq_questions
from src.query.rerank import Reranker
from src.query.retrieve import HybridRetriever

st.set_page_config(page_title="Book-Grounded PYQ RAG", layout="wide")


@st.cache_resource
def _load_pipeline():
    settings.ensure_directories()
    db = CorpusDB()
    db.init_schema()
    retriever = HybridRetriever(db=db)
    reranker = Reranker()
    return db, retriever, reranker


db, retriever, reranker = _load_pipeline()

st.title("Book-grounded PYQ answering RAG")

tab_answer, tab_review = st.tabs(["Ask or answer PYQ", "Figure box review and re-crop"])

with tab_answer:
    col_in, col_ans, col_diag = st.columns([1.0, 1.4, 1.0])

    with col_in:
        st.subheader("PYQ input")
        input_mode = st.segmented_control(
            "Input type",
            ["Single Question", "PYQ Text / Paper PDF"],
            default="Single Question",
            key="input_mode",
        ) or "Single Question"
        mode = st.selectbox(
            "Selector mode",
            ["extractive", "llm"],
            index=0 if settings.selector_mode == "extractive" else 1,
            key="selector_mode",
        )
        expand = st.checkbox("Hosted LLM query expansion", value=False, key="use_expand")
        marks_override = st.number_input(
            "Marks (0 = auto-detect)", min_value=0, max_value=25, value=0, key="marks_override"
        )

        results: list[AnswerResult] = []
        if input_mode == "Single Question":
            q_text = st.text_area(
                "Paste PYQ question",
                height=140,
                placeholder="e.g., Explain the brachial plexus and Erb's palsy. [5 marks]",
                key="single_question_text",
            )
            if st.button("Get verbatim answer", type="primary", key="submit_single") and q_text.strip():
                with st.spinner("Retrieving and verifying verbatim lines..."):
                    res = answer_question(
                        question=q_text.strip(),
                        db=db,
                        retriever=retriever,
                        reranker=reranker,
                        marks=marks_override or None,
                        mode=mode,
                        use_llm_expansion=expand,
                    )
                    st.session_state["results"] = [res]
        else:
            paper_pdf = st.file_uploader("Upload PYQ Paper PDF", type=["pdf"])
            multi_text = st.text_area("Or paste multiple numbered questions", height=120)
            if st.button("Answer Paper", type="primary"):
                parsed_qs = []
                if paper_pdf is not None:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(paper_pdf.read())
                        tmp_path = Path(tmp.name)
                    try:
                        parsed_qs = parse_pyq_paper(tmp_path)
                    finally:
                        tmp_path.unlink(missing_ok=True)
                elif multi_text.strip():
                    parsed_qs = split_pyq_questions(multi_text)

                if parsed_qs:
                    batch_res = []
                    with st.spinner(f"Answering {len(parsed_qs)} questions..."):
                        for pq in parsed_qs:
                            batch_res.append(
                                answer_question(
                                    question=pq.text,
                                    db=db,
                                    retriever=retriever,
                                    reranker=reranker,
                                    qid=pq.qid,
                                    marks=marks_override or pq.marks,
                                    mode=mode,
                                    use_llm_expansion=expand,
                                )
                            )
                    st.session_state["results"] = batch_res

        results = st.session_state.get("results", [])
        if results:
            st.divider()
            md_bytes = export_answers_markdown(results).encode("utf-8")
            st.download_button(
                "Download Markdown",
                data=md_bytes,
                file_name="pyq_answers.md",
                mime="text/markdown",
            )
            pdf_out = settings.processed_dir / "pyq_answers_export.pdf"
            export_answers_pdf(results, pdf_out)
            st.download_button(
                "Download PDF",
                data=pdf_out.read_bytes(),
                file_name="pyq_answers.pdf",
                mime="application/pdf",
            )

    with col_ans:
        st.subheader("Verbatim Answer")
        if not results:
            st.info("Submit a PYQ on the left to view exact book-grounded lines.")
        for res in results:
            st.markdown(f"**{res.qid}. {res.question}**")
            if res.status == "not_found" or not res.lines:
                st.warning(res.message or "Not found in the designated books.")
                continue

            st.caption(f"Verbatim verified: {res.verbatim_verified} | Lines: {len(res.lines)}")
            for idx, ln in enumerate(res.lines):
                p_lbl = (
                    f"p. {ln['page_printed']} (PDF p. {ln['page_physical']})"
                    if ln.get("page_printed")
                    else f"p. {ln['page_physical']}"
                )
                st.markdown(f'> "{ln["text"]}"  \n> — **{ln["book"]}**, {p_lbl} `{ln["sid"]}`')
                if st.button("View highlighted page", key=f"vp_{res.qid}_{idx}_{ln['sid']}"):
                    book_row = db.get_book(ln["book_id"])
                    if book_row:
                        out_png = settings.pages_dir / f"{ln['book_id']}_p{ln['page_physical']}_{ln['sid'].replace(':', '_')}.png"
                        render_page_png(
                            Path(book_row["file_path"]),
                            ln["page_physical"],
                            out_png,
                            highlight_texts=[ln["text"]],
                        )
                        st.image(
                            str(out_png),
                            caption=f"{ln['book']} - PDF p. {ln['page_physical']}",
                            alt=f"Textbook page {ln['page_physical']} from {ln['book']} with selected verbatim sentence highlighted",
                            width="stretch",
                        )

    with col_diag:
        st.subheader("Relevant diagrams")
        if not results:
            st.info("Matching textbook diagrams and page numbers appear here.")
        for res in results:
            if res.status == "not_found":
                continue
            if not res.diagrams:
                st.caption(f"{res.qid}: No diagram found in the designated books.")
                continue
            for d in res.diagrams:
                pstr = d.get("page_printed") or d.get("page_physical")
                cap = f"{d['book']}, p. {pstr} ({d.get('fig_label') or 'Figure'}) | conf={d['confidence']}"
                if Path(d["image_path"]).exists():
                    alt_txt = d.get("caption") or f"Extracted textbook diagram {d.get('fig_label') or d['fid']} from {d['book']}"
                    st.image(d["image_path"], caption=cap, alt=alt_txt, width="stretch")
                if d.get("caption"):
                    st.caption(d["caption"])
                if st.button("Full-page fallback", key=f"fp_{res.qid}_{d['fid']}"):
                    book_row = db.get_book(d["book_id"])
                    if book_row:
                        out_png = settings.pages_dir / f"{d['book_id']}_p{d['page_physical']}_full.png"
                        render_page_png(Path(book_row["file_path"]), d["page_physical"], out_png)
                        st.image(
                            str(out_png),
                            caption=f"Full page {d['page_physical']}",
                            alt=f"Full textbook page {d['page_physical']} from {d['book']} containing {d.get('fig_label') or 'diagram'}",
                            width="stretch",
                        )

with tab_review:
    st.subheader("Manual figure bounding-box adjustment")
    books = db.list_books()
    if not books:
        st.info("No books registered yet.")
    else:
        book_ids = [b["book_id"] for b in books]
        sel_bid = st.selectbox("Select book", book_ids, key="review_book")
        figs = db.list_book_figures(sel_bid)
        if not figs:
            st.warning(f"No figures extracted yet for {sel_bid}. Run `python -m src.cli extract-figures -b {sel_bid}`.")
        else:
            fid_list = [f"{f['fid']} | p.{f['page_phys']} | {f.get('fig_label') or 'unlabeled'}" for f in figs]
            chosen_idx = st.selectbox(
                "Select figure",
                range(len(figs)),
                format_func=lambda i: fid_list[i],
                key="review_figure",
            )
            fig = figs[chosen_idx]
            c1, c2 = st.columns(2)
            with c1:
                if Path(fig["image_path"]).exists():
                    st.image(
                        fig["image_path"],
                        caption=f"Current crop: {fig['fid']}",
                        alt=fig.get("caption") or f"Cropped textbook figure {fig['fid']} on page {fig['page_phys']}",
                        width="stretch",
                    )
            with c2:
                bbox = json.loads(fig["bbox"])
                x0 = st.number_input("x0", value=float(bbox[0]))
                y0 = st.number_input("y0", value=float(bbox[1]))
                x1 = st.number_input("x1", value=float(bbox[2]))
                y1 = st.number_input("y1", value=float(bbox[3]))
                if st.button("Re-crop & Save"):
                    book_row = db.get_book(sel_bid)
                    if book_row:
                        with pymupdf.open(book_row["file_path"]) as doc:
                            page = doc[fig["page_phys"] - 1]
                            save_figure_clip(page, (x0, y0, x1, y1), Path(fig["image_path"]), dpi=250)
                        with db.conn:
                            db.conn.execute(
                                "UPDATE figures SET bbox = ? WHERE fid = ?",
                                (json.dumps([x0, y0, x1, y1]), fig["fid"]),
                            )
                        st.success(f"Updated crop for {fig['fid']}.")
                        st.rerun()
