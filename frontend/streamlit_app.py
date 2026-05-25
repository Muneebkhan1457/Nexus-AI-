from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import time

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nexusai.core.config import get_settings
from nexusai.core.graph import ResearchGraph, run_research
from nexusai.core.models import ResearchRequest
from nexusai.retrieval.uploads import SUPPORTED_SUFFIXES, save_uploaded_document


DEFAULT_MAX_SUBQUERIES = 4
DEFAULT_MAX_ITERATIONS = 1


st.set_page_config(page_title="Nexus AI", page_icon="N", layout="wide")

settings = get_settings()

if "uploaded_document_names" not in st.session_state:
    st.session_state.uploaded_document_names = []
if "uploaded_labels" not in st.session_state:
    st.session_state.uploaded_labels = []


def stream_text(text: str):
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.015)


st.title("Nexus AI")
st.caption("Ask anything. Upload documents when you want answers from your own files.")

uploaded_files = st.file_uploader(
    "Upload documents",
    type=[suffix.removeprefix(".") for suffix in sorted(SUPPORTED_SUFFIXES)],
    accept_multiple_files=True,
)

if uploaded_files:
    saved_count = 0
    for uploaded_file in uploaded_files:
        already_saved = uploaded_file.name in st.session_state.uploaded_labels
        if already_saved:
            continue
        result = save_uploaded_document(
            uploaded_file.name,
            uploaded_file.getvalue(),
            settings.documents_path,
        )
        if result.get("success"):
            st.session_state.uploaded_labels.append(uploaded_file.name)
            st.session_state.uploaded_document_names.append(result["indexed_filename"])
            saved_count += 1
        else:
            st.error(f"Failed to save {uploaded_file.name}: {result.get('error')}")
    if saved_count:
        st.success(f"Uploaded {saved_count} document(s).")

if st.session_state.uploaded_labels:
    st.caption("Uploaded: " + ", ".join(st.session_state.uploaded_labels))

query = st.text_area(
    "What would you like to know?",
    placeholder="Example: What are the main findings in my uploaded documents?",
    height=110,
)

if st.button("Ask Nexus AI", type="primary", use_container_width=True):
    if not query.strip():
        st.warning("Please enter a question.")
        st.stop()

    has_documents = bool(st.session_state.uploaded_document_names)

    request = ResearchRequest(
        query=query,
        max_subqueries=DEFAULT_MAX_SUBQUERIES,
        max_iterations=DEFAULT_MAX_ITERATIONS,
        include_web=True,
        include_documents=has_documents,
        document_names=list(st.session_state.uploaded_document_names) if has_documents else [],
    )

    status_container = st.status("🚀 Researching with Nexus AI...", expanded=True)
    
    with status_container:
        st.write("🔍 Planning research strategy...")
        # Start timer for internal tracking
        start_time = time.time()
        
        # Initialize loop correctly for Streamlit
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        try:
            # Step 1: Planning
            graph = ResearchGraph(settings)
            subqueries = loop.run_until_complete(graph.planner.plan(request))
            st.write(f"✅ Generated {len(subqueries)} targeted subqueries.")
            
            # Step 2: Retrieval
            st.write("🌐 Retrieving evidence from web and documents...")
            docs = loop.run_until_complete(graph.retrievers.retrieve(
                subqueries,
                include_web=request.include_web,
                include_documents=request.include_documents,
                document_names=request.document_names,
            ))
            st.write(f"✅ Found {len(docs)} relevant source chunks.")
            
            # Step 3: Analysis
            st.write("🧠 Analyzing evidence and extracting facts...")
            claims = loop.run_until_complete(graph.extractor.extract(docs))
            st.write(f"✅ Extracted {len(claims)} verified claims.")
            
            # Step 4: Final Synthesis
            st.write("✍️ Synthesizing final report...")
            ranked = loop.run_until_complete(graph.ranker.rank(claims))
            supervised = loop.run_until_complete(graph.supervisor.resolve(ranked))
            report = loop.run_until_complete(graph.reporter.generate(
                request, supervised, ranked, iterations=1
            ))
            
            elapsed = time.time() - start_time
            status_container.update(label=f"✨ Research complete in {elapsed:.1f}s", state="complete", expanded=False)
        except Exception as e:
            status_container.update(label="❌ Research failed", state="error", expanded=True)
            st.error(f"An error occurred during research: {str(e)}")
            st.stop()
        finally:
            loop.close()

    st.write_stream(stream_text(report.answer))

    with st.expander("Sources"):
        if not report.sources:
            st.write("No sources found.")
        for source in report.sources:
            if source.url and source.url.startswith("http"):
                st.markdown(f"- [{source.title}]({source.url})")
            else:
                st.markdown(f"- {source.title}")

    with st.expander("Evidence"):
        for claim in report.claims:
            st.markdown(f"- {claim.text}")
