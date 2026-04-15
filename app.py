
import streamlit as st
from src.core.pipeline import RAGPipeline
import os

st.set_page_config(page_title="MedQuest", page_icon="⚕️", layout="wide")

@st.cache_resource
def get_pipeline():
    if not os.path.exists('index'):
        st.toast("No index found. Starting indexing process...")
        pipeline = RAGPipeline()
        with st.spinner("Indexing documents... This may take a while."):
            pipeline.index_documents()
        st.toast("Indexing complete!")
    else:
        pipeline = RAGPipeline()
        with st.spinner("Loading existing index..."):
            pipeline.load_index()
        st.toast("Index loaded.")
    return pipeline

def render_chat_history():
    for message in st.session_state.history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

def main():
    st.title("⚕️ MedQuest: Your Medical Knowledge Navigator")

    pipeline = get_pipeline()

    if "history" not in st.session_state:
        st.session_state.history = []

    # Sidebar for settings
    with st.sidebar:
        st.header("About MedQuest")
        st.info("MedQuest is a RAG-based Question Answering system for medical documents. Ask any question about the indexed documents, and MedQuest will find the answer for you.")
        st.header("Controls")
        use_hybrid_search = st.checkbox("Use Hybrid Search", value=True)
        top_k = st.slider("Top K documents", min_value=1, max_value=10, value=5)
        if st.button("Re-index Documents"):
            st.cache_resource.clear()
            st.rerun()

    # Main layout with three columns
    col1, col2 = st.columns([2, 1])

    with col1:
        st.header("Chat")
        render_chat_history()

        if prompt := st.chat_input("Ask your question..."):
            st.session_state.history.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.spinner("Thinking..."):
                result = pipeline.query(prompt, k=top_k, use_hybrid=use_hybrid_search)
                answer = result['answer']
                sources = result['sources']
                
                st.session_state.history.append({"role": "assistant", "content": answer})
                st.session_state.sources = sources

                with st.chat_message("assistant"):
                    st.markdown(answer)
                
                # Rerun to update the sources panel immediately
                st.rerun()

    with col2:
        st.header("Sources")
        if "sources" in st.session_state and st.session_state.sources:
            for i, source in enumerate(st.session_state.sources):
                with st.expander(f"Source {i+1}: {os.path.basename(source['path'])}"):
                    st.markdown(f"**Path:** {source['path']}")
                    st.markdown(f"**Page:** {source.get('page', 'N/A')}")
                    st.markdown(f"**Confidence:** {source['score']:.2f}")
                    st.markdown(f"""**Snippet:**
```{source['snippet']}```""")
        else:
            st.info("Sources for the latest answer will appear here.")


if __name__ == "__main__":
    main()