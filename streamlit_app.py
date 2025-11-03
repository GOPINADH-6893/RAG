import streamlit as st
import os
from src.vectorstore import FaissVectorStore
from src.qa_system import CPUOptimizedQA

st.set_page_config(page_title="Document Q&A", page_icon="📚", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .stTextInput > div > div > input {
        background-color: #f0f2f6;
    }
</style>
""", unsafe_allow_html=True)

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "qa_system" not in st.session_state:
    st.session_state.qa_system = None

# Sidebar
with st.sidebar:
    st.title("📚 Document Q&A System")
    st.markdown("---")
    
    # Model selection
    model_choice = st.selectbox(
        "Select any Model",
        ["qwen2:1.5b", "gemma2:2b", "tinyllama"],
        index=0
    )
    
    # Answer mode selection
    mode = st.radio(
        "Answer Source",
        ["docs", "ollama", "web"],
        format_func=lambda x: {
            "docs": "📄 Documents Only",
            "ollama": "🤖 Hybrid (Docs + AI)",
            "web": "🌐 Web Search"
        }[x]
    )
    
    st.markdown("---")
    st.subheader("📁 Vector Store")
    
    # Load existing index
    if st.button("📂 Load Vector Store"):
        if os.path.exists("faiss_store/faiss.index"):
            with st.spinner("Loading vector store..."):
                try:
                    vectorstore = FaissVectorStore(
                        persist_dir="faiss_store",
                        embedding_model="all-MiniLM-L6-v2"
                    )
                    vectorstore.load()
                    st.session_state.qa_system = CPUOptimizedQA(
                        vectorstore,
                        ollama_model=model_choice
                    )
                    st.success("✅ Vector store loaded!")
                except Exception as e:
                    st.error(f"Error loading: {e}")
        else:
            st.error("❌ faiss_store folder not found!")
    
    st.markdown("---")
    
    # Clear chat button
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.rerun()
    
    st.markdown("---")
    st.markdown("### ℹ️ How to Use")
    st.markdown("""
    1. Click **Load Vector Store**
    2. Select your preferred mode
    3. Ask questions in the chat
    4. Type "summarize" for document summaries
    """)

# Main chat interface
st.title("💬 Chat with Your Documents")

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "source" in msg:
            st.caption(f"*Source: {msg['source']}*")

# Chat input
if prompt := st.chat_input("Ask a question about your documents..."):
    # Check if system is ready
    if not st.session_state.qa_system:
        st.warning("⚠️ Please load the vector store first using the sidebar!")
    else:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = st.session_state.qa_system.answer(prompt, mode)
                response = result["answer"]
                source = result["source"]
                
                st.markdown(response)
                st.caption(f"*Source: {source}*")
                
                # Add assistant message
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "source": source
                })
