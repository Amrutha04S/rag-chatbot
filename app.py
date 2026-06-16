import streamlit as st
import tempfile, os
from rag_engine import build_rag_chain

st.set_page_config(page_title="DocChat AI", page_icon="🤖", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .main { background-color: #0f1117; }
    .stChatMessage { border-radius: 12px; padding: 8px; }
    .sidebar-title { font-size: 22px; font-weight: 700; color: #ffffff; margin-bottom: 4px; }
    .sidebar-sub { font-size: 13px; color: #aaaaaa; margin-bottom: 20px; }
    .status-box { background: #1e2130; border-radius: 10px; padding: 12px 16px; margin-top: 12px; font-size: 13px; color: #cccccc; }
    .tag { background: #2e3250; color: #7c85f5; padding: 3px 10px; border-radius: 99px; font-size: 11px; margin-right: 4px; }
</style>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown('<div class="sidebar-title">🤖 DocChat AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">Chat with any PDF using AI</div>', unsafe_allow_html=True)
    
    st.markdown("**Upload your PDF**")
    uploaded_file = st.file_uploader("", type="pdf", label_visibility="collapsed")
    
    if uploaded_file:
        st.markdown(f"""
        <div class="status-box">
            📄 <b>{uploaded_file.name}</b><br>
            <span style="color:#4caf50">● Ready to chat</span>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("**Tech Stack**")
    st.markdown('<span class="tag">LangChain</span><span class="tag">FAISS</span><span class="tag">Groq LLaMA</span><span class="tag">HuggingFace</span>', unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("**How it works**")
    st.markdown("""
    1. Upload any PDF
    2. AI reads & indexes it
    3. Ask questions naturally
    4. Get accurate answers
    """)

# Main area
if not uploaded_file:
    st.markdown("## 👋 Welcome to DocChat AI")
    st.markdown("Upload a PDF from the sidebar to get started.")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("📚 **Research Papers**\nAsk questions about any academic paper")
    with col2:
        st.info("📖 **Study Notes**\nChat with your college notes")
    with col3:
        st.info("📋 **Any Document**\nWorks with any PDF you upload")

else:
    if "chain" not in st.session_state or st.session_state.get("file_name") != uploaded_file.name:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
            f.write(uploaded_file.read())
            tmp_path = f.name
        
        with st.spinner("📖 Reading and indexing your PDF..."):
            st.session_state.chain = build_rag_chain(tmp_path)
            st.session_state.file_name = uploaded_file.name
            st.session_state.messages = []
        os.unlink(tmp_path)
        st.success("✅ Ready! Ask me anything about your document.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # Chat input
    if question := st.chat_input("Ask anything about your PDF..."):
        with st.chat_message("user"):
            st.write(question)
        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = st.session_state.chain(question)
            st.write(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})