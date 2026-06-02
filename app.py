import streamlit as st
from src.document_processor import TextDocumentHandler
from src.retriever import DocumentSearcher
from src.generator import ResponseGenerator
from src.rag_pipeline import RAGProcessor
import os
import shutil
import re
from typing import List, Tuple
from datetime import datetime

# Streamlit page setup
st.set_page_config(
    page_title="Amlgo AI - Smart Document Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for both light/dark theme compatibility
st.markdown("""
<style>
    .main {
        padding: 0rem 1rem;
    }
    
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem 2rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    }
    
    .main-header h1 {
        font-size: 2.2rem;
        margin-bottom: 0.5rem;
        font-weight: 700;
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 10px;
    }
    
    .main-header p {
        font-size: 1rem;
        opacity: 0.95;
    }
    
    .amlgo-badge {
        background: rgba(255,255,255,0.2);
        display: inline-block;
        padding: 0.25rem 1rem;
        border-radius: 50px;
        font-size: 0.8rem;
        margin-top: 0.5rem;
    }
    
    .stChatMessage {
        padding: 1rem;
        border-radius: 15px;
        margin-bottom: 1rem;
        animation: fadeIn 0.3s ease-in;
    }
    
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    [data-testid="stChatMessage"][data-testid="user"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
    }
    
    [data-testid="stChatMessage"][data-testid="assistant"] {
        background: var(--secondary-background-color);
        border: 1px solid var(--border-color);
        color: var(--text-color);
    }
    
    .source-text {
        background: var(--secondary-background-color);
        padding: 0.75rem;
        border-radius: 10px;
        font-size: 0.85rem;
        margin-top: 0.5rem;
        border-left: 3px solid #667eea;
        font-family: 'Courier New', monospace;
        color: var(--text-color);
        overflow-x: auto;
    }
    
    .metric-card {
        background: var(--secondary-background-color);
        padding: 1rem;
        border-radius: 12px;
        text-align: center;
        margin: 0.5rem 0;
        border: 1px solid var(--border-color);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.1);
    }
    
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: var(--text-color-secondary);
        margin-top: 0.5rem;
    }
    
    .upload-box {
        border: 2px dashed #667eea;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        background: var(--secondary-background-color);
        transition: all 0.3s ease;
        margin: 1rem 0;
    }
    
    .upload-box:hover {
        border-color: #764ba2;
        transform: scale(1.01);
    }
    
    .info-box {
        background: var(--secondary-background-color);
        padding: 1rem;
        border-radius: 12px;
        margin: 1rem 0;
        border-left: 4px solid #667eea;
        color: var(--text-color);
    }
    
    .success-box {
        background: rgba(76, 175, 80, 0.1);
        padding: 0.75rem;
        border-radius: 8px;
        border-left: 3px solid #4caf50;
        margin: 0.5rem 0;
        color: var(--text-color);
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 500;
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102,126,234,0.3);
    }
    
    [data-testid="stSidebar"] {
        background: var(--secondary-background-color);
        border-right: 1px solid var(--border-color);
    }
    
    .typing-indicator {
        display: inline-flex;
        align-items: center;
        gap: 0.25rem;
        padding: 0.5rem 1rem;
        background: var(--secondary-background-color);
        border-radius: 20px;
        color: var(--text-color);
    }
    
    .typing-indicator span {
        animation: blink 1.4s infinite both;
    }
    
    .typing-indicator span:nth-child(2) { animation-delay: 0.2s; }
    .typing-indicator span:nth-child(3) { animation-delay: 0.4s; }
    
    @keyframes blink {
        0%, 80%, 100% { opacity: 0.3; }
        40% { opacity: 1; }
    }
    
    .example-query-btn {
        background: var(--secondary-background-color);
        border: 1px solid var(--border-color);
        border-radius: 8px;
        padding: 0.6rem;
        margin: 0.3rem 0;
        cursor: pointer;
        transition: all 0.2s;
        color: var(--text-color);
        font-size: 0.85rem;
    }
    
    .example-query-btn:hover {
        background: rgba(102, 126, 234, 0.1);
        border-color: #667eea;
        transform: translateX(4px);
    }
    
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: var(--secondary-background-color);
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb {
        background: #667eea;
        border-radius: 10px;
    }
    
    ::-webkit-scrollbar-thumb:hover {
        background: #764ba2;
    }
    
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    .welcome-section {
        text-align: center;
        padding: 3rem 2rem;
        background: var(--secondary-background-color);
        border-radius: 20px;
        margin: 2rem 0;
    }
    
    .welcome-section h3 {
        margin-bottom: 1rem;
        color: var(--text-color);
    }
    
    .status-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.7rem;
        font-weight: 600;
    }
    
    .status-ready {
        background: #4caf50;
        color: white;
    }
    
    @media (max-width: 768px) {
        .main-header h1 { font-size: 1.5rem; }
        .metric-value { font-size: 1.5rem; }
    }
    
    hr {
        margin: 1rem 0;
        border-color: var(--border-color);
    }
</style>
""", unsafe_allow_html=True)

# Session state variables
if "conversation_log" not in st.session_state:
    st.session_state.conversation_log = []
if "rag_system" not in st.session_state:
    st.session_state.rag_system = None
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0
if "current_doc_name" not in st.session_state:
    st.session_state.current_doc_name = None
if "doc_category" not in st.session_state:
    st.session_state.doc_category = "demo"
if "extracted_suggestions" not in st.session_state:
    st.session_state.extracted_suggestions = []
if "processing_time" not in st.session_state:
    st.session_state.processing_time = 0
if "current_model" not in st.session_state:
    st.session_state.current_model = "HuggingFaceH4/zephyr-7b-beta"
if "use_finetuned" not in st.session_state:
    st.session_state.use_finetuned = False

def save_uploaded_file(uploaded_file):
    """Save uploaded file to data directory"""
    os.makedirs("data", exist_ok=True)
    file_path = os.path.join("data", uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return file_path

def extract_questions_from_text(content: str) -> List[str]:
    """Extract potential questions from document text"""
    extracted_questions = []
    
    lines = content.split('\n')
    for line in lines:
        line = line.strip()
        if any(keyword in line.lower() for keyword in ['what', 'how', 'why', 'when', 'where', 'which']):
            if '?' in line or len(line) > 30:
                if len(line) < 200:
                    extracted_questions.append(line[:100])
    
    headings = re.findall(r'^([A-Z][A-Z\s]+|[0-9]+\.\s+[A-Z][a-z]+)', content, re.MULTILINE)
    for heading in headings[:5]:
        heading = heading.strip()
        if len(heading) > 10:
            extracted_questions.append(f"Explain {heading.lower()}?")
    
    unique_questions = list(dict.fromkeys(extracted_questions))[:10]
    return unique_questions

def get_recommended_queries(doc_type: str, doc_content: str = "") -> List[str]:
    """Generate relevant queries based on document category"""
    
    if doc_type == "demo":
        return [
            "📜 What are the main terms and conditions?",
            "🔒 What is the privacy policy about?",
            "👤 What are the user responsibilities?",
            "⚖️ How is dispute resolution handled?",
            "🚫 What happens in case of breach?",
            "🛡️ What is the data protection policy?",
            "💡 Summarize the key points"
        ]
    else:
        if doc_content:
            extracted = extract_questions_from_text(doc_content)
            if extracted:
                return [f"❓ {q}" for q in extracted[:8]]
        
        return [
            "📄 What is the main purpose of this document?",
            "📋 Summarize the key points",
            "✅ What are the main requirements?",
            "⏰ What are the deadlines mentioned?",
            "👥 Who are the stakeholders?",
            "🎯 What are the action items?",
            "📊 What is the evaluation criteria?"
        ]

def generate_sample_document():
    """Generate a sample document for testing"""
    sample_content = """AMLGO LABS - TERMS AND CONDITIONS

1. ACCEPTANCE OF TERMS
By accessing and using Amlgo Labs services, you agree to be bound by these Terms and Conditions.

2. USER RESPONSIBILITIES
Users must provide accurate information during registration and maintain account confidentiality.

3. PRIVACY POLICY
Amlgo Labs collects personal information including name, email, and usage data. We do not sell your personal information.

4. DATA PROTECTION
All user data is encrypted using industry-standard protocols to prevent unauthorized access.

5. DISPUTE RESOLUTION
Any disputes shall be resolved through binding arbitration rather than in court.

6. TERMINATION
We reserve the right to terminate access for violation of these terms."""
    
    os.makedirs("data", exist_ok=True)
    sample_path = "data/sample_document.txt"
    with open(sample_path, "w", encoding="utf-8") as f:
        f.write(sample_content)
    return sample_path

@st.cache_resource
def initialize_rag_system(doc_type: str, uploaded_path=None, model_name=None, use_finetuned=False):
    """Initialize RAG pipeline with chosen document and LLM"""
    import time
    start_time = time.time()
    
    doc_handler = TextDocumentHandler()
    
    if doc_type == "demo":
        demo_path = generate_sample_document()
        text_chunks = doc_handler.split_into_pieces(demo_path)
        st.session_state.current_doc_name = "📝 Sample Document"
    else:
        if not uploaded_path or not os.path.exists(uploaded_path):
            return None
        text_chunks = doc_handler.split_into_pieces(uploaded_path)
        st.session_state.current_doc_name = f"📄 {os.path.basename(uploaded_path)}"
    
    vector_db = doc_handler.build_vector_store(text_chunks)
    st.session_state.chunk_count = len(text_chunks)
    
    searcher = DocumentSearcher(vector_db, max_results=3)
    
    # Use real LLM
    finetuned_path = "./finetuned_model" if use_finetuned and os.path.exists("./finetuned_model") else None
    if use_finetuned and not finetuned_path:
        st.warning("Fine-tuned model not found. Using base model.")
        use_finetuned = False
    
    answer_bot = ResponseGenerator(
        model_name=model_name or "HuggingFaceH4/zephyr-7b-beta",
        use_finetuned=use_finetuned,
        finetuned_path=finetuned_path
    )
    
    rag_system = RAGProcessor(searcher, answer_bot)
    
    st.session_state.processing_time = round(time.time() - start_time, 2)
    
    return rag_system

def display_source_chunks(sources: List[Tuple[str, float]]):
    """Display source chunks with relevance scores"""
    with st.expander("📚 View Source Documents", expanded=False):
        for idx, (chunk_text, distance_score) in enumerate(sources, 1):
            relevance_percentage = (1 - distance_score) * 100
            color_code = "#4caf50" if relevance_percentage > 70 else "#ff9800" if relevance_percentage > 40 else "#f44336"
            st.markdown(f"""
            <div style="margin-bottom: 1rem;">
                <span style="font-weight: bold;">Source {idx}</span>
                <span style="background: {color_code}; color: white; padding: 2px 8px; border-radius: 12px; font-size: 0.7rem; margin-left: 0.5rem;">
                    {relevance_percentage:.0f}% match
                </span>
                <div class="source-text">{chunk_text[:400]}...</div>
            </div>
            """, unsafe_allow_html=True)

def main():
    # Animated header
    st.markdown("""
    <div class="main-header">
        <h1>
            <span>🤖</span>
            Amlgo AI
            <span>⚡</span>
        </h1>
        <p>Intelligent Document Assistant | RAG-Powered Q&A with Source Citations</p>
        <div class="amlgo-badge">
            🚀 Powered by Retrieval-Augmented Generation
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar configuration
    with st.sidebar:
        st.markdown("### 📄 Document Center")
        
        # Document selection
        doc_selection = st.radio(
            "Choose Source:",
            ["📝 Sample Document", "📤 Upload Document"],
            index=0 if st.session_state.doc_category == "demo" else 1,
            help="Select sample document for demo or upload your own"
        )
        
        if doc_selection == "📝 Sample Document":
            if st.button("🚀 Load Sample Document", use_container_width=True):
                with st.spinner("Loading sample document..."):
                    st.session_state.doc_category = "demo"
                    st.cache_resource.clear()
                    st.session_state.rag_system = None
                    st.session_state.conversation_log = []
                    st.session_state.rag_system = initialize_rag_system(
                        "demo", 
                        model_name=st.session_state.current_model,
                        use_finetuned=st.session_state.use_finetuned
                    )
                    st.rerun()
            
            st.markdown("""
            <div class="info-box">
                <b>✨ Sample Document Includes:</b><br>
                • 📜 Terms &amp; Conditions<br>
                • 🔒 Privacy Policy<br>
                • 🛡️ Data Protection<br>
                • 👤 User Responsibilities<br>
                • ⚖️ Dispute Resolution
            </div>
            """, unsafe_allow_html=True)
        
        else:
            st.markdown('<div class="upload-box">', unsafe_allow_html=True)
            st.markdown("### 📂 Upload Document")
            st.markdown("*Supported: TXT, PDF, MD*")
            
            uploaded_file = st.file_uploader(
                "",
                type=['txt', 'pdf', 'md'],
                label_visibility="collapsed"
            )
            
            if uploaded_file:
                st.success(f"✅ {uploaded_file.name}")
                if st.button("🔍 Process Document", use_container_width=True):
                    file_path = save_uploaded_file(uploaded_file)
                    st.session_state.doc_category = "uploaded"
                    st.cache_resource.clear()
                    st.session_state.rag_system = None
                    st.session_state.conversation_log = []
                    st.session_state.rag_system = initialize_rag_system(
                        "uploaded", 
                        file_path,
                        model_name=st.session_state.current_model,
                        use_finetuned=st.session_state.use_finetuned
                    )
                    
                    try:
                        with open(file_path, 'r', encoding='utf-8') as f:
                            file_text = f.read()
                        st.session_state.extracted_suggestions = extract_questions_from_text(file_text)
                    except:
                        st.session_state.extracted_suggestions = []
                    st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.divider()
        
        # Model Settings
        st.markdown("### 🤖 Model Settings")
        
        model_option = st.selectbox(
            "Select LLM Model:",
            ["HuggingFaceH4/zephyr-7b-beta", "mistralai/Mistral-7B-Instruct-v0.3", "microsoft/phi-2"],
            help="Choose which LLM to use for generating answers",
            index=["HuggingFaceH4/zephyr-7b-beta", "mistralai/Mistral-7B-Instruct-v0.3", "microsoft/phi-2"].index(st.session_state.current_model) if st.session_state.current_model in ["HuggingFaceH4/zephyr-7b-beta", "mistralai/Mistral-7B-Instruct-v0.3", "microsoft/phi-2"] else 0
        )
        
        if model_option != st.session_state.current_model:
            st.session_state.current_model = model_option
            st.session_state.rag_system = None
            st.rerun()
        
        use_finetuned = st.checkbox(
            "Use Fine-tuned Model", 
            value=st.session_state.use_finetuned,
            help="Use previously fine-tuned model if available"
        )
        
        if use_finetuned != st.session_state.use_finetuned:
            st.session_state.use_finetuned = use_finetuned
            st.session_state.rag_system = None
            st.rerun()
        
        finetuned_exists = os.path.exists("./finetuned_model")
        if use_finetuned and not finetuned_exists:
            st.warning("⚠️ No fine-tuned model found. Train first using fine_tune.py")
        
        st.divider()
        
        # Performance metrics
        st.markdown("### 📊 System Stats")
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{st.session_state.chunk_count}</div>
                <div class="metric-label">📄 Chunks</div>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{st.session_state.processing_time}s</div>
                <div class="metric-label">⚡ Speed</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(st.session_state.conversation_log)}</div>
            <div class="metric-label">💬 Messages</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        # Technical details
        with st.expander("🔧 System Details", expanded=False):
            st.markdown(f"""
            - **Model:** {st.session_state.current_model.split('/')[-1]}
            - **Fine-tuned:** {'✅ Yes' if st.session_state.use_finetuned and finetuned_exists else '❌ No'}
            - **Embedding:** all-MiniLM-L6-v2
            - **Vector DB:** ChromaDB
            - **Context:** Top-3 chunks
            - **Streaming:** ✅ Enabled
            """)
        
        # Action buttons
        st.markdown("### 🎮 Controls")
        
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.conversation_log = []
            st.success("Chat cleared!")
            st.rerun()
        
        if st.button("🔄 Reset All", use_container_width=True):
            if os.path.exists("data"):
                shutil.rmtree("data")
            if os.path.exists("vectordb"):
                shutil.rmtree("vectordb")
            st.cache_resource.clear()
            st.session_state.rag_system = None
            st.session_state.conversation_log = []
            st.session_state.chunk_count = 0
            st.session_state.extracted_suggestions = []
            st.success("Reset complete!")
            st.rerun()
    
    # Main area
    left_column, right_column = st.columns([2.5, 1.2])
    
    with left_column:
        # Document status
        if st.session_state.current_doc_name:
            st.markdown(f"""
            <div class="success-box">
                📖 <strong>Active Document:</strong> {st.session_state.current_doc_name}
                <span style="float: right;">
                    <span class="status-badge status-ready">● Ready</span>
                </span>
            </div>
            """, unsafe_allow_html=True)
        
        # Chat interface
        if st.session_state.rag_system is None:
            st.markdown("""
            <div class="welcome-section">
                <h3>👋 Welcome to Amlgo AI!</h3>
                <p>Your intelligent document assistant powered by RAG technology.</p>
                <p style="font-size: 0.9rem; opacity: 0.7;">
                    💡 Select a document and model from the sidebar to start asking questions
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            # Display conversation
            for message in st.session_state.conversation_log:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
                    if "sources" in message and message["sources"]:
                        display_source_chunks(message["sources"])
            
            # Input box
            user_input = st.chat_input("💭 Ask about your document...")
            
            if user_input:
                st.session_state.conversation_log.append({"role": "user", "content": user_input})
                with st.chat_message("user"):
                    st.markdown(user_input)
                
                with st.chat_message("assistant"):
                    thinking_indicator = st.empty()
                    thinking_indicator.markdown('<div class="typing-indicator">🤔 Thinking<span>.</span><span>.</span><span>.</span></div>', unsafe_allow_html=True)
                    
                    response_area = st.empty()
                    citations_area = st.empty()
                    
                    full_answer = ""
                    source_chunks = []
                    
                    try:
                        for token, chunks in st.session_state.rag_system.stream_query_response(user_input):
                            if full_answer == "":
                                thinking_indicator.empty()
                            full_answer += token
                            response_area.markdown(full_answer + "▌")
                            source_chunks = chunks
                        
                        response_area.markdown(full_answer)
                        
                        with citations_area:
                            display_source_chunks(source_chunks)
                        
                        st.session_state.conversation_log.append({
                            "role": "assistant",
                            "content": full_answer,
                            "sources": source_chunks
                        })
                    except Exception as error:
                        thinking_indicator.empty()
                        st.error(f"⚠️ Error: {str(error)}")
    
    with right_column:
        if st.session_state.rag_system:
            st.markdown("### 💡 Suggested Questions")
            
            if st.session_state.doc_category == "demo":
                suggested_queries = get_recommended_queries("demo")
            else:
                suggested_queries = st.session_state.extracted_suggestions
                if not suggested_queries:
                    suggested_queries = get_recommended_queries("uploaded")
            
            for idx, query in enumerate(suggested_queries[:6]):
                if st.button(query, use_container_width=True, key=f"suggestion_{idx}"):
                    st.session_state.conversation_log.append({"role": "user", "content": query})
                    with st.chat_message("user"):
                        st.markdown(query)
                    
                    with st.chat_message("assistant"):
                        response_placeholder = st.empty()
                        sources_placeholder = st.empty()
                        
                        accumulated_answer = ""
                        retrieved_sources = []
                        
                        try:
                            for token, chunks in st.session_state.rag_system.stream_query_response(query):
                                accumulated_answer += token
                                response_placeholder.markdown(accumulated_answer + "▌")
                                retrieved_sources = chunks
                            
                            response_placeholder.markdown(accumulated_answer)
                            
                            with sources_placeholder:
                                display_source_chunks(retrieved_sources)
                            
                            st.session_state.conversation_log.append({
                                "role": "assistant",
                                "content": accumulated_answer,
                                "sources": retrieved_sources
                            })
                        except Exception as error:
                            st.error(f"⚠️ Error: {str(error)}")
                    st.rerun()
            
            st.divider()
            
            st.markdown("### 💡 Pro Tips")
            st.markdown("""
            • Ask specific questions
            • Use keywords from doc
            • Check source citations
            • Try different phrasings
            """)
        else:
            st.markdown("""
            <div style="text-align: center; padding: 2rem;">
                <p style="font-size: 3rem;">🤖</p>
                <p>Ready to assist!</p>
                <p style="font-size: 0.8rem; opacity: 0.7;">Load a document to begin</p>
            </div>
            """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()