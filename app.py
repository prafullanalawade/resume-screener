"""
AI Resume Screener - Powered by Groq + LangChain + RAG
Beautiful Animated UI with Clean Results
"""
import streamlit as st
import os
import tempfile
import time
from dotenv import load_dotenv
from utils.document_loader import load_resume
from utils.vector_store import ResumeVectorStore
from utils.evaluator import ResumeEvaluator
import pandas as pd

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

st.set_page_config(
    page_title="AI Resume Screener",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============ CUSTOM CSS ANIMATIONS ============
st.markdown("""
<style>
    /* Keyframe Animations */
    @keyframes fadeInUp {
        from { opacity: 0; transform: translateY(40px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    @keyframes slideInLeft {
        from { opacity: 0; transform: translateX(-60px); }
        to { opacity: 1; transform: translateX(0); }
    }
    
    @keyframes slideInRight {
        from { opacity: 0; transform: translateX(60px); }
        to { opacity: 1; transform: translateX(0); }
    }
    
    @keyframes pulse {
        0% { transform: scale(1); box-shadow: 0 0 0 0 rgba(102, 126, 234, 0.7); }
        70% { transform: scale(1.03); box-shadow: 0 0 0 15px rgba(102, 126, 234, 0); }
        100% { transform: scale(1); box-shadow: 0 0 0 0 rgba(102, 126, 234, 0); }
    }
    
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    @keyframes bounce {
        0%, 100% { transform: translateY(0); }
        50% { transform: translateY(-8px); }
    }
    
    @keyframes glow {
        0% { border-color: #667eea; box-shadow: 0 0 5px rgba(102, 126, 234, 0.3); }
        50% { border-color: #764ba2; box-shadow: 0 0 20px rgba(118, 75, 162, 0.5); }
        100% { border-color: #667eea; box-shadow: 0 0 5px rgba(102, 126, 234, 0.3); }
    }
    
    @keyframes spin {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }
    
    /* Header Animation */
    .main-header {
        animation: fadeInUp 0.7s ease-out;
        text-align: center;
        padding: 1.8rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 20px;
        margin-bottom: 2rem;
        color: white;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    }
    
    .main-header h1 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: bold;
    }
    
    .main-header p {
        margin: 10px 0 0 0;
        opacity: 0.95;
        font-size: 1.1rem;
    }
    
    .groq-badge {
        display: inline-block;
        background: rgba(255,255,255,0.2);
        padding: 5px 15px;
        border-radius: 50px;
        margin-top: 12px;
        font-size: 0.85rem;
        backdrop-filter: blur(5px);
    }
    
    /* Card Animation */
    .animated-card {
        animation: slideInLeft 0.5s ease-out;
        background: linear-gradient(135deg, #667eea08 0%, #764ba208 100%);
        border-radius: 15px;
        padding: 20px;
        margin: 10px 0;
        border: 1px solid rgba(102, 126, 234, 0.2);
        transition: all 0.3s ease;
    }
    
    .animated-card:hover {
        transform: translateY(-5px);
        animation: glow 1s infinite;
    }
    
    /* Button Animation */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        transition: all 0.3s ease;
        width: 100%;
        font-weight: bold;
        font-size: 1.1rem;
        padding: 0.75rem;
        border-radius: 12px;
    }
    
    .stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0 15px 30px rgba(102, 126, 234, 0.3);
        animation: pulse 0.5s ease-out;
    }
    
    /* Metric Cards Animation */
    div[data-testid="stMetricValue"] {
        animation: fadeInUp 0.5s ease-out;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2.2rem !important;
        font-weight: bold;
    }
    
    div[data-testid="stMetric"] {
        animation: slideInRight 0.5s ease-out;
        background: linear-gradient(135deg, #667eea10 0%, #764ba210 100%);
        border-radius: 12px;
        padding: 12px;
        transition: all 0.3s ease;
    }
    
    div[data-testid="stMetric"]:hover {
        transform: translateY(-5px);
        background: linear-gradient(135deg, #667eea20 0%, #764ba220 100%);
    }
    
    /* Progress Bar Animation */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea, #764ba2, #667eea);
        background-size: 200% 100%;
        animation: gradientShift 2s ease infinite;
        border-radius: 10px;
    }
    
    /* Expander Animation */
    .streamlit-expanderHeader {
        transition: all 0.3s ease;
        border-radius: 12px;
        font-weight: 500;
    }
    
    .streamlit-expanderHeader:hover {
        transform: translateX(8px);
        background: linear-gradient(135deg, #667eea15 0%, #764ba215 100%);
    }
    
    /* File Uploader Animation */
    .stFileUploader {
        animation: fadeInUp 0.6s ease-out;
    }
    
    /* Text Area Animation */
    .stTextArea {
        animation: fadeInUp 0.8s ease-out;
    }
    
    /* Success Message Animation */
    .stAlert {
        animation: slideInLeft 0.5s ease-out;
    }
    
    /* Sidebar Animation */
    section[data-testid="stSidebar"] {
        animation: slideInLeft 0.5s ease-out;
    }
    
    /* Loading Spinner */
    .loading-spinner {
        display: inline-block;
        width: 40px;
        height: 40px;
        border: 4px solid #f3f3f3;
        border-top: 4px solid #667eea;
        border-radius: 50%;
        animation: spin 1s linear infinite;
        margin: 20px auto;
    }
    
    /* Bouncing Emoji */
    .bouncing {
        display: inline-block;
        animation: bounce 1s ease infinite;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 20px;
        animation: fadeInUp 1s ease-out;
        color: #888;
    }
    
    /* Dataframe styling */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)

# ============ HEADER ============
st.markdown("""
<div class="main-header">
    <h1>🤖 AI Resume Screener</h1>
    <p>Powered by <strong>Groq</strong> (Llama 3.3 70B) + LangChain + RAG</p>
    <div class="groq-badge">
        ⚡ 100% Free • 30 Requests/Minute • No Credit Card Required
    </div>
    <div style="margin-top: 15px;">
        <span class="bouncing" style="margin: 0 5px;">🚀</span>
        <span class="bouncing" style="margin: 0 5px; animation-delay: 0.2s;">🎯</span>
        <span class="bouncing" style="margin: 0 5px; animation-delay: 0.4s;">💼</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ============ SIDEBAR ============
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.info("🚀 **Groq API - Free Tier**\n\n- **Model:** Llama 3.3 70B\n- **Rate:** 30 requests/minute\n- **Cost:** Free\n- **Credit Card:** Not required")
    
    st.markdown("---")
    
    st.markdown("## 🧠 RAG Architecture")
    
    rag_steps = [
        ("📄", "Document Loading", "Load PDF/DOCX/TXT"),
        ("✂️", "Text Splitting", "Create chunks for retrieval"),
        ("🔍", "Vector Store", "FAISS index"),
        ("🎯", "Retrieval", "Semantic search"),
        ("🤖", "Groq LLM", "Llama 3.3 70B evaluation")
    ]
    
    for emoji, step, desc in rag_steps:
        st.markdown(f"""
        <div style='animation: slideInRight 0.3s ease-out; padding: 5px; margin: 5px 0;'>
            <span style='font-size: 1.2rem;'>{emoji}</span>
            <strong>{step}</strong>
            <br><small style='color: #666;'>{desc}</small>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("## 📋 Instructions")
    st.markdown("""
    1. 📤 **Upload** resumes (PDF, DOCX, TXT)
    2. 📝 **Paste** job description
    3. 🚀 **Click** Screen Resumes
    4. 📊 **Review** AI-powered rankings
    """)
    
    st.markdown("---")
    st.markdown("### 🎯 Pro Tips")
    st.markdown("""
    - Upload multiple resumes at once
    - Be specific in job description
    - Results export as CSV
    - Works best with 3-10 resumes
    """)

# ============ MAIN CONTENT ============
col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown("""
    <div class="animated-card">
        <h3>📄 Upload Resumes</h3>
        <p style="color: #666;">Upload PDF, DOCX, or TXT files - multiple files allowed</p>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_files = st.file_uploader(
        "Choose resume files",
        type=['pdf', 'docx', 'txt'],
        accept_multiple_files=True,
        help="Upload one or more resume files"
    )
    
    if uploaded_files:
        st.markdown(f"""
        <div style='animation: fadeInUp 0.3s ease-out;'>
            <div style='background: #28a74520; border-radius: 10px; padding: 12px; margin-top: 10px; border-left: 4px solid #28a745;'>
                <span class="bouncing">✅</span> <strong>{len(uploaded_files)} file(s) uploaded successfully</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        for file in uploaded_files:
            st.markdown(f"""
            <div style='animation: slideInRight 0.2s ease-out; padding: 5px 10px; margin: 2px 0;'>
                📎 {file.name}
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("""
    <div class="animated-card">
        <h3>📝 Job Description</h3>
        <p style="color: #666;">Paste the job requirements here for AI matching</p>
    </div>
    """, unsafe_allow_html=True)
    
    job_description = st.text_area(
        "Job Description",
        height=250,
        placeholder="Example: We are looking for a Senior Data Scientist with 5+ years of experience in Python, Machine Learning, Cloud platforms (AWS/GCP), and strong SQL skills. Master's degree preferred...",
        label_visibility="collapsed"
    )

with col2:
    st.markdown("""
    <div class="animated-card">
        <h3>🎯 Screening Results</h3>
        <p style="color: #666;">AI-powered candidate rankings will appear here</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Animated button
    screen_button = st.button("🚀 Screen Resumes", type="primary", use_container_width=True)
    
    if screen_button:
        if not uploaded_files:
            st.error("❌ Please upload at least one resume")
        elif not job_description:
            st.error("❌ Please enter a job description")
        elif not GROQ_API_KEY or GROQ_API_KEY == "gsk_your_actual_key_here":
            st.error("❌ Groq API key not found. Please add it to the .env file")
        else:
            # Animated progress
            progress_placeholder = st.empty()
            status_placeholder = st.empty()
            
            with progress_placeholder.container():
                st.markdown("""
                <div style='animation: fadeInUp 0.3s ease-out;'>
                    <h4>🔄 Processing...</h4>
                </div>
                """, unsafe_allow_html=True)
                progress_bar = st.progress(0)
                status_text = st.empty()
            
            try:
                # Step 1: Initialize
                status_text.info("🔧 Initializing Groq AI components...")
                progress_bar.progress(10)
                time.sleep(0.5)
                
                vector_store = ResumeVectorStore()
                evaluator = ResumeEvaluator(GROQ_API_KEY)
                
                all_chunks = []
                file_texts = {}
                temp_files = []
                
                # Step 2: Load files with animation
                for idx, uploaded_file in enumerate(uploaded_files):
                    status_text.info(f"📖 Loading: {uploaded_file.name}")
                    progress = 20 + int((idx / len(uploaded_files)) * 30)
                    progress_bar.progress(progress)
                    
                    with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded_file.name}") as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name
                        temp_files.append(tmp_path)
                    
                    chunks, full_text = load_resume(tmp_path)
                    all_chunks.extend(chunks)
                    file_texts[uploaded_file.name] = full_text
                    
                    time.sleep(0.2)
                
                # Cleanup temp files
                for tmp_path in temp_files:
                    try:
                        os.unlink(tmp_path)
                    except:
                        pass
                
                # Step 3: Create vector index
                status_text.info("🔍 Creating semantic search index...")
                progress_bar.progress(55)
                st.markdown('<div class="loading-spinner"></div>', unsafe_allow_html=True)
                vector_store.create_index(all_chunks)
                progress_bar.progress(65)
                
                # Step 4: Evaluate candidates
                status_text.info("🤖 Evaluating candidates with Groq Llama 3.3...")
                progress_bar.progress(70)
                
                results = []
                eval_placeholder = st.empty()
                
                for idx, (name, text) in enumerate(file_texts.items()):
                    with eval_placeholder.container():
                        st.markdown(f"""
                        <div style='animation: pulse 1s infinite; background: linear-gradient(135deg, #667eea15, #764ba215); 
                                    border-radius: 12px; padding: 12px; margin: 8px 0;'>
                            <span class="bouncing">📊</span> <strong>Analyzing:</strong> {name}
                        </div>
                        """, unsafe_allow_html=True)
                    
                    evaluation = evaluator.evaluate_resume(text, job_description)
                    results.append({
                        "Candidate": name,
                        "Score": evaluation["score"],
                        "Verdict": evaluation["verdict"],
                        "Strengths": ", ".join(evaluation["strengths"])
                    })
                    
                    progress = 70 + int((idx / len(file_texts)) * 30)
                    progress_bar.progress(progress)
                    time.sleep(0.3)
                
                eval_placeholder.empty()
                progress_bar.progress(100)
                status_text.success("✅ Analysis complete!")
                time.sleep(0.5)
                
                # Clear progress indicators
                progress_placeholder.empty()
                status_placeholder.empty()
                
                # ============ CLEAN RESULTS DISPLAY ============
                results_df = pd.DataFrame(results).sort_values("Score", ascending=False)
                
                # Summary Section
                st.markdown("## 📊 Screening Summary")
                st.markdown("")
                
                metrics_cols = st.columns(4)
                with metrics_cols[0]:
                    st.metric("📄 Total Resumes", len(results_df))
                with metrics_cols[1]:
                    st.metric("⭐ Average Score", f"{results_df['Score'].mean():.0f}/100")
                with metrics_cols[2]:
                    strong_count = len(results_df[results_df['Verdict'] == "Strong Fit"])
                    st.metric("✅ Strong Fits", strong_count)
                with metrics_cols[3]:
                    st.metric("🏆 Top Score", f"{results_df['Score'].max()}/100")
                
                st.markdown("---")
                
                # Table View
                st.markdown("### 📋 Candidate Rankings")
                
                # Display as clean table
                st.dataframe(
                    results_df[['Candidate', 'Score', 'Verdict']].style.format({'Score': '{:.0f}'}),
                    use_container_width=True,
                    hide_index=True
                )
                
                st.markdown("---")
                
                # Detailed View
                st.markdown("### 📝 Detailed Analysis")
                
                for _, row in results_df.iterrows():
                    with st.expander(f"{row['Candidate']} — {row['Score']}/100 ({row['Verdict']})"):
                        # Progress bar
                        st.progress(row['Score'] / 100)
                        st.markdown("")
                        
                        # Strengths
                        st.markdown(f"**✨ Key Strengths:**")
                        st.markdown(f"> {row['Strengths']}")
                        
                        # Verdict
                        if row['Verdict'] == "Strong Fit":
                            st.success("✅ **Verdict:** Strong Candidate - Recommended for interview")
                        elif row['Verdict'] == "Moderate Fit":
                            st.warning("⚠️ **Verdict:** Moderate Fit - Consider for screening call")
                        else:
                            st.info("📌 **Verdict:** Weak Fit - Keep in talent pool")
                
                # Export
                st.markdown("---")
                csv = results_df.to_csv(index=False)
                col_btn1, col_btn2, col_btn3 = st.columns([1, 2, 1])
                with col_btn2:
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name="resume_screening_results.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
                
                # Celebration animation
                st.balloons()
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
                st.info("💡 Tip: Make sure your Groq API key is valid and resume files are not corrupted")

# ============ FOOTER ============
st.divider()
st.markdown("""
<div class="footer">
    <p>Built with ❤️ using <strong>LangChain</strong> | <strong>RAG</strong> | <strong>FAISS</strong> | <strong>Groq (Llama 3.3 70B)</strong></p>
    <p style="font-size: 0.8rem; margin-top: 10px;">
        🚀 Retrieval-Augmented Generation for Intelligent Resume Screening | 100% Free
    </p>
</div>
""", unsafe_allow_html=True)