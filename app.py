import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import re
import boto3

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Enterprise Financial Intelligence Assistant",
    page_icon="🏢",
    layout="wide"
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------
st.markdown("""
<style>

/* Main Background */
.stApp {
    background: linear-gradient(
        135deg,
        #0f172a,
        #1e293b,
        #334155
    );
    color: white;
}

/* Titles */
h1, h2, h3 {
    color: #ffffff !important;
    text-align: center;
}

/* File Uploader */
[data-testid="stFileUploader"] {
    background-color: white !important;
    color: black !important;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #475569;
}

/* Input Box */
.stTextInput input {
    background-color: white;
    color: black;
    border-radius: 8px;
}

/* Buttons */
.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    font-weight: bold;
    border: none;
    width: 100%;
}

.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}

/* Success Messages */
.stAlert {
    border-radius: 10px;
}

/* Chat History */
.chat-box {
    background-color: rgba(255,255,255,0.05);
    padding: 10px;
    border-radius: 10px;
    margin-bottom: 10px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.title("🏢 Enterprise Financial Intelligence Assistant")

st.markdown("""
### AI-Powered Financial Document Analysis Platform

Upload financial reports, annual reports, balance sheets,
or investor documents and ask intelligent questions.
""")

# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------
uploaded_file = st.file_uploader(
    "📄 Upload Financial PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    bucket_name = "financial-rag-pdf-bucket"

    s3 = boto3.client("s3")

    # Upload PDF to S3
    s3.upload_fileobj(
        uploaded_file,
        bucket_name,
        uploaded_file.name
    )

    st.success("✅ PDF uploaded to Amazon S3 successfully")

    # Download PDF from S3
    s3.download_file(
        bucket_name,
        uploaded_file.name,
        "uploaded.pdf"
    )

    # Read PDF
    reader = PdfReader("uploaded.pdf")

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    # Chunking
    chunk_size = 500

    chunks = [
        text[i:i + chunk_size]
        for i in range(0, len(text), chunk_size)
    ]

    # Embedding Model
    with st.spinner("Generating embeddings..."):

        model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

        embeddings = model.encode(chunks)

    # FAISS Index
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(np.array(embeddings))

    st.success("✅ Knowledge Base Created Successfully")

    # --------------------------------------------------
    # QUESTION INPUT
    # --------------------------------------------------
    question = st.text_input(
        "🔍 Ask a question about the financial document"
    )

    if st.button("Get Answer"):

        if question.strip() == "":
            st.warning("Please enter a question.")
        else:

            question_embedding = model.encode(
                [question]
            )

            D, I = index.search(
                np.array(question_embedding),
                k=3
            )

            answer = ""

            for idx in I[0]:
                if idx < len(chunks):
                    answer += chunks[idx] + "\n"

            final_answer = answer

            patterns = [
                "Revenue",
                "Net Profit",
                "Operating Margin",
                "Employees",
                "Total Assets",
                "Total Liabilities"
            ]

            found = False

            for item in patterns:

                if item.lower() in question.lower():

                    match = re.search(
                        rf"{item}[:\s]*([^\n]+)",
                        answer,
                        re.IGNORECASE
                    )

                    if match:
                        final_answer = (
                            f"{item}: {match.group(1).strip()}"
                        )
                        found = True
                        break

            if not found and (
                "employee" in question.lower()
                or "employees" in question.lower()
            ):

                match = re.search(
                    r"Employees[:\s]*([^\n]+)",
                    answer,
                    re.IGNORECASE
                )

                if match:
                    final_answer = (
                        f"Employees: {match.group(1).strip()}"
                    )

            # Display Answer
            st.subheader("📌 Answer")

            st.success(final_answer)

            # Save History
            st.session_state.chat_history.append(
                {
                    "question": question,
                    "answer": final_answer
                }
            )

# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------
if len(st.session_state.chat_history) > 0:

    st.markdown("---")

    st.subheader("💬 Chat History")

    for chat in reversed(
        st.session_state.chat_history
    ):

        st.markdown(
            f"""
            <div class="chat-box">
            <b>👤 Question:</b> {chat['question']}<br><br>
            <b>🤖 Answer:</b> {chat['answer']}
            </div>
            """,
            unsafe_allow_html=True
        )
