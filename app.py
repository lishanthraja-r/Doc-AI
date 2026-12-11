
import streamlit as st
import fitz
import chromadb
import ollama
import re
from sentence_transformers import SentenceTransformer

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Doc AI | Document Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# PROFESSIONAL FRONTEND DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background: #0b1020 !important;
    color: #f1f5f9 !important;
}

[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: #0b1020 !important;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 5rem;
    max-width: 1250px;
}

section[data-testid="stSidebar"] {
    background: #11182b !important;
    border-right: 1px solid #26324b;
}

section[data-testid="stSidebar"] * {
    color: #cbd5e1;
}

h1, h2, h3 {
    color: #f8fafc !important;
}

p, label {
    color: #cbd5e1;
}

.hero {
    background: linear-gradient(120deg, #182448, #29205a);
    border: 1px solid #41417a;
    border-radius: 20px;
    padding: 30px;
    margin-bottom: 25px;
}

.hero-title {
    color: white;
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 5px;
}

.hero-subtitle {
    color: #c4c8e8;
    font-size: 16px;
}

.custom-card {
    background: #141e33;
    border: 1px solid #293752;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 18px;
}

.card-title {
    color: #a5b4fc;
    font-size: 14px;
    font-weight: 600;
}

div[data-testid="stFileUploader"] {
    background: #141e33 !important;
    border: 1px dashed #6366f1;
    border-radius: 15px;
    padding: 15px;
}

div[data-testid="stFileUploader"] section {
    background: #141e33 !important;
}

div[data-testid="stFileUploader"] button {
    background: #293752 !important;
    color: white !important;
    border: 1px solid #6366f1 !important;
}

.stButton > button {
    background: linear-gradient(90deg, #6366f1, #8b5cf6);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
    font-weight: 700;
    transition: 0.2s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #4f46e5, #7c3aed);
    color: white !important;
}

.stTextInput input {
    background: #141e33 !important;
    color: white !important;
    border: 1px solid #384765 !important;
    border-radius: 10px;
}

[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {
    background: #0b1020 !important;
}

[data-testid="stChatInput"] {
    background: #141e33 !important;
    border: 1px solid #384765 !important;
    border-radius: 14px !important;
    box-shadow: none !important;
}

[data-testid="stChatInput"] > div {
    background: #141e33 !important;
    border-radius: 14px !important;
}

[data-testid="stChatInput"] textarea {
    background: #141e33 !important;
    color: white !important;
    caret-color: white !important;
    border: none !important;
    box-shadow: none !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #94a3b8 !important;
    opacity: 1 !important;
}

[data-testid="stChatInput"] button {
    background: #6366f1 !important;
    color: white !important;
    border-radius: 10px !important;
}

[data-testid="stChatInput"]:focus-within {
    border-color: #818cf8 !important;
    box-shadow: 0 0 0 1px #6366f1 !important;
}

[data-testid="stChatMessage"] {
    background: #141e33 !important;
    border: 1px solid #293752 !important;
    border-radius: 14px !important;
    padding: 12px !important;
    margin-bottom: 12px !important;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] * {
    color: #F8FAFC !important;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li {
    color: #F8FAFC !important;
    line-height: 1.8 !important;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] strong,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] b {
    color: white !important;
    font-weight: 700 !important;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h1,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h2,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h3 {
    color: white !important;
}

[data-testid="stChatMessage"] [data-testid="stCaptionContainer"] * {
    color: #A5B4FC !important;
}

[data-testid="stExpander"] {
    background: #141e33 !important;
    border: 1px solid #293752 !important;
    border-radius: 10px !important;
}

[data-testid="stExpander"] summary {
    color: #e2e8f0 !important;
}

[data-testid="stExpander"] [data-testid="stMarkdownContainer"],
[data-testid="stExpander"] [data-testid="stMarkdownContainer"] * {
    color: #E2E8F0 !important;
}

[data-testid="stExpander"] [data-testid="stCaptionContainer"] * {
    color: #A5B4FC !important;
}

[data-testid="stMetric"] {
    background: #141e33;
    border: 1px solid #293752;
    border-radius: 14px;
    padding: 15px;
}

[data-testid="stMetricValue"] {
    color: white !important;
}

[data-testid="stMetricLabel"] {
    color: #a5b4fc !important;
}

[data-testid="stHeader"] {
    background: #0b1020 !important;
}

hr {
    border-color: #293752;
}

.status {
    background: #12352e;
    color: #6ee7b7;
    border: 1px solid #176b53;
    padding: 10px 15px;
    border-radius: 10px;
    font-weight: 600;
    margin-bottom: 15px;
}

.footer {
    text-align: center;
    color: #64748b;
    font-size: 13px;
    padding: 30px 0 10px 0;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# LOAD EMBEDDING MODEL
# ==========================================

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


model = load_model()


# ==========================================
# CONNECT TO CHROMADB
# ==========================================

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="docai_streamlit_documents",
    metadata={"hnsw:space": "cosine"}
)


# ==========================================
# SESSION STATE
# ==========================================

if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "pdf_stats" not in st.session_state:
    st.session_state.pdf_stats = {}


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("# 📄 Doc AI")
    st.caption("AI-Powered Document Assistant")

    st.divider()

    st.markdown("### 🧠 Your Assistant")

    st.write(
        "Upload a PDF and interact with its content "
        "using artificial intelligence."
    )

    st.divider()

    st.markdown("### ⚙️ Technology Stack")

    st.markdown("""
    - 🐍 Python
    - 🧠 Sentence Transformers
    - 🗄️ ChromaDB
    - 🤖 Ollama
    - 🎨 Streamlit
    - 📑 PyMuPDF
    """)

    st.divider()

    if st.session_state.pdf_processed:
        st.success("PDF Ready")
        st.caption("You can now ask questions.")
    else:
        st.info("Waiting for PDF")

    st.divider()

    st.caption("Doc AI | Local RAG Assistant")


# ==========================================
# MAIN HEADER
# ==========================================

st.markdown("""
<div class="hero">
    <div class="hero-title">📄 Doc AI</div>
    <div class="hero-subtitle">
        Your intelligent document assistant.
        Upload, explore and understand your PDFs with AI.
    </div>
</div>
""", unsafe_allow_html=True)


# ==========================================
# PDF UPLOAD SECTION
# ==========================================

st.markdown("## 📂 Upload Your Document")

st.write(
    "Upload your PDF document to begin asking questions."
)

col1, col2 = st.columns([3, 1])

with col1:
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        label_visibility="collapsed"
    )

with col2:
    st.markdown("<br>", unsafe_allow_html=True)

    process_button = st.button(
        "⚡ Process PDF",
        use_container_width=True,
        disabled=(uploaded_file is None)
    )


# ==========================================
# PROCESS PDF
# ==========================================

if process_button and uploaded_file is not None:

    st.session_state.pdf_processed = False
    st.session_state.chat_history = []

    with st.spinner("Reading and processing your PDF..."):

        pdf_bytes = uploaded_file.getvalue()

        pdf = fitz.open(
            stream=pdf_bytes,
            filetype="pdf"
        )

        pages_text = []
        document_text = ""

        for page_number, page in enumerate(pdf):

            page_text = page.get_text("text")

            pages_text.append(
                (page_number + 1, page_text)
            )

            document_text += page_text + "\n"

        total_pages = len(pdf)
        pdf.close()

        if not document_text.strip():

            st.error("No readable text found in this PDF.")

        else:

            # Page-based chunking with overlap
            chunk_size = 1000
            overlap = 200

            chunks = []
            metadatas = []

            for page_number, page_text in pages_text:

                page_text = " ".join(page_text.split())

                if not page_text.strip():
                    continue

                start = 0

                while start < len(page_text):

                    end = start + chunk_size
                    chunk = page_text[start:end]

                    if chunk.strip():

                        chunks.append(chunk)

                        metadatas.append({
                            "page": page_number
                        })

                    start += chunk_size - overlap

            if not chunks:

                st.error("No text chunks were created.")

            else:

                # Delete old collection
                client.delete_collection(
                    "docai_streamlit_documents"
                )

                # Create fresh collection
                collection = client.create_collection(
                    name="docai_streamlit_documents",
                    metadata={"hnsw:space": "cosine"}
                )

                # Generate embeddings
                with st.spinner("Generating document embeddings..."):

                    embeddings = model.encode(chunks)

                # Store chunks
                ids = [
                    f"uploaded-{i}"
                    for i in range(len(chunks))
                ]

                collection.upsert(
                    ids=ids,
                    documents=chunks,
                    embeddings=embeddings.tolist(),
                    metadatas=metadatas
                )

                st.session_state.pdf_processed = True

                st.session_state.pdf_stats = {
                    "pages": total_pages,
                    "characters": len(document_text),
                    "chunks": len(chunks),
                    "documents": collection.count(),
                    "filename": uploaded_file.name
                }

                st.success("Your PDF has been processed successfully!")


# ==========================================
# DOCUMENT STATISTICS
# ==========================================

if st.session_state.pdf_processed:

    stats = st.session_state.pdf_stats

    st.markdown("### 📊 Document Overview")

    st.markdown(
        f'<div class="status">🟢 Document Ready: {stats["filename"]}</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Total Pages", stats["pages"])

    with c2:
        st.metric("Characters", f'{stats["characters"]:,}')

    with c3:
        st.metric("Text Chunks", stats["chunks"])

    with c4:
        st.metric("Stored Vectors", stats["documents"])


# ==========================================
# IMPROVED HYBRID + ID-AWARE SEARCH
# ==========================================

def hybrid_search(question, collection):

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    # --------------------------------------
    # STEP 1: NORMAL SEMANTIC SEARCH
    # --------------------------------------

    query_embedding = model.encode(
        [question]
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=total_chunks,
        include=[
            "documents",
            "distances",
            "metadatas"
        ]
    )

    documents = results["documents"][0]
    distances = results["distances"][0]
    metadatas = results["metadatas"][0]
    result_ids = results["ids"][0]

    stop_words = {
        "what", "is", "the", "of", "in", "a",
        "an", "to", "for", "and", "using",
        "with", "how", "explain", "tell", "me",
        "between", "difference", "compare",
        "based", "each", "their", "does",
        "which", "are", "from", "into"
    }

    question_words = set(
        re.findall(r"[a-z0-9]+", question.lower())
    )

    question_words = question_words - stop_words

    ranked_chunks = {}

    # --------------------------------------
    # STEP 2: HYBRID RANKING
    # --------------------------------------

    experiment_match = re.search(
        r"(?:experiment|exno|ex\s*no)\s*[:#\-]?\s*(\d+)",
        question,
        re.IGNORECASE
    )

    experiment_number = (
        experiment_match.group(1)
        if experiment_match else None
    )

    asks_aim = "aim" in question_words

    for i, document in enumerate(documents):

        document_words = set(
            re.findall(r"[a-z0-9]+", document.lower())
        )

        matched_words = question_words.intersection(
            document_words
        )

        keyword_score = (
            len(matched_words) / max(len(question_words), 1)
        )

        semantic_score = 1 - distances[i]

        experiment_score = 0

        if experiment_number:

            experiment_pattern = (
                r"(?:experiment|exno|ex\s*no)\s*[:#\-]?\s*"
                + re.escape(experiment_number)
            )

            if re.search(
                experiment_pattern,
                document,
                re.IGNORECASE
            ):
                experiment_score = 1.0

        aim_score = 0

        if asks_aim and "aim" in document_words:
            aim_score = 0.5

        final_score = (
            semantic_score
            + (keyword_score * 0.8)
            + experiment_score
            + aim_score
        )

        ranked_chunks[result_ids[i]] = {
            "id": result_ids[i],
            "document": document,
            "metadata": metadatas[i],
            "distance": distances[i],
            "score": final_score,
            "reason": "Semantic + keyword search"
        }

    # --------------------------------------
    # STEP 3: DETECT PROBLEM STATEMENT IDS
    # --------------------------------------

    requested_ids = list(dict.fromkeys(
        re.findall(
            r"\bHNX26EPS\d{2}\b",
            question,
            re.IGNORECASE
        )
    ))

    requested_ids = [
        item.upper() for item in requested_ids
    ]

    # --------------------------------------
    # STEP 4: LOAD ALL STORED CHUNKS
    # --------------------------------------

    all_data = collection.get(
        include=[
            "documents",
            "metadatas"
        ]
    )

    all_ids = all_data["ids"]
    all_documents = all_data["documents"]
    all_metadatas = all_data["metadatas"]

    # --------------------------------------
    # STEP 5: FIND THE PAGES FOR EACH ID
    # --------------------------------------

    targeted_pages = set()
    found_problem_ids = []

    for problem_id in requested_ids:

        matching_pages = set()

        for i, document in enumerate(all_documents):

            if re.search(
                re.escape(problem_id),
                document,
                re.IGNORECASE
            ):

                matching_pages.add(
                    all_metadatas[i]["page"]
                )

        # If the ID is found, collect its page.
        if matching_pages:

            found_problem_ids.append(problem_id)

            targeted_pages.update(matching_pages)

        else:

            # Fallback: semantic search for the exact ID.
            fallback_results = collection.query(
                query_embeddings=model.encode(
                    [problem_id]
                ).tolist(),
                n_results=min(3, total_chunks),
                include=[
                    "documents",
                    "distances",
                    "metadatas"
                ]
            )

            fallback_docs = fallback_results["documents"][0]
            fallback_distances = fallback_results["distances"][0]
            fallback_metadatas = fallback_results["metadatas"][0]
            fallback_ids = fallback_results["ids"][0]

            for j, fallback_doc in enumerate(fallback_docs):

                if problem_id.lower() in fallback_doc.lower():

                    found_problem_ids.append(problem_id)

                    targeted_pages.add(
                        fallback_metadatas[j]["page"]
                    )

                    ranked_chunks[fallback_ids[j]] = {
                        "id": fallback_ids[j],
                        "document": fallback_doc,
                        "metadata": fallback_metadatas[j],
                        "distance": fallback_distances[j],
                        "score": 2.0,
                        "reason": f"Targeted ID search: {problem_id}"
                    }

    # --------------------------------------
    # STEP 6: ADD ALL CHUNKS FROM TARGET PAGES
    # --------------------------------------

    for i, document in enumerate(all_documents):

        page_number = all_metadatas[i]["page"]

        if page_number in targeted_pages:

            chunk_id = all_ids[i]

            # Avoid duplicate chunks.
            if chunk_id not in ranked_chunks:

                ranked_chunks[chunk_id] = {
                    "id": chunk_id,
                    "document": document,
                    "metadata": all_metadatas[i],
                    "distance": 0.0,
                    "score": 2.0,
                    "reason": "Targeted problem statement page"
                }

            else:

                ranked_chunks[chunk_id]["score"] = max(
                    ranked_chunks[chunk_id]["score"],
                    2.0
                )

                ranked_chunks[chunk_id]["reason"] = (
                    "Semantic search + targeted problem statement page"
                )

    # --------------------------------------
    # STEP 7: RANK AND RETURN RESULTS
    # --------------------------------------

    final_results = list(ranked_chunks.values())

    final_results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    # Keep all targeted page chunks.
    # Add up to five additional semantic results.
    targeted_results = [
        item for item in final_results
        if item["metadata"]["page"] in targeted_pages
    ]

    semantic_results = [
        item for item in final_results
        if item["metadata"]["page"] not in targeted_pages
    ][:5]

    combined_results = targeted_results + semantic_results

    return combined_results


# ==========================================
# CHAT INTERFACE
# ==========================================

if st.session_state.pdf_processed:

    st.divider()

    st.markdown("## 💬 Chat with Your Document")

    st.caption(
        "Ask questions about your uploaded PDF. "
        "Doc AI will find relevant information and answer using AI."
    )

    question = st.chat_input(
        "Ask something about your PDF..."
    )

    if question:

        if collection.count() == 0:

            st.warning("Please process a PDF first.")

        else:

            with st.spinner("🔍 Searching your document..."):

                relevant_chunks = hybrid_search(
                    question,
                    collection
                )

            # Prepare context
            context_parts = []

            for item in relevant_chunks:

                page_number = item["metadata"]["page"]

                context_parts.append(
                    f"PAGE {page_number}:\n{item['document']}"
                )

            context = "\n\n".join(context_parts)

            # ==========================================
            # IMPROVED MULTI-TOPIC RAG PROMPT
            # ==========================================

            prompt = f"""
You are Doc AI, an intelligent PDF question-answering assistant.

Your task is to answer the user's question using ONLY
the information available in the provided PDF context.

IMPORTANT RULES:

1. Read all the provided context carefully.
2. Use information from every relevant page.
3. Never ignore a topic explicitly requested by the user.
4. If the user mentions multiple problem statement IDs,
   handle EACH ID separately.
5. Do not say a topic is missing if its information
   is present anywhere in the context.
6. Do not mix the features or requirements of different topics.
7. Do not invent missing information.
8. If a particular detail is not specified in the PDF,
   clearly write "Not specified in the provided PDF context."
9. Preserve exact names, codes and terminology.
10. Do not use outside knowledge.
11. Mention relevant page numbers.
12. Write in clear, simple language.

FOR COMPARISON QUESTIONS:

- Identify every topic requested by the user.
- Do not limit the comparison to only two topics.
- Create a separate section for each topic.
- Compare all requested topics using the same criteria.
- If asked about input, explain what information or data
  enters the system.
- If asked about processing method, explain how the system
  works according to the PDF.
- If asked about expected output, explain what the system
  produces or delivers.
- Use a comparison table when appropriate.
- Finish with a short summary of the main differences.

IMPORTANT:
If the context contains information about three topics,
your answer must cover all three topics.

PDF CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

            # Generate AI answer
            with st.spinner("🤖 AI is preparing your answer..."):

                response = ollama.generate(
                    model="llama3.2:3b",
                    prompt=prompt,
                    options={
                        "temperature": 0,
                        "num_predict": 800
                    }
                )

            answer = response["response"].strip()

            st.session_state.chat_history.append({
                "question": question,
                "answer": answer,
                "chunks": relevant_chunks
            })

    # ==========================================
    # DISPLAY CHAT HISTORY
    # ==========================================

    for chat in st.session_state.chat_history:

        with st.chat_message("user"):
            st.write(chat["question"])

        with st.chat_message("assistant", avatar="🤖"):

            st.markdown("### ✨ AI Answer")

            st.markdown(chat["answer"])

            with st.expander(
                "📚 View retrieved content and page references"
            ):

                for i, item in enumerate(chat["chunks"]):

                    page_number = item["metadata"]["page"]

                    st.markdown(
                        f"**Chunk {i+1} | Page {page_number}**"
                    )

                    st.caption(
                        f"Distance: {item['distance']:.4f} | "
                        f"Score: {item['score']:.3f} | "
                        f"{item['reason']}"
                    )

                    st.write(item["document"])

                    st.divider()


# ==========================================
# EMPTY STATE
# ==========================================

else:

    st.divider()

    st.markdown("## 🚀 How to use Doc AI")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="custom-card">
            <div class="card-title">STEP 01</div>
            <h3>📂 Upload</h3>
            <p>Select your PDF document.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="custom-card">
            <div class="card-title">STEP 02</div>
            <h3>⚡ Process</h3>
            <p>Extract text and generate document embeddings.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="custom-card">
            <div class="card-title">STEP 03</div>
            <h3>💬 Ask</h3>
            <p>Ask questions and get AI-powered answers.</p>
        </div>
        """, unsafe_allow_html=True)


# ==========================================
# FOOTER
# ==========================================

st.markdown("""
<div class="footer">
    Built with Python, Streamlit, ChromaDB and Ollama
    <br>
    Doc AI | Intelligent Document Assistant
</div>
""", unsafe_allow_html=True)
