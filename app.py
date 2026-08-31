import streamlit as st
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="AI-Powered Job Description Chatbot using RAG",
    page_icon="🤖"
)

st.title("🤖 AI-Powered Job Description Chatbot using RAG")
st.write("Upload a PDF and ask questions about its content.")


# -----------------------------------
# SESSION STATE
# -----------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

if "current_pdf" not in st.session_state:
    st.session_state.current_pdf = None

if "db_path" not in st.session_state:
    st.session_state.db_path = None


# -----------------------------------
# LOAD MODELS
# -----------------------------------

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

llm = ChatOllama(
    model="llama3.2"
)


# -----------------------------------
# PDF UPLOAD
# -----------------------------------

uploaded_file = st.file_uploader(
    "📄 Upload a PDF",
    type=["pdf"]
)


if uploaded_file is not None:

    # If a new PDF is uploaded
    if st.session_state.current_pdf != uploaded_file.name:

        st.session_state.messages = []
        st.session_state.pdf_processed = False
        st.session_state.current_pdf = uploaded_file.name

    # Process button
    if st.button("⚙️ Process PDF"):

        with st.spinner("Processing PDF..."):

            # Create data folder
            os.makedirs("data", exist_ok=True)

            # Save PDF
            pdf_path = os.path.join(
                "data",
                uploaded_file.name
            )

            with open(pdf_path, "wb") as f:
                f.write(uploaded_file.getbuffer())


            # -----------------------------------
            # LOAD PDF
            # -----------------------------------

            loader = PyPDFLoader(pdf_path)

            documents = loader.load()


            # -----------------------------------
            # SPLIT TEXT
            # -----------------------------------

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=100
            )

            chunks = text_splitter.split_documents(
                documents
            )


            # -----------------------------------
            # CREATE UNIQUE DATABASE PATH
            # -----------------------------------

            pdf_name = os.path.splitext(
                uploaded_file.name
            )[0]

            db_path = os.path.join(
                "chroma_db",
                pdf_name
            )

            os.makedirs(db_path, exist_ok=True)


            # -----------------------------------
            # CREATE CHROMADB
            # -----------------------------------

            Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                persist_directory=db_path
            )


            # Save database path
            st.session_state.db_path = db_path

            # Mark PDF as processed
            st.session_state.pdf_processed = True


        st.success("✅ PDF processed successfully!")

        st.rerun()


# -----------------------------------
# CHATBOT
# -----------------------------------

if st.session_state.pdf_processed:

    st.divider()

    st.subheader(
        f"💬 Chatting with: {st.session_state.current_pdf}"
    )


    # Connect to the correct ChromaDB
    vector_db = Chroma(
        persist_directory=st.session_state.db_path,
        embedding_function=embeddings
    )


    # -----------------------------------
    # DISPLAY CHAT HISTORY
    # -----------------------------------

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.write(message["content"])


    # -----------------------------------
    # CHAT INPUT
    # -----------------------------------

    question = st.chat_input(
        "Ask a question about the PDF..."
    )


    if question:

        # Display user message
        with st.chat_message("user"):
            st.write(question)


        # Store user message
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })


        # -----------------------------------
        # RETRIEVE DOCUMENTS
        # -----------------------------------

        docs = vector_db.similarity_search(
            question,
            k=5
        )


        context = "\n\n".join(
            doc.page_content
            for doc in docs
        )


        # -----------------------------------
        # CREATE PROMPT
        # -----------------------------------

        prompt = f"""
You are a helpful PDF chatbot.

Answer the question ONLY using the information
provided in the context below.

If the answer is not available in the context, say:

"I could not find this information in the provided document."

Do not use outside knowledge.
Do not make up information.

Context:
{context}

Question:
{question}

Answer:
"""


        # -----------------------------------
        # GENERATE ANSWER
        # -----------------------------------

        with st.chat_message("assistant"):

            with st.spinner("Thinking... 🤔"):

                response = llm.invoke(prompt)

                answer = response.content


            st.write(answer)


        # Store assistant response
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })


# -----------------------------------
# CLEAR CHAT
# -----------------------------------

if st.session_state.pdf_processed:

    if st.button("🗑️ Clear Chat"):

        st.session_state.messages = []

        st.rerun()


# -----------------------------------
# INITIAL MESSAGE
# -----------------------------------

if not st.session_state.pdf_processed:

    st.info(
        "👆 Upload a PDF and click 'Process PDF' to start chatting."
    )