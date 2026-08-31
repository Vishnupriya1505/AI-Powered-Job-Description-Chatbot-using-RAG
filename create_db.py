from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
# Load PDF
loader = PyPDFLoader("data/Generative AI Developer.pdf")
documents = loader.load()
print("Total pages:", len(documents))
# Split the PDF into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks = text_splitter.split_documents(documents)
print("Total chunks:", len(chunks))
# Create embeddings
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)
# Create ChromaDB
vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma_db"
)
print("\nDatabase created successfully!")