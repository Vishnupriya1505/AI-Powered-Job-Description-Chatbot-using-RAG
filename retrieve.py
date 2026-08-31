from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# 1. Load the embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# 2. Connect to ChromaDB
vector_db = Chroma(
    persist_directory="../chroma_db",
    embedding_function=embeddings
)

# 3. Ask a question
query = "What are the key responsibilities of the Generative AI Developer?"

# 4. Retrieve the 2 most relevant chunks
results = vector_db.similarity_search(query, k=2)

# 5. Display the results
for i, document in enumerate(results):
    print(f"\n--- Result {i + 1} ---\n")
    print(document.page_content)