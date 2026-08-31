from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma

# Load embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Connect to ChromaDB
vector_db = Chroma(
    persist_directory="../chroma_db",
    embedding_function=embeddings
)

# Ask a question
query = "What skills are required for the Generative AI Developer role?"

# Retrieve relevant documents
results = vector_db.similarity_search(query, k=3)

# Combine retrieved content
context = "\n\n".join([doc.page_content for doc in results])

# Load LLM
llm = ChatOllama(
    model="llama3.2"
)

# Create prompt
prompt = f"""
Answer the question using only the following context.

Context:
{context}

Question:
{query}
"""

# Generate answer
response = llm.invoke(prompt)

print("\nAnswer:\n")
print(response.content)