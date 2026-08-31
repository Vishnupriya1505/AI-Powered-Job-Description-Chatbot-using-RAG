from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma

# Load embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Connect to ChromaDB
vector_db = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

# Load LLM
llm = ChatOllama(
    model="llama3.2"
)

print("\n🤖 RAG Chatbot is ready!")
print("Type 'exit' to stop the chatbot.\n")

while True:

    # Get question from user
    question = input("You: ")

    # Exit condition
    if question.lower() == "exit":
        print("\nChatbot: Goodbye! 👋")
        break

    # Retrieve relevant documents
    docs = vector_db.similarity_search(question, k=5)

    # Combine retrieved documents
    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    # Create prompt
    prompt = f"""
You are a helpful assistant.

Answer the question ONLY using the information provided
in the context below.

If the answer is not available in the context, say:
"I could not find this information in the provided document."

Do NOT use your general knowledge.
Do NOT add information that is not present in the context.

Context:
{context}

Question:
{question}

Answer:
"""

    # Generate answer
    response = llm.invoke(prompt)

    print("\nChatbot:")
    print(response.content)
    print()