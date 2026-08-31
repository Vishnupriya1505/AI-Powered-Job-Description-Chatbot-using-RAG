from langchain_ollama import ChatOllama

llm = ChatOllama(model="llama3.2")

response = llm.invoke("What is Retrieval-Augmented Generation (RAG)? Explain in simple words.")

print(response.content)