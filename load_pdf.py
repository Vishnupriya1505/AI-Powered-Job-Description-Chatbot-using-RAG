from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("data/Generative AI Developer.pdf")

documents = loader.load()

for i, document in enumerate(documents):
    print(f"\n--- Page {i + 1} ---\n")
    print(document.page_content)