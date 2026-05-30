from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

DOCS_PATH = './docs'
CHROMA_PATH = './chroma_db'
EMBED_MODEL = 'nomic-embed-text'

def ingest_documents():
    print(f"Loading PDFs....")
    loader = PyPDFDirectoryLoader(DOCS_PATH)
    documents = loader.load()

    if not documents:
        print(f"ERROR: No documents found for ingestion !")
        return
    
    print(f"INFO: Loaded {len(documents)} page(s). Chunking...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)
    print(f"INFO: Created {len(chunks)} chunks. Embedding into ChromaDB...")

    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )
    print(f"INFO: Done !. Stored {len(chunks)} chunks in ChromaDB.")
    return vector_store

if __name__ == "__main__":
    ingest_documents()
