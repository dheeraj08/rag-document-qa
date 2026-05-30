from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

CHROMA_PATH = "./chroma_db"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2"

PROMPT_TEMPLATE = """
You are a helpful assistant. Answer the question only based on the following context

{context}

Question: {question}

Give a clear and concise answer based on the context above.

If the answer is not in the context, say "I do not have enough information to answer that."
"""

def load_rag_chain():
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vector_store = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings
    )
    retriever = vector_store.as_retriever(
        search_kwargs = {"k": 3}
    )
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    llm = OllamaLLM(model=LLM_MODEL)

    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain