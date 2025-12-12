from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser
from dotenv import load_dotenv
import os

# Basic config
load_dotenv()
HF_API_KEY = os.getenv("HF_API_KEY")  # put your huggingface token in .env as HF_API_KEY
PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "my_collection"

# -------------------------
# 1) Load dataset (web page)
# -------------------------
def load_dataset(url: str):
    """ Load URL -> list[Document]. Use loader.load() to get list of Document objects
        WebBaseLoader returns Document objects with .page_content and .metadata (source).
    """
    loader = WebBaseLoader(web_path=url, raise_for_status=True)
    docs = loader.load()  # <-- important: load(), not lazy_load()
    return docs

# -------------------------
# 2) Split documents
# -------------------------
def splitting_docs(docs):
    """ Use split_documents to preserve metadata per chunk (recommended)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(docs)   # returns list[Document] with metadata preserved
    return chunks

# -------------------------
# 3) Embedding model helper
# -------------------------
def get_embedding_model():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# -------------------------
# 4) Build / persist Chroma vectorstore
# -------------------------
def create_vectordb(chunks, embedding, persist_directory=PERSIST_DIR, collection_name=COLLECTION_NAME):
    """ Simple: Chroma will compute embeddings via the embedding object and persist to disk."""
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory=persist_directory,
        collection_name=collection_name
    )
    return vectordb

def load_vectordb(embedding, persist_directory=PERSIST_DIR, collection_name=COLLECTION_NAME):
    """ Load an existing Chroma database (fast). This avoids re-indexing each time."""
    vectordb = Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding,
        collection_name=collection_name
    )
    return vectordb

# -----------------------------   
# 5 set up your LLM and prompt template
# -----------------------------
def get_llm():
    """Create LLM instance connected to HF Inference Endpoint (HuggingFaceEndpoint)."""
    if not HF_API_KEY:
        raise ValueError("Please set HF_API_KEY environment variable.")
    return HuggingFaceEndpoint(
        repo_id="mistral-7B-mini",
        huggingfacehub_api_token=HF_API_KEY,
        max_new_tokens=200,
        temperature=0.2
    )

# A small prompt template (you can expand/format safely)
PROMPT = ChatPromptTemplate.from_template(
    template=(
        "You are a helpful medical assistant. Answer only using the provided context. "
        "If the answer is not in the context, say 'I don't know' or admit uncertainty.\n\n"
        "Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    ),
    input_variables=["context", "question"]
)

# ---------------------------------------------   
# 6 Retrieval of relevant context and generation of answer
# ---------------------------------------------
def format_docs(docs):
    """Formats a list of retrieved documents into a single string for the prompt."""
    return "\n\n---\n\n".join(doc.page_content for doc in docs)

if __name__ == "__main__":
    # --- 0. Setup and Initialization ---
    USER_QUERY = "How are medical devices classified by risk?" 
    WEB_URL = "https://www.fda.gov/medical-devices/about-medical-devices" 

    embedding_model = get_embedding_model()
    llm = get_llm() 

    # 1. Load or Create Vector Database (Necessary Setup Step)
    if os.path.exists(PERSIST_DIR) and len(os.listdir(PERSIST_DIR)) > 0:
        print(f"Loading existing vector DB from {PERSIST_DIR}...")
        vectordb = load_vectordb(embedding_model)
    else:
        print(f"Creating new vector DB at {PERSIST_DIR}...")
        docs = load_dataset(WEB_URL)
        chunks = splitting_docs(docs)
        vectordb = create_vectordb(chunks, embedding_model)

    # 2. Define Retriever 
    # The retriever is an LCEL Runnable that takes the question and outputs documents.
    retriever = vectordb.as_retriever(
        search_type="mmr",
        search_kwargs={'k': 4, 'fetch_k': 10} 
    )

    # 3. Define the LCEL RAG Chain with Direct Integration
    rag_chain = (
        {
            # Retrieval Step: The retriever is run, and its output (list of Documents) 
            # is piped directly into the format_docs function.
            "context": retriever | format_docs, 
            
            # Question Step: The initial input (USER_QUERY) is passed straight through 
            # to become the 'question' key in the final prompt template.
            "question": RunnablePassthrough()    
        }
        | PROMPT  # Input is now {'context': str, 'question': str}. Pipe to the Prompt.
        | llm     # Pipe the resulting PromptValue to the LLM.
        | StrOutputParser() # Parse the final output string from the LLM.
    )

    # 4. Invoke the Chain
    print(f"Running RAG Chain for Query: {USER_QUERY}")
    try:
        response = rag_chain.invoke(USER_QUERY)
        print("\n--- Final Answer ---")
        print(response)
    except Exception as e:
        print(f"An error occurred during chain execution: {e}")
    

