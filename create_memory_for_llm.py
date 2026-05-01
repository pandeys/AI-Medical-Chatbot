from langchain_community.document_loaders import PyMuPDFLoader, DirectoryLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

DATA_PATH = "data/"

# Step 1: Load Raw PDF
def load_pdf_files(pdf_directory):
    loader = DirectoryLoader(pdf_directory, glob="*.pdf", loader_cls=PyMuPDFLoader)
    documents = loader.load()
    return documents

documents = load_pdf_files(DATA_PATH)
print("Length of PDF Pages:", len(documents))

# Step 2: Create Chunks
def create_chunks(extracted_data):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_documents(extracted_data)
    return chunks

text_chunks = create_chunks(documents)
print("Length of Text Chunks:", len(text_chunks))

# Step 3: Create Vector Embedding

def get_embedding_model(chunks):    
    embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return embedding_model

embedding_model = get_embedding_model(text_chunks)
print("Embedding Model Loaded:", embedding_model)

# Store embeddings in FAISS
DB_FAISS_PATH = "vectorstore/db_faiss"

def store_embeddings(chunks, embedding_model):    
    vector_store = FAISS.from_documents(chunks, embedding_model)
    return vector_store

db=store_embeddings(text_chunks, embedding_model)
db.save_local(DB_FAISS_PATH)