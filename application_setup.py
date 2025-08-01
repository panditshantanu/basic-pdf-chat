
import chromadb
import os
import shutil
import fitz  
from sentence_transformers import SentenceTransformer
import glob
from langchain_text_splitters import RecursiveCharacterTextSplitter

vector_db_name = "pdf_vector_db"
pdf_path = "./pdf files"  # Path to the directory containing PDF files

def application_setup():
    print("Starting PDF processing setup...")
    
    # Create vector store
    client = create_vector_store()
    print("Vector store created successfully")
    
    # Process PDFs and store vectors
    process_pdfs_and_store(client)
    print("PDF processing completed!")

def create_vector_store():
    vector_db_full_path = os.path.join("./vector store", vector_db_name)

    if os.path.exists(vector_db_full_path):
        shutil.rmtree(vector_db_full_path)

    os.makedirs("./vector store", exist_ok=True)

    client = chromadb.PersistentClient(path=vector_db_full_path)
    client.create_collection(name="pdf_documents")
    return client

def read_pdf(file_path):
    if not os.path.exists(file_path):  # Check if the file exists
        print(f"PDF file not found: {file_path}")
        return None

    with fitz.open(file_path) as pdf_document:
        text = ""
        for page in pdf_document:
            text += page.get_text()
    return text

def chunk_text(text, chunk_size=1000, overlap=200):
    """Split text into chunks using RecursiveCharacterTextSplitter"""
    if not text:
        return []
    
    # Initialize the recursive text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]  # Try to split on paragraphs, then lines, then words
    )
    
    # Split the text
    chunks = text_splitter.split_text(text)
    return chunks

def process_pdfs_and_store(client):
    """Process all PDFs and store vectors in ChromaDB"""
    # Load embedding model
    model = SentenceTransformer('all-MiniLM-L6-v2')
    collection = client.get_collection(name="pdf_documents")
    
    # Get all PDF files
    pdf_files = glob.glob(os.path.join(pdf_path, "*.pdf"))
    
    if not pdf_files:
        print(f"No PDF files found in {pdf_path}")
        return
    
    for pdf_file in pdf_files:
        print(f"Processing: {pdf_file}")
        
        # Read PDF text
        text = read_pdf(pdf_file)
        if not text:
            continue
            
        # Create chunks
        chunks = chunk_text(text)
        
        # Generate embeddings and store
        for i, chunk in enumerate(chunks):
            embedding = model.encode(chunk)
            
            # Store in ChromaDB
            collection.add(
                embeddings=[embedding.tolist()],
                documents=[chunk],
                metadatas=[{
                    "filename": os.path.basename(pdf_file),
                    "chunk_index": i,
                    "total_chunks": len(chunks)
                }],
                ids=[f"{os.path.basename(pdf_file)}_chunk_{i}"]
            )
        
        print(f"Stored {len(chunks)} chunks from {os.path.basename(pdf_file)}")

if __name__ == "__main__":
    application_setup()  