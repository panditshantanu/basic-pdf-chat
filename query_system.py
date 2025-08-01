import chromadb
import os
from sentence_transformers import SentenceTransformer

vector_db_name = "pdf_vector_db"

def connect_to_vector_store():
    """Connect to the existing ChromaDB"""
    vector_db_full_path = os.path.join("./vector store", vector_db_name)
    
    if not os.path.exists(vector_db_full_path):
        print("Vector store not found! Please run application_setup.py first.")
        return None
    
    client = chromadb.PersistentClient(path=vector_db_full_path)
    collection = client.get_collection(name="pdf_documents")
    return collection

def query_pdfs(question, top_k=5):
    """Query the PDF documents and return relevant chunks"""
    # Connect to vector store
    collection = connect_to_vector_store()
    if not collection:
        return None
    
    # Load the same embedding model used during setup
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Generate embedding for the question
    question_embedding = model.encode(question)
    
    # Search for similar chunks
    results = collection.query(
        query_embeddings=[question_embedding.tolist()],
        n_results=top_k
    )
    
    return results

def format_results(results):
    """Format the search results nicely"""
    if not results or not results['documents'][0]:
        return "No relevant information found."
    
    formatted_output = "\n" + "="*50 + "\n"
    formatted_output += "SEARCH RESULTS:\n"
    formatted_output += "="*50 + "\n"
    
    for i, (doc, metadata) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
        formatted_output += f"\nResult {i+1}:\n"
        formatted_output += f"File: {metadata['filename']}\n"
        formatted_output += f"Chunk: {metadata['chunk_index']}/{metadata['total_chunks']}\n"
        formatted_output += f"Content: {doc[:500]}...\n"
        formatted_output += "-"*30 + "\n"
    
    return formatted_output

def main():
    print("PDF Q&A System")
    print("Type 'quit' to exit")
    print("-" * 30)
    
    while True:
        question = input("\nEnter your question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not question:
            print("Please enter a question.")
            continue
        
        print("\nSearching...")
        results = query_pdfs(question)
        
        if results:
            print(format_results(results))
        else:
            print("Error occurred during search.")

if __name__ == "__main__":
    main()
