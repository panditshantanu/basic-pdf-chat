import chromadb
import os
from sentence_transformers import SentenceTransformer

vector_db_name = "pdf_vector_db"

def connect_to_vector_store():
    """Connect to the existing ChromaDB"""
    vector_db_full_path = os.path.join("./vector store", vector_db_name)
    
    if not os.path.exists(vector_db_full_path):
        print("Vector store not found!")
        return None
    
    client = chromadb.PersistentClient(path=vector_db_full_path)
    collection = client.get_collection(name="pdf_documents")
    return collection

def debug_search(question, top_k=5):
    """Debug what content is being retrieved"""
    collection = connect_to_vector_store()
    if not collection:
        return
    
    model = SentenceTransformer('all-MiniLM-L6-v2')
    question_embedding = model.encode(question)
    
    results = collection.query(
        query_embeddings=[question_embedding.tolist()],
        n_results=top_k
    )
    
    print(f"\nDEBUG: Searching for: '{question}'")
    print("="*60)
    
    if results and results['documents'][0]:
        for i, (doc, metadata) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
            print(f"\nCHUNK {i+1}:")
            print(f"File: {metadata['filename']}")
            print(f"Chunk: {metadata['chunk_index']}/{metadata['total_chunks']}")
            print(f"Content Preview: {doc[:200]}...")
            print(f"Full Content: {doc}")
            print("-"*60)
    else:
        print("No results found!")

# Test the specific question
if __name__ == "__main__":
    question = "what text did linnie get from her teammates"
    debug_search(question)
    
    print("\n" + "="*60)
    print("Let's also try broader searches:")
    print("="*60)
    
    # Try alternative searches
    debug_search("linnie teammates text messages", 3)
    debug_search("great steal nice shot", 3)
    debug_search("championship game couch", 3)
