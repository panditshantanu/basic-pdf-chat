import chromadb
import os
from sentence_transformers import SentenceTransformer
from groq import Groq

vector_db_name = "pdf_vector_db"


import chromadb
import os
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

vector_db_name = "pdf_vector_db"

# Get API key from environment variable
GROQ_API_KEY = os.getenv('GROQ_API_KEY')

def connect_to_vector_store():
    """Connect to the existing ChromaDB"""
    vector_db_full_path = os.path.join("./vector store", vector_db_name)
    
    if not os.path.exists(vector_db_full_path):
        print("Vector store not found! Please run application_setup.py first.")
        return None
    
    client = chromadb.PersistentClient(path=vector_db_full_path)
    collection = client.get_collection(name="pdf_documents")
    return collection

def search_pdf_content(question, top_k=5):
    """Search for relevant PDF chunks"""
    collection = connect_to_vector_store()
    if not collection:
        return []
    
    model = SentenceTransformer('all-MiniLM-L6-v2')
    question_embedding = model.encode(question)
    
    results = collection.query(
        query_embeddings=[question_embedding.tolist()],
        n_results=top_k
    )
    
    # Extract just the text content
    if results and results['documents'][0]:
        return results['documents'][0]
    return []

def chat_with_llm(question, pdf_context):
    """Send question and PDF context to Groq LLM"""
    client = Groq(api_key=GROQ_API_KEY)
    
    # Create a more focused prompt
    system_prompt = """You are a helpful assistant that answers questions based on PDF document content. 
    Answer directly and specifically using ONLY the provided context. If you find the exact answer in the context, quote it directly."""
    
    # Combine context more clearly
    context_text = "\n\n---CONTEXT---\n".join(pdf_context)
    
    user_prompt = f"""
    Based on this PDF content:
    
    {context_text}
    
    Question: {question}
    
    Answer the question using ONLY the information provided above. If the answer is in the text, quote it exactly.
    """
    
    try:
        response = client.chat.completions.create(
            model="llama3-8b-8192",  # Updated Groq model
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            max_tokens=800,
            temperature=0.1  # Lower temperature for more accurate responses
        )
        
        return response.choices[0].message.content
    
    except Exception as e:
        return f"Error connecting to LLM: {str(e)}"

def main():
    print("PDF Chat Assistant")
    print("Powered by Groq LLM + Your PDF Knowledge Base")
    print("Type 'quit' to exit")
    print("-" * 50)
    
    # Check API key
    if not GROQ_API_KEY:
        print("Please set your Groq API key!")
        print("1. Get free key from: https://console.groq.com/")
        print("2. Set environment variable: GROQ_API_KEY=your-key-here")
        print("3. Or create a .env file with: GROQ_API_KEY=your-key-here")
        return
    
    while True:
        question = input("\nAsk me about your PDF: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not question:
            print("Please enter a question.")
            continue
        
        print("\nSearching PDF content...")
        
        # Search for relevant PDF chunks
        pdf_context = search_pdf_content(question)
        
        if not pdf_context:
            print("No relevant content found in your PDF.")
            continue
        
        print("Generating response...")
        
        # Get LLM response
        response = chat_with_llm(question, pdf_context)
        
        print("\n" + "="*50)
        print("Assistant:")
        print("="*50)
        print(response)
        print("="*50)

if __name__ == "__main__":
    main()
