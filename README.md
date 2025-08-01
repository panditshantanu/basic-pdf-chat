# PDF Q&A Application

A simple Python application that allows you to chat with your PDF documents using AI. Upload PDFs, ask questions, and get intelligent answers based on the document content.

## Features

- Process PDF files and store them in a vector database
- Ask natural language questions about your PDFs
- Get AI-powered responses using Groq's free LLM
- Semantic search to find relevant content
- Simple command-line interface

## Requirements

- Python 3.8 or higher
- Internet connection (for AI responses)
- Free Groq API key

## Installation

1. Clone or download this project to your computer

2. Open a terminal/command prompt in the project directory

3. Install required packages:
   ```
   pip install -r requirements.txt
   ```

## Setup

1. Get a free Groq API key:
   - Go to https://console.groq.com/
   - Sign up for a free account
   - Create an API key
   - Copy the key

2. Set up your API key (choose one method):

   **Method A - Environment Variable:**
   ```
   set GROQ_API_KEY=your-actual-api-key-here
   ```
   
   **Method B - .env file:**
   - Copy `.env.example` to `.env`
   - Edit `.env` and replace `your-groq-api-key-here` with your actual key

## How to Use

### Step 1: Add Your PDF Files
- Copy your PDF files into the "pdf files" folder
- You can add multiple PDF files

### Step 2: Process PDFs (First Time Only)
Run this command to process your PDFs and create the vector database:
```
python application_setup.py
```

This will:
- Read all PDF files from the "pdf files" folder
- Split content into chunks
- Generate embeddings
- Store everything in the "vector store" folder

### Step 3: Start Chatting
Run the chat application:
```
python chat_app.py
```

Now you can:
- Ask questions about your PDF content
- Get AI-powered answers
- Type 'quit' to exit

## Example Usage

```
PDF Chat Assistant
Powered by Groq LLM + Your PDF Knowledge Base
Type 'quit' to exit
--------------------------------------------------

Ask me about your PDF: What is this document about?

Searching PDF content...
Generating response...

==================================================
Assistant:
Based on the PDF content, this document appears to be about...
==================================================
```

## File Structure

```
PDF QnA/
├── pdf files/              # Put your PDF files here
├── vector store/            # Vector database (auto-created)
├── application_setup.py     # Run once to process PDFs
├── chat_app.py             # Main chat application
└── README.md               # This file
```

## Troubleshooting

**"Vector store not found" error:**
- Run application_setup.py first to process your PDFs

**"No PDF files found" message:**
- Make sure PDF files are in the "pdf files" folder
- Check that files have .pdf extension

**API connection errors:**
- Verify your Groq API key is correct
- Check your internet connection
- Make sure you haven't exceeded free tier limits

## Adding New PDFs

To add new PDF files:
1. Copy new PDFs to the "pdf files" folder
2. Run application_setup.py again to reprocess all files
3. Start chat_app.py to chat with updated content

## Notes

- The application uses Groq's free tier (generous limits)
- PDFs are processed locally for privacy
- Vector database is stored locally
- First run downloads the embedding model (about 80MB)

## Support

If you encounter issues:
1. Check that all requirements are installed
2. Verify your API key is valid
3. Ensure PDF files are readable and not password-protected
4. Check the console for specific error messages
