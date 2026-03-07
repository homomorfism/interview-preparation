# RAG (Retrieval-Augmented Generation)

## What This Does

This project builds a Q&A bot that answers questions about a PDF document using RAG. Instead of relying solely on the LLM's training data, RAG retrieves relevant chunks from your own documents and includes them in the prompt — grounding the answer in your actual data.

### How RAG Works

1. **Load** — Read the PDF and split it into smaller text chunks
2. **Embed** — Convert each chunk into a vector embedding using an embedding model
3. **Store** — Save embeddings in a vector database (ChromaDB)
4. **Retrieve** — When a user asks a question, find the most similar chunks
5. **Generate** — Pass the retrieved chunks + question to the LLM to generate an answer

### Key Concepts

- **Vector Database**: Stores embeddings and enables similarity search (ChromaDB, Pinecone, Weaviate)
- **Chunking Strategies**: How you split documents matters — too small loses context, too large adds noise
- **Embedding Models**: Models that convert text to numerical vectors (OpenAI `text-embedding-3-small`, HuggingFace models)
- **Retrieval Methods**: Similarity search, MMR (Maximum Marginal Relevance), hybrid search (combining semantic + keyword)

## Setup

```bash
# From the project root
uv sync
export OPENAI_API_KEY="your-key-here"
```

## How to Run

```bash
# Basic RAG Q&A over a PDF
python rag_qa.py --pdf your_document.pdf --query "What is the main topic?"

# Compare different chunking strategies
python rag_qa.py --pdf your_document.pdf --query "What is the main topic?" --chunk-size 500
python rag_qa.py --pdf your_document.pdf --query "What is the main topic?" --chunk-size 1000
```

## Interview Talking Points

- Explain the trade-off between chunk size and retrieval quality
- How would you handle a case where the answer spans multiple chunks?
- What's the difference between similarity search and MMR?
- How would you evaluate whether your RAG pipeline is actually returning good answers? (leads into Topic 3)
