# LangChain & LlamaIndex

## What This Does

This project implements the same conversational chatbot using both **LangChain** and **LlamaIndex**, so you can compare the two frameworks side-by-side. Both are orchestration frameworks for building LLM applications, but they have different philosophies:

- **LangChain**: General-purpose — chains, agents, tools, memory. More flexible, broader scope.
- **LlamaIndex**: Data-focused — excels at indexing, retrieval, and querying over your data. More opinionated for RAG.

### Key LangChain Concepts

- **Chains**: Composable sequences of operations (prompt -> LLM -> parser)
- **Memory**: Conversation history management (buffer, summary, window)
- **Agents**: LLMs that can decide which tools to call
- **Document Loaders/Retrievers**: Standardized interfaces for data ingestion

### Key LlamaIndex Concepts

- **Index**: Data structure over your documents (VectorStoreIndex, TreeIndex, etc.)
- **Query Engine**: Interface to query an index with natural language
- **Retrievers**: Control how documents are fetched from the index
- **Node**: A chunk of a document with metadata

## Setup

```bash
# From the project root
uv sync
export OPENAI_API_KEY="your-key-here"
```

## How to Run

```bash
# LangChain conversational chatbot
python langchain_chat.py

# LlamaIndex conversational chatbot
python llamaindex_chat.py
```

Both scripts start an interactive chat loop. Type your messages and see how each framework handles conversation history and responses.

## Interview Talking Points

- When would you choose LangChain over LlamaIndex, and vice versa?
- How does memory management differ between the two?
- What are the trade-offs of LangChain's flexibility vs LlamaIndex's opinionated approach?
