"""
RAG Q&A Bot — Answer questions about a PDF using retrieval-augmented generation.

Uses LangChain + ChromaDB + OpenAI to:
1. Load and chunk a PDF
2. Embed chunks into a vector store
3. Retrieve relevant chunks for a query
4. Generate an answer grounded in the retrieved context
"""

import argparse
import os

from dotenv import load_dotenv
from langchain.chains import RetrievalQA
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()


def build_rag_chain(pdf_path: str, chunk_size: int = 1000, chunk_overlap: int = 200):
    """Load a PDF, chunk it, embed it, and return a RetrievalQA chain."""

    # 1. Load the PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    print(f"Loaded {len(documents)} pages from {pdf_path}")

    # 2. Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap})")

    # 3. Embed and store in ChromaDB
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = Chroma.from_documents(chunks, embeddings)
    print(f"Stored {len(chunks)} embeddings in ChromaDB")

    # 4. Create a retrieval chain
    retriever = vectorstore.as_retriever(
        search_type="similarity",  # Try "mmr" for diversity
        search_kwargs={"k": 4},
    )

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",  # "stuff" = concatenate all retrieved docs into one prompt
        retriever=retriever,
        return_source_documents=True,
    )

    return chain


def main():
    parser = argparse.ArgumentParser(description="RAG Q&A over a PDF")
    parser.add_argument("--pdf", required=True, help="Path to the PDF file")
    parser.add_argument("--query", required=True, help="Question to ask")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Chunk size for splitting")
    parser.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap")
    args = parser.parse_args()

    if not os.path.exists(args.pdf):
        print(f"Error: PDF not found at {args.pdf}")
        return

    chain = build_rag_chain(args.pdf, args.chunk_size, args.chunk_overlap)

    result = chain.invoke({"query": args.query})

    print("\n" + "=" * 60)
    print("QUESTION:", args.query)
    print("=" * 60)
    print("ANSWER:", result["result"])
    print("\n--- Source Documents ---")
    for i, doc in enumerate(result["source_documents"]):
        print(f"\n[{i + 1}] Page {doc.metadata.get('page', '?')}:")
        print(doc.page_content[:200] + "...")


if __name__ == "__main__":
    main()
