"""
Ingestion script for processing data.

"""

import os

from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import CharacterTextSplitter
from langchain_unstructured import UnstructuredLoader

load_dotenv()

if __name__ == "__main__":
    loader = UnstructuredLoader(
        "mediumblog1.txt",
        encoding="utf-8",
        chunking_strategy="basic",
        max_characters=1000000,
    )
    documents = loader.load()

    print("Splitting...")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(documents)

    print(f"Split into {len(texts)} chunks")

    embeddings = OllamaEmbeddings(model="qwen3-embedding")

    print("Ingesting...")

    PineconeVectorStore.from_documents(
        documents=texts,
        embedding=embeddings,
        index_name=os.environ.get("INDEX_NAME"),
    )

    print("Ingestion complete!")
