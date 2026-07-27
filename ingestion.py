import asyncio
import os
import ssl
from typing import Any, Dict, List

import certifi
from dotenv import load_dotenv

load_dotenv()

from langchain.text_splitter import RecusrsiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap


from logger import (Colors, log_error, log_header, log_info, log_success, log_warning)


# CONST
EMBEDDINGS_MODEL = "qwen3-embedding"

# Configure SSL context to use certifi certificates
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()


embeddings = OllamaEmbeddings(model=EMBEDDINGS_MODEL, dimensions=4096)

async def main():
    """
    Main async function to orchestrate the entire process
    """
    pass


if __name__ == "__main__":
    asyncio.run(main())
