import os

from dotenv import load_dotenv
from operator import itemgetter

load_dotenv()

from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import GoogleGenerativeAI

print("Initializing...")

# Initialize the embeddings and LLM
embeddings = OllamaEmbeddings(model="qwen3-embedding")
# llm = ChatOllama(model="qwen3:1.7b", temperature=0)
llm = GoogleGenerativeAI(model="gemini-flash-latest", temperature=0)

# Initialize the vector store and retriever
vectorstore = PineconeVectorStore(
    index_name=os.environ.get("INDEX_NAME"), 
    embedding=embeddings
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})


prompt_template = ChatPromptTemplate.from_template(
    """
    Answer the question based only on the following context.
    
    {context}
    
    Question: {question}
    
    Provide a detailed answer:
    """
)

def format_docs(docs):
    """Format retrieved documents as a one single string

    Args:
        docs (_type_): _description_
    """
    
    return "\n\n".join([doc.page_content for doc in docs])

# ========================================================================
# Option 1: Use implementation WITHOUT LCEL
# ========================================================================
def retrieval_chain_without_lcel(query: str):
    """
    Simple retrieval chain without LCEL.
    Manually retrieves documents, formats them, and generates response.

    Args:
        query (str): _description_
    """
    
    # Step 1: Retrieve relevant documents
    docs = retriever.invoke(query)
    
    # Step 2: Format documents into context string
    context = format_docs(docs)
    
    # Step 3: Format the prompt with context & question
    messages = prompt_template.format_messages(context=context, question=query)
    
    # Step 4: invoke llm
    response = llm.invoke(messages)
    
    return response


# ========================================================================
# Option 2: Use implementation USING LCEL
# ========================================================================
def create_retrieval_chain_with_lcel():
    """
    Create a retrieval chain using LCEL.
    Returns a chain that can be invoked with {"question": "..."}
    """
    
    retrieval_chain = (
        RunnablePassthrough.assign(
            context=itemgetter("question") | retriever | format_docs
        )
        | prompt_template
        | llm
        | StrOutputParser()
    )
    return retrieval_chain

if __name__ == "__main__":
    print("Retrieving...")
    
    query = "What is pinecone in machine learning?"
    
    # ========================================================================
    # Option 0: Raw invocation without RAG
    # ========================================================================
    # print("\n" + "=" * 70)
    # print("IMPLEMENTATION 0: Raw LLM Invocation (No RAG)")
    # print("=" * 70)
    # result_raw = llm.invoke([HumanMessage(content=query)])
    # print("\nAnswer:")
    # print(result_raw)
    
    
    # ========================================================================
    # Option 1: Use implementation WITHOUT LCEL
    # ========================================================================
    # print("\n" + "=" * 70)
    # print("IMPLEMENTATION 1: Use implementation WITHOUT LCEL")
    # print("=" * 70)
    # result_without_lcel = retrieval_chain_without_lcel(query)
    # print("\nAnswer:")
    # print(result_without_lcel)
    
    
    # ========================================================================
    # Option 2: Use implementation USING LCEL
    # ========================================================================
    print("\n" + "=" * 70)
    print("IMPLEMENTATION 2: Use implementation USING LCEL")
    print("=" * 70)
    chain_with_lcel = create_retrieval_chain_with_lcel()
    result_with_lcel = chain_with_lcel.invoke({"question": query})
    print("\nAnswer:")
    print(result_with_lcel)