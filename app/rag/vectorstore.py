# NOW WE WILL CREATE VECTOR EMBEDDING OF THE CHUNKED DOCUMENTS

import time
from pinecone import Pinecone , ServerlessSpec
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from app.core.config import get_settings

settings = get_settings()

_embeddings = None
_vectorstore = None

EMBEDDING_DIMENSIONS = {
    "gemini-embedding-001": 3072,
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
    "all-minilm-l6-v2": 384,
}


# This function returns the embedding dimension for the given model name. If the model name is not provided, it uses the embedding model from the settings. It raises a RuntimeError if the embedding model is not configured and a ValueError if the embedding model is unsupported.
def get_embedding_dimension(model_name: str | None = None) -> int:
    name = (model_name or settings.embedding_model or "").strip()
    if not name:
        raise RuntimeError("Embedding model is not configured")
    normalized = name.lower()
    if normalized in EMBEDDING_DIMENSIONS:
        return EMBEDDING_DIMENSIONS[normalized]
    if "gemini-embedding-001" in normalized:
        return 3072
    if "text-embedding-3-small" in normalized:
        return 1536
    if "text-embedding-3-large" in normalized:
        return 3072
    if "text-embedding-ada-002" in normalized:
        return 1536
    if "all-minilm" in normalized:
        return 384
    raise ValueError(
        f"Unsupported embedding model '{model_name or settings.embedding_model}' for Pinecone. "
        "Add the matching dimension to EMBEDDING_DIMENSIONS."
    )


# This function returns the embeddings object. It initializes the embeddings object if it is None, using the GoogleGenerativeAIEmbeddings class with the embedding model and Google API key from the settings. It raises a RuntimeError if the Google API key is missing.
def get_embeddings():
    global _embeddings
    if _embeddings is None:
        if not settings.google_api_key:
            raise RuntimeError("GOOGLE_API_KEY is missing")
        _embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=settings.google_api_key,
        )
    return _embeddings


# This function ensures that the Pinecone index exists and has the correct dimension. If the index does not exist, it creates it with the desired dimension and waits until it is ready. If the index exists but has a different dimension, it deletes the index and recreates it with the correct dimension. 
def ensure_index():
    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is missing")
    desired_dimension = get_embedding_dimension()
    pc = Pinecone(api_key=settings.pinecone_api_key)
    names = [x["name"] for x in pc.list_indexes()]

    if settings.pinecone_index_name in names:   # THis part checks if the index already exists. If it does, it retrieves the index information and checks the current dimension. If the current dimension is different from the desired dimension, it deletes the index and waits until it is removed from the list of indexes.
        index_info = pc.describe_index(settings.pinecone_index_name)
        current_dimension = getattr(index_info, "dimension", None)
        if current_dimension is None and isinstance(index_info, dict):
            current_dimension = index_info.get("dimension")
        if current_dimension is not None and current_dimension != desired_dimension:
            pc.delete_index(name=settings.pinecone_index_name)
            while settings.pinecone_index_name in [x["name"] for x in pc.list_indexes()]:
                time.sleep(1)

    # This part checks if the index does not exist. If it does not, it creates the index with the desired dimension and waits until it is ready.
    if settings.pinecone_index_name not in [x["name"] for x in pc.list_indexes()]:
        pc.create_index(
            name=settings.pinecone_index_name,
            dimension=desired_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(settings.pinecone_index_name).status["ready"]:
            time.sleep(1)

    return pc.Index(settings.pinecone_index_name)


# This function returns the vector store object. It initializes the vector store object if it is None, using the PineconeVectorStore class with the index, embeddings, and namespace from the settings.
def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        index = ensure_index()
        _vectorstore = PineconeVectorStore(
            index=index,
            embedding=get_embeddings(),
            namespace=settings.pinecone_namespace,
        )
    return _vectorstore

# This function returns the retriever object. It uses the vector store object and sets the search parameters with the top_k value from the settings.
def get_retriever():
    return get_vectorstore().as_retriever(search_kwargs={"k": settings.top_k})

# This function adds the given chunks of documents to the vector store. It uses the vector store object and calls the add_documents method with the chunks.
def add_documents(chunks):
    store = get_vectorstore()
    return store.add_documents(chunks)