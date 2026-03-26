import os
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings


embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def get_qdrant_client():
    """Initializes and returns a Qdrant client."""
    qdrant_url = os.environ.get("QDRANT_URL").strip()
    qdrant_api_key = os.environ.get("QDRANT_API_KEY").strip()
    
    if qdrant_url and qdrant_api_key:
        return QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    else:
        # Use local persistent storage in the project directory
        return QdrantClient(path="./qdrant_storage")


from qdrant_client.models import Distance, VectorParams

def get_vector_store(collection_name="rag"):
    """Returns an instance of the Qdrant vector store."""
    client = get_qdrant_client()
    
    # Ensure collection exists
    if not client.collection_exists(collection_name):
        print(f"Collection '{collection_name}' not found. Creating it...")
        # all-MiniLM-L6-v2 outputs 384 dimensions
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )
    
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )
    return vector_store

def add_documents_to_store(docs, collection_name="rag"):
    """Adds a list of document chunks to the Qdrant vector store."""
    if not docs:
        print("No documents to add.")
        return
        
    vector_store = get_vector_store(collection_name)
    vector_store.add_documents(docs)
    print(f"Successfully added {len(docs)} document chunks to Qdrant collection '{collection_name}'.")

def get_indexed_files(collection_name="rag"):
    """Returns a set of filenames (source_file) that are already indexed in Qdrant."""
    client = get_qdrant_client()
    if not client.collection_exists(collection_name):
        return set()
    
    indexed_files = set()
    offset = None
    try:
        while True:
            records, next_page_offset = client.scroll(
                collection_name=collection_name,
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )
            for record in records:
                if record.payload:
                    source = record.payload.get("metadata", {}).get("source_file") or record.payload.get("source_file")
                    if source:
                        indexed_files.add(source)
            if next_page_offset is None:
                break
            offset = next_page_offset
    except Exception as e:
        print(f"Error checking indexed files: {e}")
        
    return indexed_files
