# create_knowledge_base.py

import pandas as pd
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DataFrameLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

def create_and_store_embeddings():
    """
    Loads hotel reviews, chunks them, creates embeddings, and stores them in ChromaDB.
    """
    # --- 1. Load the Data ---
    reviews_csv_path = "data/sampled_hotel_reviews.csv"
    print(f"Loading hotel reviews from '{reviews_csv_path}'...")
    
    # Load the dataframe and prepare it for LangChain
    df = pd.read_csv(reviews_csv_path)
    # The 'document' column contains the text we want to embed
    loader = DataFrameLoader(df, page_content_column="document")
    documents = loader.load()

    # --- 2. Chunk the Documents ---
    print("Splitting documents into smaller chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,  # The size of each chunk in characters
        chunk_overlap=50   # The number of characters to overlap between chunks
    )
    docs = text_splitter.split_documents(documents)
    print(f"Created {len(docs)} text chunks.")

    # --- 3. Create Embeddings ---
    # We will use the 'all-MiniLM-L6-v2' model for embedding
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    print(f"Loading embedding model '{model_name}'...")
    # Initialize the embedding model from Hugging Face
    embeddings = HuggingFaceEmbeddings(model_name=model_name)

    # --- 4. Store in ChromaDB ---
    persist_directory = 'chroma_db'
    print(f"Creating and persisting vector store to '{persist_directory}'...")
    
    # Create the Chroma vector store with the documents and embeddings
    vectordb = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    print("Vector store created successfully.")
    
    # Persist the database to disk
    vectordb.persist()
    print("Knowledge base has been saved to disk.")

if __name__ == "__main__":
    create_and_store_embeddings()