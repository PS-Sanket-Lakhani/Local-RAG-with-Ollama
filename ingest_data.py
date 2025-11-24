"""
Processes scraped data, chunks it, and ingests it into a Chroma vector store.
"""

import os
import json
import shutil
from uuid import uuid4
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

def get_embeddings_model():
    """
    Initializes and returns the OpenAI embeddings model.
    """
    return OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

def initialize_vector_store(embeddings):
    """
    Initializes the Chroma vector store. Deletes existing DB if it exists.
    """
    db_location = os.getenv("DATABASE_LOCATION")
    
    if os.path.exists(db_location):
        shutil.rmtree(db_location)
        print(f"Cleared existing database at {db_location}")

    return Chroma(
        collection_name=os.getenv("COLLECTION_NAME"),
        embedding_function=embeddings,
        persist_directory=db_location, 
    )

def get_text_splitter():
    """
    Returns a configured RecursiveCharacterTextSplitter.
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        is_separator_regex=False,
    )

def process_json_lines(file_path):
    """
    Process each JSON line from the given file and extract relevant information.
    """
    extracted = []
    try:
        with open(file_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    extracted.append(obj)
                except json.JSONDecodeError as e:
                    print(f"Error decoding JSON line: {e}")
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return []
        
    return extracted

def main():
    dataset_storage_folder = os.getenv("DATASET_STORAGE_FOLDER", "datasets/")
    data_file_path = os.path.join(dataset_storage_folder, "data.txt")

    print("Initializing embeddings and vector store...")
    embeddings = get_embeddings_model()
    vector_store = initialize_vector_store(embeddings)
    text_splitter = get_text_splitter()

    print(f"Processing data from {data_file_path}...")
    file_content = process_json_lines(data_file_path)

    if not file_content:
        print("No data found to process.")
        return

    print(f"Found {len(file_content)} items. Starting ingestion...")

    for i, line in enumerate(file_content):
        url = line.get('url', 'unknown')
        raw_text = line.get('raw_text', '')
        title = line.get('title', 'No Title')
        
        print(f"Processing [{i+1}/{len(file_content)}]: {url}")

        if not raw_text:
            print(f"Skipping {url} due to empty content.")
            continue

        texts = text_splitter.create_documents(
            [raw_text],
            metadatas=[{"source": url, "title": title}]
        )

        uuids = [str(uuid4()) for _ in range(len(texts))]
        vector_store.add_documents(documents=texts, ids=uuids)

    print("Ingestion complete.")

if __name__ == "__main__":
    main()