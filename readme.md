# Advanced OpenAI RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot using OpenAI, ChromaDB, and LangChain. This project features an intelligent agent with RAG capabilities, calculator tools, and time awareness.

## Features

- **Cost-Effective Models**: Uses GPT-3.5 Turbo and text-embedding-3-small
- **RAG (Retrieval-Augmented Generation)**: Query your own documents
- **Advanced Tools**: Calculator and time awareness
- **Modern UI**: Built with Streamlit

## Prerequisites

- Python 3.11+
- OpenAI API key
- BrightData account (optional, for scraping new data)

## Installation

1.  **Create a virtual environment:**

    ```bash
    python -m venv venv
    ```

2.  **Activate the virtual environment:**

    -   Windows:
        ```bash
        venv\Scripts\Activate
        ```
    -   Mac/Linux:
        ```bash
        source venv/bin/activate
        ```

3.  **Install dependencies:**

    ```bash
    pip install -r requirements.txt
    ```

4.  **Configuration:**

    -   Rename `.env.example` to `.env`.
    -   Add your OpenAI API key: `OPENAI_API_KEY=your_key_here`
    -   (Optional) Add BrightData API key if you want to scrape new data.

## Usage

### 1. Scrape Data (Optional)

If you want to scrape new data based on keywords defined in `keywords.xlsx`:

```bash
python scrape_data.py
```

### 2. Ingest Data

Chunk the scraped data, create embeddings, and store them in the local Chroma vector database:

```bash
python ingest_data.py
```

### 3. Run Chatbot

Launch the Streamlit chatbot interface:

```bash
python -m streamlit run chatbot.py
```

Or simply:

```bash
streamlit run chatbot.py
```

## Project Structure

- `scrape_data.py` - Web scraping script using BrightData
- `ingest_data.py` - Data processing and embedding creation
- `chatbot.py` - Streamlit chatbot application
- `keywords.xlsx` - Keywords for web scraping
- `datasets/` - Scraped data storage
- `chroma_db/` - Vector database storage

## Models Used

- **Chat Model**: GPT-3.5 Turbo (cost-effective, fast responses)
- **Embeddings**: text-embedding-3-small (cost-effective, high quality)

## Resources

- [LangChain Documentation](https://python.langchain.com/docs/get_started/introduction)
- [OpenAI API](https://platform.openai.com/docs/introduction)
- [ChromaDB](https://docs.trychroma.com/)
- [Streamlit](https://docs.streamlit.io/)
