# RAG API — FastAPI + ChromaDB + Claude

A production-ready Retrieval-Augmented Generation (RAG) API built with FastAPI, ChromaDB, and Anthropic's Claude.

Upload any text document and ask questions about it — Claude answers using only your document as context.

## How It Works

```
User uploads .txt file
        ↓
Text gets chunked into 500-char overlapping pieces
        ↓
Chunks stored in ChromaDB (vector database)
        ↓
User asks a question
        ↓
ChromaDB finds the most relevant chunks (semantic search)
        ↓
Relevant chunks + question sent to Claude
        ↓
Claude answers based only on the document
```

## Tech Stack

- **FastAPI** — REST API framework
- **ChromaDB** — Vector database for semantic search
- **Anthropic Claude** — LLM for answer generation
- **Python** — Core language

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/Nuthana-HS/rag-api.git
cd rag-api
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Set your API key
```bash
# Windows
set ANTHROPIC_API_KEY=your_key_here

# Mac/Linux
export ANTHROPIC_API_KEY=your_key_here
```

### 4. Run the server
```bash
uvicorn main:app --reload
```

### 5. Open Swagger UI
Visit: http://localhost:8000/docs

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Health check |
| POST | `/upload` | Upload a `.txt` document |
| POST | `/ask` | Ask a question about uploaded docs |
| DELETE | `/reset` | Clear all stored documents |

## Example Usage

### Upload a document
```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@sample_document.txt"
```

### Ask a question
```bash
curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is overfitting in machine learning?"}'
```

### Response
```json
{
  "question": "What is overfitting in machine learning?",
  "answer": "Overfitting occurs when a model learns the training data too well, including noise, and performs poorly on new data.",
  "sources": ["sample_document.txt"],
  "chunks_used": 3
}
```

## Project Structure

```
rag-api/
├── main.py              # FastAPI app — all routes and RAG logic
├── requirements.txt     # Python dependencies
├── sample_document.txt  # Test document about Machine Learning
└── README.md
```

## Key Concepts Demonstrated

- **RAG Pipeline** — retrieval + generation pattern
- **Text Chunking** — splitting docs with overlap for better context
- **Vector Search** — ChromaDB semantic similarity search
- **LLM Integration** — Claude API for grounded answer generation
- **REST API Design** — clean FastAPI endpoints with Pydantic validation

## Author

**Nuthana H S** — [GitHub](https://github.com/Nuthana-HS) | [LinkedIn](https://linkedin.com/in/nuthana-h-s-ab7972253)
