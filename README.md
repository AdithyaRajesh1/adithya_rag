# Adithya RAG

RAG system for querying Monopoly game rules from PDF instructions.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Create a `.env` file with your OpenAI API key:
```
OPENAI_API_KEY=your_api_key_here
```

3. Place PDF files in the `input/` directory.

## Usage

### Query from command line:
```bash
python rag.py "How much do you get after passing go?"
```

### Query from Python:
```python
from rag import query_monopoly

answer = query_monopoly("What happens when you roll three doubles?")
print(answer)
```

## Running Tests

```bash
# Run all tests
pytest test_rag.py -v

# Run specific test
pytest test_rag.py::test_three_doubles_llm -v -s
```

## Files

- `rag.py` - Main RAG system with query function
- `test_rag.py` - Pytest tests with LLM-based evaluation
- `input/` - PDF files to process
- `output/` - Converted markdown files (auto-generated)
- `chroma_db/` - Vector database (auto-generated)

