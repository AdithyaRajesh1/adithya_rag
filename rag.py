import os
from dotenv import load_dotenv
from docling.document_converter import DocumentConverter
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.openai import OpenAI
import chromadb

INPUT_PDF_DIR = 'input/'
OUTPUT_MD_DIR = 'output/'
CHROMADB_DIR = 'chroma_db/'
CHROMADB_COLLECTION = 'rag_collection'

load_dotenv()

_done = None

def setup_rag_system():
    if not os.path.exists(OUTPUT_MD_DIR):
        os.makedirs(OUTPUT_MD_DIR)

    pdf_files = [f for f in os.listdir(INPUT_PDF_DIR) if f.endswith('.pdf')]
    for pdf_file in pdf_files:
        pdf_path = os.path.join(INPUT_PDF_DIR, pdf_file)
        md_path = os.path.join(OUTPUT_MD_DIR, f"{os.path.splitext(pdf_file)[0]}.md")

        if not os.path.exists(md_path):
            print(f"Converting `{pdf_file}` to Markdown ...")
            doc_converter = DocumentConverter()
            result = doc_converter.convert(source=pdf_path)
            with open(md_path, 'w', encoding='utf-8') as md_file:
                md_file.write(result.document.export_to_markdown())

    chroma_embed_model = OpenAIEmbedding(api_key=os.getenv("OPENAI_API_KEY"))
    llm_model = OpenAI(
        model="gpt-4o-mini",
        api_key=os.getenv("OPENAI_API_KEY")
    )

    documents = SimpleDirectoryReader(input_dir=OUTPUT_MD_DIR).load_data()
    
    chroma_client = chromadb.PersistentClient(path=CHROMADB_DIR)
    chroma_collection = chroma_client.get_or_create_collection(name=CHROMADB_COLLECTION)
    
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_documents(
        documents, 
        storage_context=storage_context, 
        embed_model=chroma_embed_model
    )

    query_engine = index.as_query_engine(llm=llm_model)
    
    return query_engine

def query_monopoly(query: str) -> str:

    global _done
    
    if _done is None:
        _done = setup_rag_system()
    
    result = _done.query(query)
    return str(result.response)

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python rag_module.py '<your question>'")
        print("\nExample:")
        print("  python rag_module.py 'How much do you get after passing go?'")
        sys.exit(1)
    
    query = " ".join(sys.argv[1:])
    
    print(f"Query: {query}")
    print("Processing...\n")
    
    try:
        answer = query_monopoly(query)
        print("\nAnswer:")
        print("-" * 50)
        print(answer)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

