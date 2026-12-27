# TEST CONFIG.PY FILE:-
from app.core.config import get_settings

settings = get_settings()

print(f"APP NAME: {settings.app_name}")
print(f"groq_api_key: {settings.groq_api_key}")
print(f"google_api_key: {settings.google_api_key}")

# TEST INGESTION.PY FIILE:-
from app.services.ingestion import load_file, chunk_documents
from pathlib import Path

docs = load_file(Path("data/sample_kb/company_hr_handbook.md"))
chunked_docs = chunk_documents(docs)

print(len(chunked_docs))
