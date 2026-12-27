# THIS FILE IS SPECIALLY CREATED TO "DEFINE THE CONFIGURATION SETTINGS FOR THE APPLICATION".


from pydantic_settings import BaseSettings, SettingsConfigDict   # This is used to define the settings for the application. It allows us to define environment variables and default values for our application settings.
from functools import lru_cache     # This is used to cache the settings object so that it is not recreated on every request.
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]


# This class defines the settings for the application. It inherits from BaseSettings, 
# which allows us to define environment variables and default values for our application settings.
class Settings(BaseSettings):
    app_name: str = "Enterprise HR Policy Agentic RAG Copilot"
    app_env: str = "development"
    groq_api_key: str = ""
    tavily_api_key: str = ""
    pinecone_api_key: str = ""
    google_api_key: str = ""
    pinecone_index_name: str = "fde-hr-policy-rag"
    pinecone_namespace: str = "company-hr-kb"
    embedding_model: str = "gemini-embedding-001"
    groq_model: str = "openai/gpt-oss-120b"
    top_k: int = 4
    max_retries: int = 1
    admin_api_key: str = "change-me-in-production"
    audit_db_path: str = str(BASE_DIR / "data" / "audit.db")
    upload_dir: str = str(BASE_DIR / "uploads")
    sample_kb_dir: str = str(BASE_DIR / "data" / "sample_kb")
    model_config = SettingsConfigDict(env_file=str(BASE_DIR / ".env"), extra="ignore")



# This function returns the settings object. It is decorated with lru_cache, which caches the settings object so that it is not recreated on every request.
@lru_cache
def get_settings() -> Settings:
    return Settings()