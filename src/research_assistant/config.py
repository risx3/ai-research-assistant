from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    embedding_model: str = "nomic-embed-text"

    chroma_persist_dir: str = "./data/chroma"
    max_retrieval_docs: int = 5
    chunk_size: int = 512
    chunk_overlap: int = 64

    web_search_max_results: int = 5
    web_search_enabled: bool = True


config = Config()
