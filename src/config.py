import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv


load_dotenv()


@dataclass
class Settings:
    # Embedding provider: 'voyage', 'openai', or 'local'
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "local")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "")
    
    # API keys for different providers
    voyage_api_key: str = os.getenv("VOYAGE_API_KEY", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    
    # Pinecone settings
    pinecone_api_key: str = os.getenv("PINECONE_API_KEY", "")
    pinecone_index_name: str = os.getenv("PINECONE_INDEX_NAME", "final-result-embeddings")
    pinecone_cloud: str = os.getenv("PINECONE_CLOUD", "aws")
    pinecone_region: str = os.getenv("PINECONE_REGION", "us-east-1")
    pinecone_metric: str = os.getenv("PINECONE_METRIC", "cosine")

    # Chunking settings
    chunk_size: int = int(os.getenv("CHUNK_SIZE", 400))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", 40))
    tiktoken_encoding: str = os.getenv("TIKTOKEN_ENCODING", "cl100k_base")

    # Processing settings
    batch_size: int = int(os.getenv("BATCH_SIZE", 32))
    dry_run: bool = os.getenv("DRY_RUN", "false").lower() == "true"
    pinecone_namespace: Optional[str] = os.getenv("PINECONE_NAMESPACE")

    def validate(self) -> None:
        provider = self.embedding_provider.lower()
        if provider == "voyage" and not self.voyage_api_key:
            raise ValueError("VOYAGE_API_KEY is required for Voyage embeddings.")
        if provider == "openai" and not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAI embeddings.")
        if not self.pinecone_api_key and not self.dry_run:
            raise ValueError("PINECONE_API_KEY is required unless DRY_RUN is true.")
