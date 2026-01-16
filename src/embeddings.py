from typing import Iterable, List
import os


class VoyageEmbedder:
    """Wrapper for Voyage AI embeddings (recommended by Anthropic)."""

    def __init__(self, api_key: str, model: str = "voyage-3") -> None:
        try:
            import voyageai
        except ImportError:
            raise ImportError(
                "voyageai package not installed. Run: pip install voyageai"
            )
        self.client = voyageai.Client(api_key=api_key)
        self.model = model

    def embed(self, texts: Iterable[str]) -> List[List[float]]:
        batched_texts = list(texts)
        if not batched_texts:
            return []
        response = self.client.embed(batched_texts, model=self.model)
        return response.embeddings


class OpenAIEmbedder:
    """Wrapper for OpenAI embeddings."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small") -> None:
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "openai package not installed. Run: pip install openai"
            )
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def embed(self, texts: Iterable[str]) -> List[List[float]]:
        batched_texts = list(texts)
        if not batched_texts:
            return []
        response = self.client.embeddings.create(model=self.model, input=batched_texts)
        return [item.embedding for item in response.data]


class SentenceTransformerEmbedder:
    """Local embeddings using sentence-transformers (no API key needed)."""

    def __init__(self, model: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers package not installed. Run: pip install sentence-transformers"
            )
        self.model = SentenceTransformer(model)

    def embed(self, texts: Iterable[str]) -> List[List[float]]:
        batched_texts = list(texts)
        if not batched_texts:
            return []
        embeddings = self.model.encode(batched_texts, convert_to_numpy=True)
        return embeddings.tolist()


def get_embedder(provider: str = "voyage", api_key: str = None, model: str = None):
    """Factory to create embedder based on provider."""
    provider = provider.lower()
    
    if provider == "voyage":
        if not api_key:
            api_key = os.getenv("VOYAGE_API_KEY")
        if not api_key:
            raise ValueError("VOYAGE_API_KEY required for Voyage embeddings")
        return VoyageEmbedder(api_key=api_key, model=model or "voyage-3")
    
    elif provider == "openai":
        if not api_key:
            api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY required for OpenAI embeddings")
        return OpenAIEmbedder(api_key=api_key, model=model or "text-embedding-3-small")
    
    elif provider == "local" or provider == "sentence-transformers":
        return SentenceTransformerEmbedder(model=model or "all-MiniLM-L6-v2")
    
    else:
        raise ValueError(f"Unknown embedding provider: {provider}. Use 'voyage', 'openai', or 'local'")
