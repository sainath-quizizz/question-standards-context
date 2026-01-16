from typing import Dict, List, Optional

from pinecone import Pinecone, ServerlessSpec


class PineconeStore:
    def __init__(
        self,
        api_key: str,
        index_name: str,
        cloud: str,
        region: str,
        metric: str = "cosine",
        namespace: Optional[str] = None,
    ) -> None:
        self.index_name = index_name
        self.metric = metric
        self.namespace = namespace
        self.pc = Pinecone(api_key=api_key)
        self.cloud = cloud
        self.region = region

    def ensure_index(self, dimension: int) -> None:
        existing = self.pc.list_indexes().names()
        if self.index_name not in existing:
            self.pc.create_index(
                name=self.index_name,
                dimension=dimension,
                metric=self.metric,
                spec=ServerlessSpec(cloud=self.cloud, region=self.region),
            )

    def upsert_vectors(self, vectors: List[Dict]) -> None:
        index = self.pc.Index(self.index_name)
        index.upsert(vectors=vectors, namespace=self.namespace)
