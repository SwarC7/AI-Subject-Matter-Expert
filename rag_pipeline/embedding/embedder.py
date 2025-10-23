from typing import Optional
from langchain_community.embeddings import HuggingFaceEmbeddings

def get_embedder(model_name: str) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=model_name,
        multi_process=False,
        encode_kwargs={"normalize_embeddings": True},
    )
