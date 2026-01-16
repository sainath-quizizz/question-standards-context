import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

import tiktoken
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_records(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Expected the JSON file to contain a list of objects.")
    return data


def html_to_text(raw: str) -> str:
    """Strip HTML and normalize whitespace."""
    soup = BeautifulSoup(raw or "", "html.parser")
    return soup.get_text(separator=" ", strip=True)


def normalize_record(record: Dict[str, Any]) -> str:
    question = html_to_text(record.get("question", ""))
    standard = record.get("standardId") or record.get("standard") or ""
    parts = [f"Question: {question}"]
    if standard:
        parts.append(f"Standard: {standard}")
    return "\n".join(parts).strip()


def chunk_records(
    records: Iterable[Dict[str, Any]],
    chunk_size: int,
    chunk_overlap: int,
    encoding_name: str,
) -> List[str]:
    encoding = tiktoken.get_encoding(encoding_name)

    def length_function(text: str) -> int:
        return len(encoding.encode(text))

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=length_function,
    )

    chunks: List[str] = []
    for record in records:
        base_text = normalize_record(record)
        chunks.extend(splitter.split_text(base_text))
    return chunks
