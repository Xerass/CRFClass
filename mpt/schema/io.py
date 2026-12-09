"""Read/write canonical documents.jsonl."""
from pathlib import Path

from .document import Document


def load_documents(path: str) -> list[Document]:
    with open(path, encoding="utf-8") as f:
        return [Document.model_validate_json(line) for line in f if line.strip()]


def write_documents(docs: list[Document], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(d.model_dump_json() + "\n")
