import os
import sys
import psycopg2
import requests

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"

DB_CONFIG = dict(
    host="127.0.0.1",
    port=5433,
    dbname="ragdb",
    user="postgres",
    password=os.getenv("PGPASSWORD"),
)


def get_embedding(text: str):
    response = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={
            "model": EMBED_MODEL,
            "prompt": text,
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["embedding"]


def chunk_text(text: str, chunk_size=800, overlap=200):
    """
    Простое разбиение текста по словам.

    chunk_size — количество слов в чанке
    overlap    — количество слов, повторяющихся между соседними чанками
    """
    words = text.replace("\n", " ").split()

    if overlap >= chunk_size:
        raise ValueError("overlap должен быть меньше chunk_size")

    start = 0
    chunk_number = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])

        if chunk.strip():
            yield chunk_number, chunk
            chunk_number += 1

        if end == len(words):
            break

        start = end - overlap


def clear_document(title: str):
    with psycopg2.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM documents WHERE title = %s", (title,))


def index_document(title: str, content: str, chunk_size=800, overlap=200):
    clear_document(title)

    chunks = list(chunk_text(content, chunk_size, overlap))

    with psycopg2.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            for chunk_number, chunk in chunks:
                embedding = get_embedding(chunk)
                embedding_str = "[" + ",".join(map(str, embedding)) + "]"

                cur.execute(
                    """
                    INSERT INTO documents
                        (title, content, chunk_number, embedding)
                    VALUES (%s, %s, %s, %s::vector)
                    """,
                    (title, chunk, chunk_number, embedding_str),
                )

    print(f"Документ: {title}")
    print(f"Количество чанков: {len(chunks)}")
    print(f"chunk_size={chunk_size}, overlap={overlap}")


def read_text_file(filename: str):
    with open(filename, "r", encoding="utf-8") as f:
        return f.read()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(
            "Использование:\n"
            "python create_rag_lab.py document.txt [chunk_size] [overlap]\n\n"
            "Пример:\n"
            "python create_rag_lab.py lecture.txt 800 200"
        )
        sys.exit(1)

    filename = sys.argv[1]
    chunk_size = int(sys.argv[2]) if len(sys.argv) > 2 else 800
    overlap = int(sys.argv[3]) if len(sys.argv) > 3 else 200

    if not os.path.exists(filename):
        raise FileNotFoundError(filename)

    text = read_text_file(filename)
    index_document(
        title=os.path.basename(filename),
        content=text,
        chunk_size=chunk_size,
        overlap=overlap,
    )
