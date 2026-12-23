import os
import time
import psycopg2
import requests

OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2:3b"  

DB_CONFIG = dict(
    host="127.0.0.1",
    port=5433,
    dbname="ragdb",
    user="raguser",      
    password=os.getenv("PGPASSWORD"),
)

def get_embedding(text: str):
    response = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()["embedding"]

def retrieve_context(question: str, k=5):
    embedding = get_embedding(question)
    embedding_str = "[" + ",".join(map(str, embedding)) + "]"

    with psycopg2.connect(**DB_CONFIG) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT title, chunk_number, content,
                       embedding <=> %s::vector AS distance
                FROM documents
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (embedding_str, embedding_str, k),
            )
            return cur.fetchall()

def build_prompt(question: str, context_rows):
    blocks = []
    for title, chunk_number, content, distance in context_rows:
        blocks.append(
            f"[Источник: {title}, chunk={chunk_number}, distance={distance:.4f}]\n"
            f"{content[:400]}..."
        )
    context = "\n\n".join(blocks)

    system = (
        "Ты RAG-ассистент. "
        "Отвечай только на основании предоставленного контекста. "
        "Если ответа в контексте нет, ответь строго: "
        "'В предоставленном контексте ответа нет.' "
        "Не придумывай факты."
    )
    user = f"Вопрос:\n{question}\n\nКонтекст:\n{context}\n"
    return system, user

def ask_ollama(system: str, user: str):
    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": CHAT_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
        },
        timeout=600, # Увеличили таймаут для CPU
    )
    response.raise_for_status()
    return response.json()["message"]["content"]

def rag_answer(question: str, k=5):
    started = time.perf_counter()
    context_rows = retrieve_context(question, k=k)
    system, user = build_prompt(question, context_rows)
    answer = ask_ollama(system, user)
    elapsed = time.perf_counter() - started

    return {
        "question": question,
        "answer": answer,
        "context": context_rows,
        "time": elapsed,
    }

if __name__ == "__main__":
    question = input("Введите вопрос: ").strip()
    k = int(input("Top-K [5]: ").strip() or "5")

    result = rag_answer(question, k)

    print("\n=== НАЙДЕННЫЕ ЧАНКИ ===")
    for title, chunk_number, content, distance in result["context"]:
        print(f"\n{title}, chunk={chunk_number}, distance={distance:.4f}")
        print(content[:500])

    print("\n=== ОТВЕТ ===")
    print(result["answer"])
    print(f"\nВремя: {result['time']:.2f} сек.")