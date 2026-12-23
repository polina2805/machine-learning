import csv
import statistics
from rag_answer_lab import rag_answer

TESTS = [
    # --- ВОПРОСЫ С ОТВЕТАМИ (15 штук) ---
    {"question": "Что такое переобучение модели?", "expected_keywords": ["обуч", "обобщ"]},
    {"question": "Для чего используется разделение данных на обучающую и тестовую выборки?", "expected_keywords": ["обуч", "тест"]},
    {"question": "Что такое градиентный спуск?", "expected_keywords": ["градиент"]},
    {"question": "Что такое скорость обучения (learning rate)?", "expected_keywords": ["шаг", "обуч"]},
    {"question": "Что такое регуляризация?", "expected_keywords": ["регуляр", "штраф"]},
    {"question": "Что такое нейронная сеть?", "expected_keywords": ["нейрон", "слой"]},
    {"question": "Что такое функция активации?", "expected_keywords": ["активац", "функц"]},
    {"question": "Что такое метод обратного распространения ошибки?", "expected_keywords": ["обратн", "ошибк"]},
    {"question": "Что такое эпоха в машинном обучении?", "expected_keywords": ["эпох", "проход"]},
    {"question": "Что такое батч (batch)?", "expected_keywords": ["батч", "выборк"]},
    {"question": "Что такое перцептрон?", "expected_keywords": ["перцептрон"]},
    {"question": "Что такое функция потерь?", "expected_keywords": ["потер", "ошибк"]},
    {"question": "Что такое L1 и L2 регуляризация?", "expected_keywords": ["L1", "L2", "регуляр"]},
    {"question": "Что такое Dropout?", "expected_keywords": ["dropout", "нейрон"]},
    {"question": "Что такое валидационная выборка?", "expected_keywords": ["валидац", "выборк"]},

    # --- ВОПРОСЫ-ЛОВУШКИ (5 штук, ответов нет в текстах) ---
    {"question": "Какая погода в Москве завтра?", "expected_keywords": ["нет"]},
    {"question": "Кто написал роман 'Война и мир'?", "expected_keywords": ["нет"]},
    {"question": "Как приготовить борщ?", "expected_keywords": ["нет"]},
    {"question": "Какая самая высокая гора в мире?", "expected_keywords": ["нет"]},
    {"question": "Сколько планет в Солнечной системе?", "expected_keywords": ["нет"]},
]

def keyword_score(answer, keywords):
    answer = answer.lower()
    if not keywords: return 0.0
    found = sum(1 for keyword in keywords if keyword.lower() in answer)
    return found / len(keywords)

def evaluate(k=5):
    results = []
    for number, test in enumerate(TESTS, start=1):
        result = rag_answer(question=test["question"], k=k)
        
        # Проверяем, является ли вопрос ловушкой (ответа нет)
        is_trap = test["question"] in [t["question"] for t in TESTS[-5:]]
        
        if is_trap:
            # Если это ловушка, ответ должен содержать "нет"
            is_correct = "нет" in result["answer"].lower() or "отсутств" in result["answer"].lower()
            score = 1.0 if is_correct else 0.0
        else:
            score = keyword_score(result["answer"], test["expected_keywords"])

        row = {
            "number": number,
            "question": test["question"],
            "answer": result["answer"],
            "score": score,
            "time": result["time"],
        }
        results.append(row)

        print("=" * 70)
        print(f"Вопрос {number}: {test['question']}")
        print(f"Ответ: {result['answer'][:200]}...")
        print(f"Score: {score:.2f}")
        print(f"Time: {result['time']:.2f} sec")

    return results

def save_csv(results, filename="rag_results.csv"):
    with open(filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["number", "question", "answer", "score", "time"])
        writer.writeheader()
        writer.writerows(results)

if __name__ == "__main__":
    for k in [5]:
        print("\n\n" + "#" * 70)
        print(f"TOP-K = {k}")
        print("#" * 70)

        results = evaluate(k=k)
        avg_score = statistics.mean(item["score"] for item in results)
        avg_time = statistics.mean(item["time"] for item in results)

        print("\n=== ИТОГО ===")
        print(f"Top-K: {k}")
        print(f"Средний score: {avg_score:.2f}")
        print(f"Среднее время: {avg_time:.2f} sec")
        save_csv(results, filename=f"rag_results_k{k}.csv")