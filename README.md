# Машинное обучение

В проекте собраны лабораторная работа по RAG, тексты для индексации, результаты экспериментов и приложение Streamlit. Для запуска интерфейса используйте `streamlit run app.py`. Файл requirements.txt содержит зависимости лабораторной работы. Для интерфейса дополнительно нужны Streamlit, OpenCV, NumPy, Pillow, openai-whisper, audio-recorder-streamlit и ultralytics.

Для подключения к PostgreSQL задайте пароль соответствующего пользователя в переменной окружения `PGPASSWORD` или используйте `.pgpass`. Проверьте DB_CONFIG в каждом скрипте. Приложение и индексация используют postgres, а rag_answer_lab.py использует raguser. Порт по умолчанию в скриптах — 5433. При повторном запуске init_rag.sql таблица documents удаляется вместе с данными.

Для режима аватара нужен [Wav2Lip](https://github.com/Rudrabha/Wav2Lip) в каталоге Wav2Lip (версия bac9a81), окружение wav2lip-venv и веса wav2lip_gan.pth и s3fd.pth. Поместите _face_box.py в Wav2Lip и примените локальные изменения командой `git -C Wav2Lip apply ../wav2lip-audio.patch`. Веса моделей и виртуальные окружения в репозиторий не включены.

## Лабораторная работа: оценка качества RAG

## 1. Подготовка PostgreSQL + pgvector

Создайте БД:

    CREATE DATABASE ragdb;
    CREATE USER raguser;
    \password raguser
    GRANT ALL PRIVILEGES ON DATABASE ragdb TO raguser;

Затем выполните:

    psql -U raguser -d ragdb -f init_rag.sql

Важно: расширение pgvector должно быть установлено.

## 2. Ollama

Проверить:

    curl http://localhost:11434/api/tags

Загрузить embedding-модель:

    docker exec -it ollama ollama pull nomic-embed-text

Загрузить LLM, указанную в rag_answer_lab.py.

Например, если используется другая модель:

    CHAT_MODEL = "qwen3:8b"

## 3. Установка Python-библиотек

    pip install -r requirements.txt

## 4. Индексация документа

Создайте текстовый файл lecture.txt.

Запуск:

    python create_rag_lab.py lecture.txt 800 200

Для экспериментов:

    python create_rag_lab.py lecture.txt 400 50
    python create_rag_lab.py lecture.txt 800 200
    python create_rag_lab.py lecture.txt 1200 200

После смены параметров документ индексируется заново.

## 5. Один вопрос к RAG

    python rag_answer_lab.py

Введите вопрос и значение Top-K.

## 6. Автоматическая проверка

Отредактируйте TESTS в evaluate_rag.py и добавьте
минимум 15 вопросов.

Запуск:

    python evaluate_rag.py

Скрипт автоматически проверит:

    Top-K = 1
    Top-K = 3
    Top-K = 5
    Top-K = 10

И сохранит CSV-файлы с результатами.

## Что студент должен исследовать

1. chunk_size = 400, 800, 1200
2. overlap = 50, 100, 200
3. Top-K = 1, 3, 5, 10
4. Среднее время ответа
5. Качество ответов
6. Влияние параметров на качество RAG

## Что сдавать

- исходный код;
- скриншот работающего Ollama/Open WebUI;
- не менее 15 тестовых вопросов;
- CSV с результатами;
- таблицу сравнения экспериментов;
- краткий вывод о лучшей конфигурации.
