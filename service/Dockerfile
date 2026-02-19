# Используем легкий образ python
FROM python:3.11-slim

# Устанавливаем системные библиотеки для OpenCV (иначе cv2 упадет)
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Рабочая директория
WORKDIR /app

# Копируем requirements и устанавливаем зависимости
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем код сервиса и модель
COPY app/ ./app/
COPY models/ ./models/

# Открываем порт 8000
EXPOSE 8000

# Запускаем сервис через uvicorn
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]