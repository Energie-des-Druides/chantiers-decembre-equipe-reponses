FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py fiches.py texte.py ./
ENV PORT=8000
# modèles et fiches sont montés en lecture seule par lancer_service.sh
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
