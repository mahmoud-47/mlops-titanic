FROM python:3.11-slim

WORKDIR /app

COPY requirement-api.txt .
RUN pip install --no-cache-dir -r requirement-api.txt

# model.pkl and metadata.json must already exist here, produced by export_model.py
# before this build runs. requirement-api.txt has no mlflow in it, the running
# app never imports mlflow or talks to the tracking server.
COPY src/ ./src/
COPY models/ ./models/

WORKDIR /app/src

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
