FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir fastapi==0.168.4 uvicorn==0.58.0 pydantic==2.14.4 scikit-learn==1.10.0
COPY app ./app
COPY data ./data
COPY scripts ./scripts
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
