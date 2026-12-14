FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app app
COPY src src
COPY models models
COPY data/monitoring_trips.csv.gz data/
COPY data/labelled_trips.csv.gz data/
RUN test -s models/model_classification.joblib && test -s models/model_regression.joblib \
    && groupadd --system taxi && useradd --system --gid taxi --no-create-home taxi \
    && mkdir /app/var && chown taxi:taxi /app/var

USER taxi
EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
