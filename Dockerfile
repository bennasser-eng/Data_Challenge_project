# docker build -t easyvista-benchmark .

# docker run -v ./benchmark:/app/benchmark -v ./results/results_clf:/app/results easyvista-benchmark python benchmark/run_classification_benchmark.py

# docker run -v ./benchmark:/app/benchmark -v ./results/results_reg:/app/results easyvista-benchmark

FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*


COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY benchmark/ ./benchmark/

# Les donnees ne changent pas (7 Mo) : copiees dans l'image, pas besoin de volume
COPY data/processed/cleaned_data.csv ./data/processed/cleaned_data.csv

CMD ["python", "benchmark/run_regression_benchmark.py"]
