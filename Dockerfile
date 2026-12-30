# Dockerfile - cap-7 container packaging for the capstone predict service.
# Base image pinned to python:3.12-slim (ac4 arm BASE_IMAGE).
# The dependency layer stays cacheable: requirements.txt is copied and
# installed before the application code. The image carries the service and
# the model payload only - never the raw dataset (the service receives
# history through the API; .dockerignore keeps it out of the build context).
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
# lightgbm (pinned by cap-1) dlopens its bundled shared library, which
# links libgomp.so.1 (OpenMP runtime); python:3.12-slim does not ship it,
# so the runtime library layer is installed here (kept after the cached
# dependency layer so pip rebuilds stay cheap).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY src/ ./src/
COPY models/ ./models/
COPY predict.py ./
EXPOSE 8000
CMD ["uvicorn", "predict:app", "--host", "0.0.0.0", "--port", "8000"]
