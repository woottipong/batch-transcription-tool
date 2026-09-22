FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv python3-dev build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /venv
ENV PATH=/venv/bin:$PATH
WORKDIR /app
COPY requirements.txt requirements-pathumma.txt ./
# PyPI's Linux torch wheels target CUDA 13 (driver >= 580); match the base image's CUDA 12.6 instead
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu126
RUN pip install --no-cache-dir -r requirements-pathumma.txt
COPY main.py transcriber.py ./
ENTRYPOINT ["python", "main.py"]
CMD ["--input", "/data/input", "--output", "/data/output/result.csv", \
     "--model", "large-v3-turbo", "--device", "cuda", "--compute-type", "float16"]
