ARG BASE_IMAGE=rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir \
        "pandas>=2.3" \
        "matplotlib>=3.11" \
        "tqdm>=4.67" \
        "onnx>=1.23" \
        "onnxruntime>=1.32" \
        "gdown>=6.5" \
        "pytest>=8.4" \
        "jupyterlab>=4.4" \
        "nbconvert>=7.16" \
        "ipykernel>=6.30"

COPY . /app

EXPOSE 8888

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--ServerApp.token=", "--ServerApp.password=", "--ServerApp.root_dir=/app"]
