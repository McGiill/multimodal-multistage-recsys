# Optional local ONNX image. The existing torch/default image is unchanged.
# ONNX Runtime 1.32 requires Python >= 3.11.
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
COPY requirements/ requirements/
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -c requirements/constraints.txt -r requirements/api.txt
RUN pip install --no-cache-dir -r requirements/onnx.txt
COPY src/ src/
COPY configs/ configs/
ENV REC_INFERENCE_BACKEND=onnx
EXPOSE 8000
CMD ["uvicorn", "src.serving.main:app", "--host", "0.0.0.0", "--port", "8000"]
