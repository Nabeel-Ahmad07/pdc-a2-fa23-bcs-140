FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /srv

# CPU-only PyTorch keeps the image small (~1 GB instead of ~6 GB with CUDA)
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 torchvision==0.20.1 \
 && pip install fastapi==0.115.6 "uvicorn[standard]==0.32.1" python-multipart==0.0.20 pillow==11.0.0 "numpy<2.2"

COPY app/ app/
# model.pt + metrics.json come from `kaggle kernels output` (Jenkins puts them in model/)
COPY model/model.pt model/metrics.json model/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
