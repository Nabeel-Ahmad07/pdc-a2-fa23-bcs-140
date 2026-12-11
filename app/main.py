"""Food-101 classifier service.

GET  /accuracy -> values from metrics.json (written by the Kaggle training run)
POST /predict  -> multipart field "image" -> {"label": ..., "confidence": ...}
"""
import io
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent.parent / "model"))
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", 2)))

METRICS = json.loads((MODEL_DIR / "metrics.json").read_text())
ACCURACY_FIELDS = ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")

_ck = torch.load(MODEL_DIR / "model.pt", map_location="cpu")
CLASSES = _ck["classes"]
SIZE = _ck.get("img_size", 192)
MEAN = torch.tensor(_ck.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1)
STD = torch.tensor(_ck.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1)
MODEL = torchvision.models.resnet50(weights=None)
MODEL.fc = nn.Linear(MODEL.fc.in_features, len(CLASSES))
MODEL.load_state_dict(_ck["state_dict"])
MODEL.eval()
del _ck

app = FastAPI(title="Food-101 classifier (FA23-BCS-140)")


def load_image(fileobj, size):
    """Identical to load_image() in kaggle/train.py (used to build the test cache)."""
    im = Image.open(fileobj)
    im.draft("RGB", (size, size))
    im = im.convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    im = im.resize((nw, nh), Image.BILINEAR)
    l, t = (nw - size) // 2, (nh - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)), dtype=np.uint8)


@app.get("/accuracy")
def accuracy():
    return {k: METRICS[k] for k in ACCURACY_FIELDS}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    data = await image.read()
    try:
        arr = load_image(io.BytesIO(data), SIZE)
    except Exception:
        raise HTTPException(status_code=400, detail="could not read image")
    x = torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0).float()
    x = (x / 255.0 - MEAN) / STD
    with torch.inference_mode():
        p = torch.softmax(MODEL(x), dim=1)[0]
    conf, idx = p.max(0)
    return {"label": CLASSES[idx.item()], "confidence": round(conf.item(), 4)}


@app.get("/health")
def health():
    return {"status": "ok", "model_version": METRICS.get("model_version")}
