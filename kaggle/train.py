"""PDC Assignment 2 - Food-101 training / retraining script (runs as a Kaggle script kernel).

Two cases, chosen automatically:
  * First run  : no model.pt in the checkpoint dataset -> fine-tune an ImageNet-pretrained
                 ResNet-50 on ALL of train.txt for EPOCHS_FULL epochs on every visible GPU
                 (DistributedDataParallel, one process per GPU). Also times one epoch on 1 GPU.
  * Retrain    : checkpoint dataset has model.pt -> load it and train RETRAIN_EPOCHS more
                 epochs on (new batch rows + 30,000 random train.txt images).
Always evaluates top-1 accuracy on test.txt and writes /kaggle/working/model.pt + metrics.json.

Parallel design
  - Images are decoded ONCE (multiprocessing pool, all CPU cores) into a uint8 memmap cache,
    so the 4 Kaggle CPU cores are not the bottleneck while two GPUs train.
  - Augmentation (random-resized-crop + flip + normalise) runs on the GPU (roi_align).
  - DDP over NCCL; each rank trains on its own shard, gradients are all-reduced every step.
  - The test set is sharded over ranks and the correct-counts are all-reduced.
"""
import csv
import json
import os
import random
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as tmp
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision.ops import roi_align

# ----------------------------------------------------------------------------- config
CONFIG = {  # copy of config/FA23-BCS-140.json (the kernel only receives this file)
    "student_id": "FA23-BCS-140",
    "seed": 1367485007,
    "train_frac": 0.7,
    "test_frac": 0.2,
}
INPUT_ROOT = Path(os.environ.get("INPUT_ROOT", "/kaggle/input"))
OUT_DIR = Path(os.environ.get("OUT_DIR", "/kaggle/working"))
CACHE_DIR = Path(os.environ.get("CACHE_DIR", "/tmp/food_cache"))  # NOT in /kaggle/working

STORE = int(os.environ.get("STORE", 192))       # cached image size (also test / serving size)
CROP = int(os.environ.get("CROP", 176))         # training crop size
BATCH_PER_GPU = int(os.environ.get("BATCH_PER_GPU", 128))
EPOCHS_FULL = int(os.environ.get("EPOCHS_FULL", 16))
RETRAIN_EPOCHS = int(os.environ.get("RETRAIN_EPOCHS", 5))
RETRAIN_SAMPLE = int(os.environ.get("RETRAIN_SAMPLE", 30000))
LR_FULL = float(os.environ.get("LR_FULL", 0.04))      # per 256 images
LR_RETRAIN = float(os.environ.get("LR_RETRAIN", 0.004))
BENCH_1GPU = os.environ.get("BENCH_1GPU", "1") == "1"  # time one epoch on 1 GPU (first run only)
LIMIT = int(os.environ.get("LIMIT", 0))                # >0 only for local smoke tests
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ----------------------------------------------------------------------------- inputs
def find_inputs():
    """Locate Food-101, the checkpoint model.pt/metrics.json and the newest batch CSV
    anywhere under /kaggle/input (Kaggle's mount layout has changed over time)."""
    food, model_pt, prev_metrics, csvs = None, None, None, []
    for root, dirs, files in os.walk(INPUT_ROOT, followlinks=True):
        p = Path(root)
        if "images" in dirs and (p / "meta" / "classes.txt").exists() and food is None:
            food = p
            dirs.remove("images")  # don't walk 101k files
        if "model.pt" in files and model_pt is None:
            model_pt = p / "model.pt"
            if "metrics.json" in files:
                prev_metrics = p / "metrics.json"
        for f in files:
            if f.endswith(".csv"):
                fp = p / f
                try:
                    with open(fp) as fh:
                        head = fh.readline().strip().lower().replace(" ", "")
                    if head.startswith("image_id,label"):
                        csvs.append(fp)
                except OSError:
                    pass
    if food is None:
        sys.exit("Food-101 (meta/ + images/) not found under " + str(INPUT_ROOT))
    batch = None
    if csvs:
        # Jenkins uploads ONLY the new batch file in each dataset version; if several
        # are present anyway, take the one with the highest name (batch_02 > batch_01).
        batch = sorted(csvs, key=lambda x: x.name)[-1]
    return food, model_pt, prev_metrics, batch


def student_split(food_dir):
    """Exactly the same algorithm as split.py (Appendix A)."""
    seed, tr, te = CONFIG["seed"], CONFIG["train_frac"], CONFIG["test_frac"]
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip():
                per[l.strip().split("/")[0]].append(l.strip())
    train, test = [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]
        test += ids[a:b]
    return sorted(classes), train, test


# ----------------------------------------------------------------------------- cache
def load_image(path, size):
    """Decode -> RGB -> resize shorter side to `size` -> centre crop size x size.
    The web app uses the identical function, so serving matches testing."""
    im = Image.open(path)
    im.draft("RGB", (size, size))  # fast JPEG DCT down-scaling (keeps >= size)
    im = im.convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    im = im.resize((nw, nh), Image.BILINEAR)
    l, t = (nw - size) // 2, (nh - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)), dtype=np.uint8)


_W = {}


def _init_worker(mm_path, n, size):
    _W["mm"] = np.memmap(mm_path, dtype=np.uint8, mode="r+", shape=(n, size, size, 3))
    _W["size"] = size


def _fill(job):
    i, path = job
    try:
        _W["mm"][i] = load_image(path, _W["size"])
        return 0
    except Exception as e:  # broken file -> black image, logged
        print("WARN cannot read", path, e, flush=True)
        return 1


def build_cache(name, paths, size):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mm_path = CACHE_DIR / f"{name}_{size}.u8"
    n = len(paths)
    np.memmap(mm_path, dtype=np.uint8, mode="w+", shape=(n, size, size, 3)).flush()
    t = time.time()
    with Pool(os.cpu_count(), initializer=_init_worker, initargs=(str(mm_path), n, size)) as pool:
        bad = sum(pool.imap_unordered(_fill, enumerate(map(str, paths)), chunksize=64))
    log(f"cached {name}: {n} images ({bad} unreadable) in {time.time() - t:.0f}s using {os.cpu_count()} procs")
    return str(mm_path), n


# ----------------------------------------------------------------------------- model / data on GPU
def make_model(num_classes, init):
    m = torchvision.models.resnet50(weights=None)
    if init == "imagenet" and os.environ.get("NO_PRETRAIN") == "1":  # local smoke test only
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif init == "imagenet":
        sd = torch.hub.load_state_dict_from_url(
            torchvision.models.ResNet50_Weights.IMAGENET1K_V2.url, progress=False, map_location="cpu")
        m.load_state_dict(sd)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    else:  # path to our own checkpoint
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        ck = torch.load(init, map_location="cpu")
        m.load_state_dict(ck["state_dict"])
    return m


def gpu_augment(x_u8, crop, mean, std):
    """x_u8: N,H,W,3 uint8 on device -> random-resized-crop + h-flip + normalise (N,3,crop,crop)."""
    x = x_u8.permute(0, 3, 1, 2).float()
    n, _, h, w = x.shape
    dev = x.device
    area = h * w * torch.empty(n, device=dev).uniform_(0.30, 1.0)
    logr = torch.empty(n, device=dev).uniform_(np.log(3 / 4), np.log(4 / 3))
    r = torch.exp(logr)
    cw = torch.sqrt(area * r).clamp(8, w)
    ch = torch.sqrt(area / r).clamp(8, h)
    x0 = torch.rand(n, device=dev) * (w - cw)
    y0 = torch.rand(n, device=dev) * (h - ch)
    boxes = torch.stack([torch.arange(n, device=dev, dtype=x.dtype), x0, y0, x0 + cw, y0 + ch], 1)
    out = roi_align(x, boxes, output_size=(crop, crop), spatial_scale=1.0, sampling_ratio=2, aligned=True)
    flip = torch.rand(n, device=dev) < 0.5
    out = torch.where(flip[:, None, None, None], out.flip(3), out)
    out = (out / 255.0 - mean) / std
    return out.contiguous(memory_format=torch.channels_last)


def to_input(x_u8, mean, std):
    x = x_u8.permute(0, 3, 1, 2).float()
    return ((x / 255.0 - mean) / std).contiguous(memory_format=torch.channels_last)


def batches(mm, idx, bs):
    """Yield uint8 numpy batches (indices sorted inside each batch for read locality)."""
    for s in range(0, len(idx), bs):
        b = np.sort(idx[s:s + bs])
        yield b, mm[b]


class Prefetch:
    """Read the next batch from the memmap in a background thread."""

    def __init__(self, it, pin):
        import queue, threading
        self.q = queue.Queue(maxsize=3)
        self.pin = pin

        def run():
            for b, arr in it:
                t = torch.from_numpy(np.ascontiguousarray(arr))
                self.q.put((b, t.pin_memory() if pin else t))
            self.q.put(None)

        threading.Thread(target=run, daemon=True).start()

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            yield item


# ----------------------------------------------------------------------------- DDP worker
def worker(rank, world, job):
    use_cuda = torch.cuda.is_available()
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(job["port"]))
    dist.init_process_group("nccl" if use_cuda else "gloo", rank=rank, world_size=world)
    if use_cuda:
        torch.cuda.set_device(rank)
        dev = torch.device("cuda", rank)
        torch.backends.cudnn.benchmark = True
    else:
        dev = torch.device("cpu")
    if rank == 0:
        log(f"[{job['tag']}] DDP world_size={world} device={dev} "
            f"torch.cuda.device_count()={torch.cuda.device_count()}")

    torch.manual_seed(job["seed"] + rank)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)

    model = make_model(job["num_classes"], job["init"]).to(dev).to(memory_format=torch.channels_last)
    ddp = nn.parallel.DistributedDataParallel(model, device_ids=[rank] if use_cuda else None)

    tr_mm = np.memmap(job["train_mm"], dtype=np.uint8, mode="r", shape=(job["n_train"], STORE, STORE, 3))
    tr_y = torch.tensor(job["train_y"], dtype=torch.long)
    n = job["n_train"]
    global_bs = BATCH_PER_GPU * world
    steps_per_epoch = n // global_bs
    epochs = job["epochs"]
    total_steps = max(1, steps_per_epoch * epochs)
    warm = job["warmup_steps"]
    lr = job["lr"] * global_bs / 256
    decay, no_decay = [], []
    for p_name, p in ddp.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.SGD([{"params": decay, "weight_decay": 5e-5}, {"params": no_decay, "weight_decay": 0}],
                          lr=lr, momentum=0.9, nesterov=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total_steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)

    epoch_times = []
    for ep in range(epochs):
        ddp.train()
        g = np.random.default_rng(job["seed"] * 100 + ep)        # same permutation on every rank
        perm = g.permutation(n)[: steps_per_epoch * global_bs]
        shard = perm[rank::world]                                  # this rank's part
        if use_cuda:
            torch.cuda.synchronize()
        dist.barrier()
        t0 = time.time()
        tot_loss, seen = 0.0, 0
        for b, xb in Prefetch(batches(tr_mm, shard, BATCH_PER_GPU), use_cuda):
            xb = xb.to(dev, non_blocking=True)
            yb = tr_y[b].to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_cuda):
                out = ddp(gpu_augment(xb, CROP, mean, std))
                loss = crit(out, yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot_loss += loss.item() * len(b)
            seen += len(b)
        if use_cuda:
            torch.cuda.synchronize()
        dist.barrier()
        et = time.time() - t0
        epoch_times.append(et)
        if rank == 0:
            log(f"[{job['tag']}] epoch {ep + 1}/{epochs}  loss={tot_loss / max(1, seen):.4f}  "
                f"time={et:.1f}s  ({seen * world / et:.0f} img/s total)  lr={sched.get_last_lr()[0]:.5f}")

    acc = None
    if job["evaluate"]:
        ddp.eval()
        te_mm = np.memmap(job["test_mm"], dtype=np.uint8, mode="r", shape=(job["n_test"], STORE, STORE, 3))
        te_y = torch.tensor(job["test_y"], dtype=torch.long)
        idx = np.arange(job["n_test"])[rank::world]
        correct = torch.zeros(2, device=dev)
        t0 = time.time()
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_cuda):
            for b, xb in Prefetch(batches(te_mm, idx, BATCH_PER_GPU * 2), use_cuda):
                pred = model(to_input(xb.to(dev, non_blocking=True), mean, std)).argmax(1)
                correct[0] += (pred.cpu() == te_y[b]).sum().item()
                correct[1] += len(b)
        dist.all_reduce(correct)
        acc = (correct[0] / correct[1]).item()
        if rank == 0:
            log(f"[{job['tag']}] TEST top-1 accuracy = {acc:.4f} on {int(correct[1].item())} images "
                f"({time.time() - t0:.0f}s)")

    if rank == 0:
        if job["save"]:
            torch.save({"arch": "resnet50", "classes": job["classes"], "img_size": STORE,
                        "mean": MEAN, "std": STD, "state_dict": model.state_dict()}, job["save"])
        with open(job["result"], "w") as f:
            json.dump({"accuracy": acc, "epoch_times": epoch_times}, f)
    dist.barrier()
    dist.destroy_process_group()


def gpu_count():
    """Count GPUs without initialising CUDA in the parent (we fork workers later)."""
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
        return sum(1 for l in out.splitlines() if l.startswith("GPU "))
    except Exception:
        return 0


def run_ddp(world, job):
    job = dict(job)
    job["port"] = random.randint(20000, 40000)
    job["result"] = str(CACHE_DIR / f"result_{job['tag']}.json")
    # fork: works both when Kaggle runs this as a script and as a notebook cell
    tmp.start_processes(worker, args=(world, job), nprocs=world, join=True, start_method="fork")
    return json.load(open(job["result"]))


# ----------------------------------------------------------------------------- main
def main():
    T0 = time.time()
    n_gpu = gpu_count()
    log(f"GPUs visible (nvidia-smi): {n_gpu}")
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout if n_gpu else "no GPU", flush=True)
    world = max(1, n_gpu) if n_gpu else int(os.environ.get("CPU_WORLD", 2))

    food, model_pt, prev_metrics_p, batch_csv = find_inputs()
    log(f"food-101: {food}\ncheckpoint model.pt: {model_pt}\nbatch csv: {batch_csv}")
    classes, train_ids, test_ids = student_split(food)
    cidx = {c: i for i, c in enumerate(classes)}
    log(f"split: train={len(train_ids)} test={len(test_ids)} classes={len(classes)}")
    if LIMIT:
        random.Random(0).shuffle(train_ids)
        random.Random(0).shuffle(test_ids)
        train_ids, test_ids = train_ids[:LIMIT], test_ids[: LIMIT // 2]

    img = lambda iid: food / "images" / f"{iid}.jpg"
    retrain = model_pt is not None
    extra = {}

    if not retrain:
        mode = "first_run"
        tr_ids = train_ids
        tr_y = [cidx[i.split("/")[0]] for i in tr_ids]
        epochs, lr, warm, init = EPOCHS_FULL, LR_FULL, None, "imagenet"
        batch_name = "none"
        # pre-download ImageNet weights once in the parent (CPU only)
        if os.environ.get("NO_PRETRAIN") != "1":
            torch.hub.load_state_dict_from_url(torchvision.models.ResNet50_Weights.IMAGENET1K_V2.url, progress=False)
    else:
        mode = "retrain"
        rows = []
        if batch_csv is not None:
            with open(batch_csv) as fh:
                for r in csv.DictReader(fh):
                    iid, lab = r["image_id"].strip(), r["label"].strip()
                    if lab not in cidx:
                        log("WARN unknown label skipped:", lab)
                        continue
                    if not img(iid).exists():
                        log("WARN image not found skipped:", iid)
                        continue
                    rows.append((iid, cidx[lab]))  # class ALWAYS from the label column
        batch_name = batch_csv.stem if batch_csv is not None else "none"
        log(f"retrain: batch '{batch_name}' rows={len(rows)}")
        rnd = random.Random(int(time.time()))
        sample = rnd.sample(train_ids, min(RETRAIN_SAMPLE, len(train_ids)))
        tr_ids = [r[0] for r in rows] + sample
        tr_y = [r[1] for r in rows] + [cidx[i.split("/")[0]] for i in sample]
        epochs, lr, init = RETRAIN_EPOCHS, LR_RETRAIN, str(model_pt)
        warm = None

    t_train0 = time.time()
    tr_mm, n_tr = build_cache("train", [img(i) for i in tr_ids], STORE)
    te_mm, n_te = build_cache("test", [img(i) for i in test_ids], STORE)
    te_y = [cidx[i.split("/")[0]] for i in test_ids]
    steps_per_epoch = max(1, n_tr // (BATCH_PER_GPU * world))
    base = dict(num_classes=len(classes), classes=classes, train_mm=tr_mm, n_train=n_tr, train_y=tr_y,
                test_mm=te_mm, n_test=n_te, test_y=te_y, seed=CONFIG["seed"] % 100000)

    if mode == "first_run" and BENCH_1GPU and world > 1:
        t_b = time.time()
        r1 = run_ddp(1, dict(base, tag="bench-1gpu", init=init, epochs=1, lr=lr,
                             warmup_steps=max(1, n_tr // BATCH_PER_GPU), evaluate=False, save=None))
        extra["epoch_seconds_1gpu"] = round(r1["epoch_times"][0], 1)
        log(f"1-GPU epoch time: {extra['epoch_seconds_1gpu']}s (benchmark, not part of train_minutes)")
        t_train0 += time.time() - t_b  # exclude the benchmark from train_minutes

    warm = steps_per_epoch if mode == "first_run" else max(1, steps_per_epoch // 5)
    res = run_ddp(world, dict(base, tag=mode, init=init, epochs=epochs, lr=lr, warmup_steps=warm,
                              evaluate=True, save=str(OUT_DIR / "model.pt")))
    train_minutes = (time.time() - t_train0) / 60
    et = res["epoch_times"]
    extra[f"epoch_seconds_{world}gpu"] = round(float(np.mean(et[1:] if len(et) > 1 else et)), 1)
    extra.update(mode=mode, epochs=epochs, train_images=n_tr, test_images=n_te, world_size=world,
                 run_minutes=round(train_minutes, 1), total_kernel_minutes=round((time.time() - T0) / 60, 1),
                 epoch_times=[round(x, 1) for x in et])
    if "epoch_seconds_1gpu" in extra:
        extra["speedup_2gpu_vs_1gpu"] = round(extra["epoch_seconds_1gpu"] / extra[f"epoch_seconds_{world}gpu"], 2)

    if mode == "first_run":
        metrics = {"accuracy": round(res["accuracy"], 4), "model_version": "build-0", "trained_on_batch": "none",
                   "gpus": world, "train_minutes": round(train_minutes, 1), "student_id": CONFIG["student_id"]}
    else:
        prev = json.load(open(prev_metrics_p)) if prev_metrics_p else {}
        metrics = {"accuracy": round(res["accuracy"], 4),
                   "model_version": "retrain-candidate",          # Jenkins sets build-$BUILD_NUMBER on deploy
                   "trained_on_batch": batch_name,
                   "gpus": prev.get("gpus", world),               # unchanged: describes the FIRST full run
                   "train_minutes": prev.get("train_minutes", round(train_minutes, 1)),
                   "student_id": CONFIG["student_id"]}
        extra["first_run"] = prev.get("extra", {})
    metrics["extra"] = extra
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log("metrics.json:\n" + json.dumps(metrics, indent=2))
    log(f"done in {(time.time() - T0) / 60:.1f} min")


if __name__ == "__main__":
    main()
