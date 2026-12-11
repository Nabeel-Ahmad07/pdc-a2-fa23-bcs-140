# PDC Assignment 2: Food-101 multi-GPU training, Docker serving, Jenkins retraining

Roll number: **FA23-BCS-140**. Docker Hub: `<dockerhub-user>/fa23-bcs-140-food101`

```
config/FA23-BCS-140.json   personal split config (from the instructor)
split.py                   Appendix A, unchanged
data/                      data batches pushed by the grader (batch_XX.csv: image_id,label)
kaggle/train.py            Kaggle script kernel: first run + retraining (DDP on GPU T4 x2)
kaggle/kernel-metadata.json
app/main.py                FastAPI: GET /accuracy, POST /predict
Dockerfile
jenkins/build.sh           Jenkins "Execute shell" build step
scripts/setup_vm.sh        EC2 setup (Docker, Jenkins, Kaggle CLI)
scripts/make_test_batch.py builds a self-test batch from your own train.txt
```

## How it works

**Model.** This is an ImageNet-pretrained ResNet-50 fine-tuned in PyTorch. Training uses random-resized crops of 176 px. Testing and serving use 192 px.

**Parallelism.**
1. A `multiprocessing` pool on all CPU cores decodes every image once into a uint8 memmap cache.
2. The model then trains with `DistributedDataParallel`, one process per T4, over NCCL.
3. Augmentation runs on the GPU through `roi_align`, so the 4 Kaggle CPU cores do not hold the GPUs back.
4. Test evaluation is split across the ranks, and the correct counts are combined with `all_reduce`.

**First run.** The checkpoint dataset has no `model.pt` yet. The script trains on all 70,700 `train.txt` images for 16 epochs. Before that, it times one epoch on 1 GPU for the speedup section. `train_minutes` leaves that benchmark out.

**Retrain.** The script loads `model.pt` from the checkpoint dataset. It then trains 5 epochs on the batch rows plus 30,000 random `train.txt` images. The class always comes from the batch's `label` column. `gpus` and `train_minutes` are copied unchanged from the first run.

**Gate (Jenkins).** The new model is deployed only if its accuracy is strictly higher than what the running app's `/accuracy` reports. Deploying means: a new checkpoint version, Docker `:latest` + `:build-N`, the container replaced, and the log line `model deployed`. Otherwise the log says `model rejected` and nothing changes.

## Kaggle resources (create once)

| What | Slug |
|---|---|
| kernel | `<kaggle-user>/pdc-a2-fa23-bcs-140-train` |
| batch dataset (private) | `<kaggle-user>/pdc-a2-fa23-bcs-140-batches` |
| checkpoint dataset (private) | `<kaggle-user>/pdc-a2-fa23-bcs-140-checkpoint` |

Steps:
1. Create both datasets with a placeholder `README.txt`.
2. Put your username in `kaggle/kernel-metadata.json` in place of `KAGGLE_USER`.
3. Run the first training:
   ```
   kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4
   ```
4. When it finishes, download the output:
   ```
   kaggle kernels output <user>/pdc-a2-fa23-bcs-140-train -p model/
   ```
5. Upload `model.pt` and `metrics.json` as a new version of the checkpoint dataset.
6. Build and push the first image (`:latest` and `:build-0`), then run it on the VM.

## Jenkins job (Freestyle)

- **SCM:** Git → this repo, branch `*/main`.
- **Build trigger:** GitHub hook trigger for GITScm polling. Add the GitHub webhook `http://<ip>:8080/github-webhook/`.
- **Credentials:** `kaggle-api` (username + API key) and `dockerhub` (username + access token). Bind them under "Use secret text(s) or file(s)" as `KAGGLE_USERNAME`/`KAGGLE_KEY` and `DOCKERHUB_USER`/`DOCKERHUB_TOKEN`.
- **Build step:** Execute shell → `bash jenkins/build.sh`
- **Security:** "Logged-in users can do anything" + "Allow anonymous read access".

## Self-test

```
python split.py config/FA23-BCS-140.json <food-101 dir> .
python scripts/make_test_batch.py train.txt data/batch_test01.csv 1000
git add data/batch_test01.csv && git commit -m "test batch" && git push
```
