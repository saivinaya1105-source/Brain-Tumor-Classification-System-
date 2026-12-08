# CNN-based MRI Brain Tumour Identification

Full-stack implementation of the project report *"Convolution Neural Network based MRI
Brain Tumour Identification"* (Thimmannagari Sai Vishwas, 20211A12B1, B.V. Raju Institute of
Technology, 2020-24): a FastAPI back end, a React/Vite front end, and a PyTorch training
pipeline that reproduces the report's two networks, augmentation sets and evaluation tables.

The app classifies a T1-weighted MRI slice as **glioma**, **meningioma** or **pituitary**,
returns a heat-map explanation of the decision, keeps a searchable history with PDF/JSON
reports, and serves a dashboard of the accuracy tables published in the report.

---

## Read this first: which model is running

| | |
|---|---|
| **Default state** | A deterministic *demo* predictor (lesion-candidate saliency + region statistics). It is honest about itself everywhere in the UI, labelled `demo_mode`. |
| **Why** | The Figshare dataset behind the report was not downloaded, so no CNN weights exist yet. |
| **To get the real network** | Obtain the dataset, run `backend/train/train.py`, drop the `.pt` into `backend/checkpoints/`. The API detects it on the next start and every screen switches to real inference + Grad-CAM automatically. |

Nothing here is a medical device. The report's own conclusion is that the 25-layer network
reaches 84.3% testing accuracy, i.e. roughly one in six slices is still misclassified.

---

## Layout

```
brain-tumor-app/
├── backend/
│   ├── app/
│   │   ├── main.py            FastAPI app, CORS, static mounts, SPA fallback
│   │   ├── config.py          paths, limits, env overrides, class names
│   │   ├── imaging.py         PNG I/O, Gaussian blur, Otsu, colour map, overlay
│   │   ├── database.py        SQLite history (no ORM)
│   │   ├── storage.py         per-prediction scan.png + heatmap.png
│   │   ├── schemas.py         Pydantic v2 response models
│   │   ├── predictors/
│   │   │   ├── base.py        PredictionResult + Predictor protocol
│   │   │   ├── heuristic.py   demo predictor (runs with no torch)
│   │   │   └── torch_cnn.py   checkpoint inference + Grad-CAM
│   │   ├── data/
│   │   │   ├── benchmark.py   Tables I-IV transcribed from the report
│   │   │   └── samples.py     synthetic slice generator (7 stand-ins)
│   │   └── routers/           predict, predictions, reports (PDF), system
│   ├── train/
│   │   ├── models.py          cnn16 (128x128) and cnn25 (227x227), exact layer counts
│   │   ├── dataset.py         discovery, augmentation sets, stratified splits
│   │   └── train.py           training / evaluation CLI, checkpoint + metrics sidecar
│   ├── requirements.txt
│   └── checkpoints/           drop trained .pt files here
└── frontend/
    ├── src/api/               typed client + response types
    ├── src/components/        Layout, ScanViewer, ProbabilityBars, ConfusionMatrix, ui
    └── src/pages/             Predict, History, Benchmark, Project
```

## Running it

### 1. Back end

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

`http://127.0.0.1:8000` serves the built front end; `http://127.0.0.1:8000/docs` is the
OpenAPI page.

### 2. Front end

Development (hot reload, API proxied to port 8000):

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173
```

Production (single server, no proxy):

```bash
cd frontend
npm run build        # type-checks and writes frontend/dist
```

FastAPI picks up `frontend/dist` on restart and serves the whole app from port 8000,
including deep links such as `/history` and `/benchmark`.

> On this machine Node is installed under `~/.local/nodejs` without sudo. If `npm` is not on
> your PATH: `export PATH="$HOME/.local/nodejs/bin:$PATH"`.

### Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `BRAIN_TUMOR_PREDICTOR` | `auto` | `auto` (CNN if a checkpoint exists, else demo) · `torch` (require a checkpoint) · `heuristic` (force demo) |
| `BRAIN_TUMOR_DB` | `backend/data/app.db` | SQLite location |
| `BRAIN_TUMOR_MAX_UPLOAD_BYTES` | `12582912` | Upload ceiling |
| `BRAIN_TUMOR_CORS_ORIGINS` | localhost:5173/4173 | Extra origins for the dev server |
| `VITE_BACKEND_URL` | `http://127.0.0.1:8000` | Front-end dev proxy target |

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/predict` | multipart `file` (+ optional `model_id`, `patient_ref`, `note`) → classification, probabilities, heat-map, cues, measurements |
| `GET` | `/api/samples` | the built-in synthetic slices |
| `GET` | `/api/predictions` | history, `limit`/`offset`/`predicted_class`/`search` |
| `GET` | `/api/predictions/{id}` | one full record |
| `POST` | `/api/predictions/{id}/review?status=` | `pending` · `reviewed` · `escalated` |
| `DELETE` | `/api/predictions/{id}` | remove a record and its images |
| `GET` | `/api/predictions/{id}/report.pdf` | formatted report with the overlay embedded |
| `GET` | `/api/predictions/{id}/report.json` | the same content as data |
| `GET` | `/api/stats` | totals, mean confidence/latency, per-class and per-day counts |
| `GET` | `/api/health` | active predictor, checkpoint list, limits |
| `GET` | `/api/models` | served checkpoints + the demo entry, with metrics |
| `GET` | `/api/benchmark` | Tables I-IV of the report |
| `GET` | `/files/...`, `/samples/...` | stored images |

## Moving to another machine

The zip of this folder is the whole project; `backend/.venv`, `frontend/node_modules` and
`backend/data` are machine-local and are regenerated by the setup script.

```bash
unzip brain-tumor-app.zip -d brain-tumor && cd brain-tumor/brain-tumor-app
./setup.sh --torch          # venv + dependencies + PyTorch + rebuilds the UI bundle
./run.sh                    # http://127.0.0.1:8000
```

Then point it at the dataset:

```bash
unzip Brain\ MRI\ Dataset.zip -d dataset
backend/.venv/bin/python backend/train/check_dataset.py dataset
# prints the exact --data-dir to use, plus per-class image counts
```

`check_dataset.py` handles the Figshare nesting (`Training/Glioma/glioma/*.jpg`) and tells you
whether the class folders share a usable parent. Once it reports "Ready", run the training
command from the next section with that `--data-dir`.

Windows: the same steps work in PowerShell after installing Python 3.10+ — replace `./setup.sh`
with the equivalent commands inside it (`py -m venv .venv`, `.venv\Scripts\activate`,
`pip install -r requirements.txt torch torchvision`) and `./run.sh` with
`uvicorn app.main:app --port 8000`.

## Training the real CNN

1. **Get the data.** The report uses the open Figshare collection described in section
   5.1.1: 3,064 T1-weighted slices from 233 patients (glioma 1,426 · pituitary 930 ·
   meningioma 708). Download it yourself and lay it out as
   `dataset/glioma`, `dataset/meningioma`, `dataset/pituitary`, `dataset/no_tumor`.
2. **Reproduce the report's best configuration** (Model 2, Adam, 15,320-image set,
   70-15-15, 30 epochs → published 87.7% validation / 84.3% testing):

   ```bash
   python train/train.py \
     --data-dir ../dataset --arch cnn25 --optimizer adam --augment set2 \
     --partition 70-15-15 --epochs 30 --batch-size 64 --lr 1e-4
   ```

   Other combinations from Tables II and III are the same command with `--arch cnn16`,
   `--optimizer sgdm`, `--augment set1`, `--partition 60-20-20`, `--epochs 5|50`.
3. **Restart the API.** `train.py` writes `checkpoints/<name>.pt` plus a `.json` sidecar
   holding validation/testing accuracy, per-class precision/sensitivity/specificity and the
   confusion matrix. `/api/models` lists it, the Predict page selects it, Grad-CAM replaces
   the demo saliency map, and the dashboard's confusion-matrix panel fills in.

`--device` picks `mps` automatically on Apple Silicon; `--limit-per-class` is useful for a
fast smoke run.

## What is faithful to the report, and what is not

**Faithful:** the three classes and their Table I counts, both network specifications
(16 layers at 128×128×1, 25 layers at 227×227×1, batch 64, learning rate 1e-4, dropout
before the fully connected layers), the two augmentation sets (12,256 from four flip/mirror
variants; 15,320 adding a 45° rotation and salt noise), the 70-15-15 and 60-20-20
partitions, the four metrics and their formulas, and all sixteen accuracy rows of Tables II
and III as published.

**Not from the report:** the demo predictor's decision rules (it is a stand-in, not a CNN),
the synthetic sample slices (generated locally, not patient data), and the app's own
architecture. The report's confusion matrices are printed as figures only, so the dashboard
charts per-class accuracies instead of inventing cell counts — real matrices appear there
only once a checkpoint trained on real data exists.
