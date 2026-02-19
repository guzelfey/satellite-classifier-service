# Satellite Classifier Service

An end-to-end Machine Learning pipeline and REST API service for multi-label classification of Amazon rainforest satellite imagery.

This project demonstrates a complete ML lifecycle: from reproducible model training and data versioning to deploying an optimized model via a web API. It is based on the [Kaggle Planet: Understanding the Amazon from Space](https://www.kaggle.com/c/planet-understanding-the-amazon-from-space) dataset.

## 🛠 Tech Stack

- **Deep Learning:** PyTorch, PyTorch Lightning, ResNet18
- **MLOps & Tracking:** DVC (Data Version Control), ClearML, Hydra (Configuration)
- **Inference & API:** FastAPI, Uvicorn, ONNX Runtime
- **Code Quality:** Flake8, Black, Makefile

---

## 🏗 Project Structure

This is a monorepo containing both the research/training pipeline and the production service.

* `modeling/` — Model training pipeline, data processing, and ONNX export.
* `service/` — FastAPI application for serving predictions.
* `models/` — Shared directory for model weights and ONNX graphs (tracked via DVC).

---

## 🚀 Getting Started (Inference Service)

To run the REST API service locally and test the model:

### 1. Clone the repository and pull the model weights
```bash
git clone [https://github.com/guzelfey/satellite-classifier-service.git](https://github.com/guzelfey/satellite-classifier-service.git)
cd satellite-classifier-service
dvc pull  # Downloads the latest model.onnx from remote storage
```

### 2. Set up the environment
```bash
cd service
python -m venv .venv
source .venv/bin/activate
make install
```

### 3. Run the FastAPI application
```bash
make run
```
The service will be available at `http://127.0.0.1:8000`. You can test the API via the interactive Swagger documentation at `http://127.0.0.1:8000/docs`.

---

## 🧠 Training Pipeline (Modeling)

The `modeling/` directory contains a reproducible training pipeline. We use **Hydra** for hyperparameter management and **ClearML** for experiment tracking.

👉 **[View Training Metrics & Loss Curves in ClearML](https://app.clear.ml/projects/d3dfc4b33670461884e60f0e0a3cf1b6/experiments/fe912412036b4666a452cf4101e75b35/output/execution)**

### How to retrain the model:

```bash
cd modeling
make install
dvc pull  # Downloads the training dataset
make train # Trains the model and saves checkpoints
make convert # Exports the best checkpoint to ONNX format (CPU-optimized)
```