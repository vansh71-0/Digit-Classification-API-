# Digit Classification API (FastAPI + TensorFlow)

A production-ready machine learning API that classifies handwritten digits (0–9) using a TensorFlow RNN/LSTM model trained on the MNIST dataset.
The API exposes a `/predict` endpoint that accepts an image and returns the predicted digit.

---

## 🚀 Features

* ✔️ FastAPI backend with automatic interactive docs (`/docs`)
* ✔️ TensorFlow RNN & LSTM models trained on MNIST
* ✔️ Exports trained model as `modell.h5`
* ✔️ Image preprocessing (grayscale, resize, normalization)
* ✔️ HTML frontend (`index.html`) for quick testing
* ✔️ Python client (`test_api.py`) for API testing
* ✔️ Structured, production-friendly project layout

---

## 📂 Project Structure

```
project/
│
├── app.py                # FastAPI application
├── model.h5             # Trained TensorFlow model
├── index.html            # Simple frontend UI
├── test_api.py           # Test client for API
├── training_script.py    # RNN/LSTM model training (MNIST)
├── requirements.txt      # Dependencies
└── LICENSE               # MIT License
```

---

## 🛠️ Installation

### 1️⃣ Create virtual environment

```bash
python -m venv ML
ML\Scripts\activate     # Windows
```

### 2️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the API

```bash
python app.py
```

The server starts at:

👉 [http://127.0.0.1:5000/](http://127.0.0.1:5000/)

Interactive Swagger documentation:

👉 [http://127.0.0.1:5000/docs](http://127.0.0.1:5000/docs)

---

## 🌐 Use the HTML UI

Simply open:

```
index.html
```

Upload an image → receive the predicted digit.

---

## 🧪 Testing with Python

```bash
python test_api.py
```

---

## 🧠 Model Training (RNN + LSTM)

The repository contains a full TensorFlow training script for MNIST, including:

* Sequential RNN model
* Sequential LSTM model
* Accuracy evaluation
* Saving model as `modell.h5`

---

## 📜 License

This project is distributed under the **MIT License**.
See the `LICENSE` file for details.
