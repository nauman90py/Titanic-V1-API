# Titanic Survival Prediction API (v1)

A REST API built with FastAPI and Scikit-learn that predicts passenger survival on the Titanic using a Logistic Regression pipeline.

## Project Structure

```text
Titanic-V1-API/
├── app/                # FastAPI application, schemas, and inference logic
├── artifacts/          # Saved model weights (titanic_v1.joblib) and metadata
├── data/               # Training and test datasets
├── notebooks/          # Exploratory analysis and model prototyping
├── train.py            # Training script to generate model artifacts
└── requirements.txt    # Python dependencies
```

## Model Summary

| Detail | Value |
| :--- | :--- |
| **Algorithm** | Logistic Regression (`StandardScaler` + L2 regularization) |
| **Features (9)** | `Pclass`, `Sex`, `Age`, `Fare`, `FamilySize`, `IsAlone`, `Title_encoded`, `Embarked_Q`, `Embarked_S` |
| **Preprocessing** | Title extraction from `Name`, group-median `Age` imputation by title, median `Fare` fallback |
| **Validation Accuracy** | 81.01% (held-out validation split) |

## Tech Stack

- **Language:** Python
- **Data & ML:** Pandas, NumPy, Scikit-learn, Joblib
- **API & Validation:** FastAPI, Uvicorn, Pydantic

---

## How to Run Locally

### 1. Navigate to the project directory

```bash
cd Titanic-V1-API
```

### 2. Activate your Conda environment and install dependencies

```bash
conda activate mlenv
pip install -r requirements.txt
```

### 3. Train the model (generates `artifacts/titanic_v1.joblib`)

```bash
python train.py
```

### 4. Start the API server

```bash
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` in your browser to test endpoints interactively.

---

## API Endpoints

### `GET /health`

Verifies that the service is running and the serialized model artifact is loaded.

### `POST /predict`

Takes passenger attributes and returns a binary survival prediction with probability.

**Request:**

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "Pclass": 1,
    "Name": "Braund, Mr. Owen Harris",
    "Sex": "male",
    "Age": 22,
    "SibSp": 0,
    "Parch": 0,
    "Fare": 7.25,
    "Embarked": "S"
  }'
```

**Response (`200 OK`):**

```json
{
  "survived": false,
  "prediction_label": "Did not survive",
  "survival_probability": 0.3613,
  "model_version": "v1"
}
```

## Planned Additions

- Containerize the service with Docker
- Add automated unit and endpoint tests (`pytest`)
- Evaluate tree-based models in `Titanic-V2-API`
