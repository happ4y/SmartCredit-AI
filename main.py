from pathlib import Path
from typing import Optional
import io, csv
import numpy as np
import pandas as pd
import joblib

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             roc_curve)
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
STATIC_DIR = ROOT / "static"
MODEL_PATH = ROOT / "model.joblib"
DATA_PATH = DATA_DIR / "current_dataset.csv"
DATA_DIR.mkdir(exist_ok=True)

app = FastAPI(title="SmartCredit AI", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

TARGET = "default"
REQUIRED = ["age", "monthly_income", "monthly_expenses", "existing_debt",
            "loan_amount", "loan_term", "credit_history",
            "employment_years", TARGET]
NUMERIC = ["age", "monthly_income", "monthly_expenses", "existing_debt",
           "loan_amount", "loan_term", "employment_years"]
CATEGORICAL = ["credit_history"]

df: Optional[pd.DataFrame] = None
model = None
model_info = {"trained": False}
reports = []

class PredictionInput(BaseModel):
    age: float = Field(ge=18, le=100)
    monthly_income: float = Field(gt=0)
    monthly_expenses: float = Field(ge=0)
    existing_debt: float = Field(ge=0)
    loan_amount: float = Field(gt=0)
    loan_term: float = Field(gt=0)
    credit_history: str
    employment_years: float = Field(ge=0)

def validate_frame(frame: pd.DataFrame, require_target=True):
    needed = REQUIRED if require_target else REQUIRED[:-1]
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        raise HTTPException(400, f"CSV faylida ustunlar yetishmaydi: {', '.join(missing)}")
    if require_target:
        vals = set(pd.to_numeric(frame[TARGET], errors="coerce").dropna().unique())
        if not vals.issubset({0, 1}) or len(vals) < 2:
            raise HTTPException(400, "'default' ustunida 0 va 1 sinflari bo‘lishi kerak.")
    return frame[REQUIRED].copy()

def make_sample(n=600, seed=42):
    rng = np.random.default_rng(seed)
    age = rng.integers(21, 66, n)
    income = np.clip(rng.normal(6_500_000, 2_600_000, n), 1_200_000, 25_000_000)
    expenses = income * rng.uniform(.25, .78, n)
    debt = rng.uniform(0, 1.2, n) * income
    loan = rng.uniform(2_000_000, 35_000_000, n)
    term = rng.choice([6, 12, 18, 24, 36, 48], n)
    history = rng.choice(["yaxshi", "o‘rtacha", "yomon"], n, p=[.52, .33, .15])
    employment = rng.uniform(0, 25, n)
    # Synthetic educational target: deliberately generated from a transparent risk rule + noise.
    score = (-2.0
             + 1.25 * (debt / np.maximum(income, 1))
             + 1.45 * (loan / np.maximum(income, 1))
             + 1.2 * (expenses / np.maximum(income, 1))
             + 1.1 * (history == "yomon")
             + .45 * (history == "o‘rtacha")
             - .045 * employment
             - .008 * (age - 35)
             + rng.normal(0, .45, n))
    probability = 1 / (1 + np.exp(-score))
    default = (rng.random(n) < probability).astype(int)
    out = pd.DataFrame({
        "age": age, "monthly_income": income.round(0),
        "monthly_expenses": expenses.round(0), "existing_debt": debt.round(0),
        "loan_amount": loan.round(0), "loan_term": term,
        "credit_history": history, "employment_years": employment.round(1),
        "default": default
    })
    return out

def get_pipeline(algo="Random Forest"):
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    prep = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC),
        ("cat", categorical_pipe, CATEGORICAL)
    ])
    if algo == "Logistic Regression":
        classifier = LogisticRegression(max_iter=1500, class_weight="balanced")
    elif algo == "Decision Tree":
        classifier = DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42)
    else:
        classifier = RandomForestClassifier(n_estimators=250, max_depth=9,
                                             min_samples_leaf=2,
                                             class_weight="balanced",
                                             random_state=42, n_jobs=-1)
    return Pipeline([("preprocess", prep), ("classifier", classifier)])

def require_data():
    global df
    if df is None:
        if DATA_PATH.exists():
            df = pd.read_csv(DATA_PATH)
        else:
            raise HTTPException(400, "Avval CSV yuklang yoki namunaviy ma’lumot yarating.")
    return df

@app.get("/", response_class=HTMLResponse)
def home():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

@app.get("/api/status")
def status():
    return {"dataset_loaded": df is not None, "rows": 0 if df is None else len(df),
            "model_trained": model is not None, "model_info": model_info}

@app.post("/api/generate-sample")
def generate_sample(rows: int = 600):
    global df, model, model_info
    if rows < 100 or rows > 10000:
        raise HTTPException(400, "Namunaviy qatorlar soni 100 dan 10 000 gacha bo‘lsin.")
    df = make_sample(rows)
    df.to_csv(DATA_PATH, index=False)
    model = None
    model_info = {"trained": False}
    return {"message": f"{rows} ta sun’iy o‘quv yozuvi yaratildi.", "rows": rows,
            "preview": df.head(10).replace({np.nan: None}).to_dict(orient="records")}

@app.post("/api/upload")
async def upload_csv(file: UploadFile = File(...)):
    global df, model, model_info
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Faqat CSV fayl yuklang.")
    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(400, "Fayl hajmi 10 MB dan oshmasin.")
    try:
        candidate = pd.read_csv(io.BytesIO(raw))
        candidate = validate_frame(candidate)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"CSV o‘qilmadi: {e}")
    if len(candidate) < 50:
        raise HTTPException(400, "Modelni o‘qitish uchun kamida 50 ta qator kerak.")
    df = candidate
    df.to_csv(DATA_PATH, index=False)
    model = None
    model_info = {"trained": False}
    return {"message": "CSV muvaffaqiyatli yuklandi.", "rows": len(df),
            "preview": df.head(10).replace({np.nan: None}).to_dict(orient="records")}

@app.get("/api/data")
def data_preview():
    frame = require_data()
    return {"rows": len(frame), "columns": list(frame.columns),
            "preview": frame.head(100).replace({np.nan: None}).to_dict(orient="records"),
            "missing": frame.isna().sum().to_dict(),
            "class_counts": frame[TARGET].value_counts().sort_index().to_dict()}

@app.post("/api/preprocess")
def preprocess():
    frame = require_data()
    return {
        "rows": len(frame),
        "missing": frame.isna().sum().to_dict(),
        "numeric_columns": NUMERIC,
        "categorical_columns": CATEGORICAL,
        "target_counts": frame[TARGET].value_counts().sort_index().to_dict(),
        "steps": [
            "Sonli bo‘sh qiymatlar: median bilan to‘ldiriladi.",
            "Kategorik bo‘sh qiymatlar: eng ko‘p uchraydigan qiymat bilan to‘ldiriladi.",
            "Kategorik ustunlar: One-Hot Encoding.",
            "Sonli belgilar: StandardScaler."
        ]
    }

@app.post("/api/train")
def train(algo: str = "Random Forest", test_size: float = 0.2):
    global model, model_info
    frame = require_data().copy()
    if len(frame) < 50:
        raise HTTPException(400, "Kamida 50 ta qator talab qilinadi.")
    if algo not in ["Random Forest", "Logistic Regression", "Decision Tree"]:
        raise HTTPException(400, "Algoritm tanlovi noto‘g‘ri.")
    if not 0.1 <= test_size <= 0.4:
        raise HTTPException(400, "Test ulushi 10% dan 40% gacha bo‘lsin.")
    y = pd.to_numeric(frame[TARGET], errors="coerce")
    if y.isna().any() or y.nunique() != 2:
        raise HTTPException(400, "Maqsadli ustun faqat 0 va 1 qiymatlarini o‘z ichiga olishi kerak.")
    if y.value_counts().min() < 2:
        raise HTTPException(400, "Har bir sinfda kamida 2 ta yozuv bo‘lishi kerak.")
    X = frame[NUMERIC + CATEGORICAL]
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y.astype(int), test_size=test_size, random_state=42, stratify=y)
    except ValueError as e:
        raise HTTPException(400, f"Ma’lumotlarni ajratib bo‘lmadi: {e}")
    candidate = get_pipeline(algo)
    candidate.fit(X_train, y_train)
    model = candidate
    joblib.dump(model, MODEL_PATH)
    model_info = {"trained": True, "algorithm": algo, "train_rows": len(X_train),
                  "test_rows": len(X_test), "test_size": test_size,
                  "features": NUMERIC + CATEGORICAL}
    # Keep holdout data only in memory for honest evaluation.
    app.state.X_test = X_test
    app.state.y_test = y_test
    return {"message": "Model muvaffaqiyatli o‘qitildi.", **model_info}

@app.post("/api/evaluate")
def evaluate():
    if model is None:
        raise HTTPException(400, "Avval modelni o‘qiting.")
    if not hasattr(app.state, "X_test"):
        raise HTTPException(400, "Test to‘plami topilmadi. Modelni qayta o‘qiting.")
    X_test, y_test = app.state.X_test, app.state.y_test
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, pred, labels=[0, 1]).tolist()
    try:
        auc = float(roc_auc_score(y_test, prob))
        fpr, tpr, _ = roc_curve(y_test, prob)
        roc = [{"fpr": float(a), "tpr": float(b)} for a, b in zip(fpr, tpr)]
    except ValueError:
        auc, roc = None, []
    clf = model.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        names = model.named_steps["preprocess"].get_feature_names_out()
        vals = clf.feature_importances_
        importance = sorted([{"feature": str(n).replace("num__", "").replace("cat__", ""),
                              "importance": float(v)} for n, v in zip(names, vals)],
                            key=lambda x: x["importance"], reverse=True)[:10]
    else:
        try:
            pi = permutation_importance(model, X_test, y_test, n_repeats=8,
                                        random_state=42, scoring="f1")
            importance = sorted([{"feature": str(n), "importance": float(v)}
                                 for n, v in zip(NUMERIC + CATEGORICAL, pi.importances_mean)],
                                key=lambda x: x["importance"], reverse=True)[:10]
        except Exception:
            importance = []
    return {
        "metrics": {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "roc_auc": auc
        },
        "confusion_matrix": cm, "roc_curve": roc, "importance": importance,
        "test_rows": len(y_test),
        "explanation": "Metrikalar model o‘qitishda ishlatilmagan alohida test to‘plamida hisoblandi."
    }

@app.post("/api/predict")
def predict(payload: PredictionInput):
    if model is None:
        raise HTTPException(400, "Bashoratdan oldin modelni o‘qiting.")
    if payload.credit_history not in ["yaxshi", "o‘rtacha", "yomon"]:
        raise HTTPException(400, "Kredit tarixi: yaxshi, o‘rtacha yoki yomon bo‘lishi kerak.")
    row = pd.DataFrame([payload.model_dump()])
    probability = float(model.predict_proba(row)[0, 1])
    pred = int(model.predict(row)[0])
    risk = "Yuqori" if probability >= .65 else ("O‘rta" if probability >= .35 else "Past")
    result = {"prediction": pred, "default_probability": probability,
              "risk": risk,
              "explanation": ("Model ushbu mijoz uchun kreditni qaytara olmaslik ehtimolini "
                              f"{probability*100:.1f}% deb baholadi. Bu statistik bashorat, "
                              "kredit berish bo‘yicha yakuniy qaror emas.")}
    reports.append({**payload.model_dump(), **result})
    return result

@app.get("/api/report")
def report():
    return {"items": reports}

@app.get("/api/report.csv")
def report_csv():
    fields = list(reports[0].keys()) if reports else ["xabar"]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fields)
    writer.writeheader()
    if reports:
        writer.writerows(reports)
    else:
        writer.writerow({"xabar": "Hozircha bashoratlar mavjud emas"})
    return StreamingResponse(iter([buf.getvalue().encode("utf-8-sig")]),
                             media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=smartcredit_hisobot.csv"})

@app.get("/api/sample.csv")
def sample_csv():
    sample = make_sample(600)
    content = sample.to_csv(index=False).encode("utf-8-sig")
    return StreamingResponse(iter([content]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=smartcredit_namuna.csv"})
