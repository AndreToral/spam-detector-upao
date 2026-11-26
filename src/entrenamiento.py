"""
entrenamiento.py
Script principal de entrenamiento.
Uso:
    python src/entrenamiento.py --train datos/train.csv --test datos/test.csv

Genera:
    api/modelo_desplegado/vectorizador.joblib
    api/modelo_desplegado/clasificador.joblib
    api/modelo_desplegado/meta.json
"""

import argparse
import datetime
import hashlib
import json
import platform
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from preprocesamiento import crear_vectorizador, limpiar_dataframe

warnings.filterwarnings("ignore")

SEMILLA = 42
DIR_SALIDA = Path(__file__).parent.parent / "api" / "modelo_desplegado"


# ──────────────────────────────────────────────
def cargar_datos(ruta_train: Path, ruta_test: Path):
    df_train_raw = pd.read_csv(ruta_train)
    df_test_raw  = pd.read_csv(ruta_test)

    df_train, audit_train = limpiar_dataframe(df_train_raw)
    df_test,  audit_test  = limpiar_dataframe(df_test_raw)

    # Eliminar del train los mensajes que están en test
    coinciden = df_train["text_norm"].isin(set(df_test["text_norm"]))
    print(f"  Coincidencias train/test eliminadas: {coinciden.sum()}")
    df_train = df_train.loc[~coinciden].reset_index(drop=True)

    print(f"  Train: {len(df_train)} mensajes | Test: {len(df_test)} mensajes")
    return df_train, df_test, audit_train, audit_test


# ──────────────────────────────────────────────
def buscar_mejor_modelo(X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)

    candidatos = {
        "Naive Bayes": {
            "pipeline": Pipeline([
                ("texto",  crear_vectorizador()),
                ("modelo", MultinomialNB()),
            ]),
            "grid": {
                "modelo__alpha":     [0.1, 0.5, 1.0],
                "modelo__fit_prior": [True, False],
            },
        },
        "Logística SGD": {
            "pipeline": Pipeline([
                ("texto",  crear_vectorizador()),
                ("modelo", SGDClassifier(
                    loss="log_loss", penalty="l2",
                    max_iter=3000, tol=1e-4, random_state=SEMILLA,
                )),
            ]),
            "grid": {
                "modelo__alpha":        [1e-5, 1e-4, 1e-3],
                "modelo__class_weight": [None, {0: 1, 1: 3}],
            },
        },
    }

    mejores = {}
    for nombre, cfg in candidatos.items():
        print(f"  Buscando hiperparámetros: {nombre}...")
        gs = GridSearchCV(
            cfg["pipeline"], cfg["grid"],
            scoring="f1", cv=cv, n_jobs=-1, refit=True,
        )
        gs.fit(X_train, y_train)
        mejores[nombre] = gs
        print(f"    Mejor F1 validación: {gs.best_score_:.4f} | Params: {gs.best_params_}")

    return mejores


# ──────────────────────────────────────────────
def guardar_modelo(modelo_pipeline, nombre_modelo: str,
                   metricas: dict, huellas: dict):
    DIR_SALIDA.mkdir(parents=True, exist_ok=True)

    vec = modelo_pipeline.named_steps["texto"]
    clf = modelo_pipeline.named_steps["modelo"]

    joblib.dump(vec, DIR_SALIDA / "vectorizador.joblib")
    joblib.dump(clf, DIR_SALIDA / "clasificador.joblib")

    meta = {
        "modelo":              nombre_modelo,
        "fecha_serializacion": datetime.datetime.now().isoformat(timespec="seconds"),
        "precision_spam":      round(metricas["precision"], 4),
        "recall_spam":         round(metricas["recall"],    4),
        "f1_spam":             round(metricas["f1"],        4),
        "auc_roc":             round(metricas.get("auc_roc", 0.0), 4),
        "umbral_decision":     0.5,
        "dataset":             "Gabrielaz/spamspa",
        "huellas_sha256":      huellas,
        "versiones": {
            "python":  platform.python_version(),
            "sklearn": sklearn.__version__,
            "joblib":  joblib.__version__,
        },
    }
    with open(DIR_SALIDA / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\n✓ Modelo guardado en: {DIR_SALIDA.resolve()}")
    for p in sorted(DIR_SALIDA.iterdir()):
        print(f"    {p.name:<35} {p.stat().st_size / 1024:.1f} KB")


# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Entrena el clasificador de spam.")
    parser.add_argument("--train", default="datos/train.csv", help="CSV de entrenamiento")
    parser.add_argument("--test",  default="datos/test.csv",  help="CSV de prueba")
    args = parser.parse_args()

    ruta_train = Path(args.train)
    ruta_test  = Path(args.test)

    if not ruta_train.exists() or not ruta_test.exists():
        raise FileNotFoundError(
            "No se encontraron los archivos CSV. "
            "Colócalos en la carpeta 'datos/' o pasa --train y --test."
        )

    print("=" * 55)
    print("  Entrenamiento — Detector de Spam SMS (Grupo 2 UPAO)")
    print("=" * 55)

    # 1. Cargar y limpiar
    print("\n[1/4] Cargando datos...")
    df_train, df_test, _, _ = cargar_datos(ruta_train, ruta_test)
    huellas = {
        ruta_train.name: hashlib.sha256(ruta_train.read_bytes()).hexdigest(),
        ruta_test.name:  hashlib.sha256(ruta_test.read_bytes()).hexdigest(),
    }

    X_train = df_train["text_norm"]
    y_train = df_train["label"]
    X_test  = df_test["text_norm"]
    y_test  = df_test["label"]

    # 2. Buscar mejor modelo
    print("\n[2/4] Búsqueda de hiperparámetros (validación cruzada 5-fold)...")
    busquedas = buscar_mejor_modelo(X_train, y_train)

    # 3. Elegir el mejor por F1
    print("\n[3/4] Evaluando en conjunto de prueba...")
    from sklearn.metrics import (
        f1_score, precision_score, recall_score, roc_auc_score
    )
    resultados = {}
    for nombre, gs in busquedas.items():
        pred  = gs.predict(X_test)
        score = gs.predict_proba(X_test)[:, 1]
        resultados[nombre] = {
            "pipeline":  gs.best_estimator_,
            "f1":        f1_score(y_test, pred, pos_label=1, zero_division=0),
            "precision": precision_score(y_test, pred, pos_label=1, zero_division=0),
            "recall":    recall_score(y_test, pred, pos_label=1, zero_division=0),
            "auc_roc":   roc_auc_score(y_test, score),
        }
        print(f"  {nombre:<20} F1={resultados[nombre]['f1']:.4f} "
              f"Prec={resultados[nombre]['precision']:.4f} "
              f"AUC={resultados[nombre]['auc_roc']:.4f}")

    nombre_elegido = max(resultados, key=lambda n: resultados[n]["f1"])
    print(f"\n  → Modelo elegido: {nombre_elegido} "
          f"(F1={resultados[nombre_elegido]['f1']:.4f})")

    # 4. Guardar
    print("\n[4/4] Serializando modelo...")
    guardar_modelo(
        modelo_pipeline = resultados[nombre_elegido]["pipeline"],
        nombre_modelo   = nombre_elegido,
        metricas        = resultados[nombre_elegido],
        huellas         = huellas,
    )
    print("\n¡Listo! Ahora puedes ejecutar la API con:")
    print("  cd api && uvicorn main:app --reload")


if __name__ == "__main__":
    main()
