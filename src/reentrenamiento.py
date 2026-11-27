"""
reentrenamiento.py — Script de reentrenamiento completo con feedback del usuario.

Estrategia: REENTRENAMIENTO COMPLETO (demostrado superior al partial_fit
en la sección 6.6 del notebook de experimentación).

Flujo:
  1. Cargar datos originales de entrenamiento (datos/train.csv)
  2. Descargar feedback acumulado desde la API (/feedback/export)
  3. Combinar: datos originales + correcciones del usuario
  4. Reentrenar el pipeline completo desde cero
  5. Evaluar con datos de test (datos/test.csv)
  6. Si cumple los criterios mínimos de calidad → guardar nuevos .joblib
  7. Git push → Render redespliega automáticamente

Uso:
    python src/reentrenamiento.py \
        --api  https://spam-detector-api.onrender.com \
        --train datos/train.csv \
        --test  datos/test.csv \
        --salida api/modelo_desplegado

    # Solo con datos locales (sin feedback de la API):
    python src/reentrenamiento.py \
        --train datos/train.csv \
        --test  datos/test.csv
"""

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    classification_report,
)

# ── Importar utilidades del mismo proyecto ────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from preprocesamiento import normalizar_texto

# ── Criterios mínimos de calidad (iguales a los del notebook) ────────────
CRITERIO_F1_SPAM   = 0.90   # F1 de la clase spam
CRITERIO_PRECISION = 0.85   # Precisión para spam (evitar falsos positivos)
CRITERIO_RECALL    = 0.85   # Recall para spam


# ─────────────────── Carga y preparación de datos ────────────────────────

def cargar_csv(ruta: str) -> pd.DataFrame:
    """Carga un CSV con columnas 'text' y 'label'."""
    df = pd.read_csv(ruta)
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    df["text"]  = df["text"].astype(str).apply(normalizar_texto)
    return df


def descargar_feedback(api_url: str) -> pd.DataFrame:
    """
    Descarga el feedback acumulado desde /feedback/export.
    Devuelve un DataFrame con columnas 'text' y 'label'.
    Requiere: pip install requests
    """
    try:
        import requests
        resp = requests.get(api_url.rstrip("/") + "/feedback/export", timeout=30)
        resp.raise_for_status()
        datos = resp.json()
        registros = datos.get("registros", [])

        if not registros:
            print("ℹ  No hay feedback disponible en la API.")
            return pd.DataFrame(columns=["text", "label"])

        filas = []
        for r in registros:
            texto = normalizar_texto(r["texto"])
            label = 1 if r["etiqueta_correcta"] == "spam" else 0
            filas.append({"text": texto, "label": label})

        df_fb = pd.DataFrame(filas)
        print(f"✓  Feedback descargado: {len(df_fb)} registros "
              f"({df_fb['label'].sum()} spam, {(df_fb['label']==0).sum()} ham)")
        return df_fb

    except Exception as e:
        print(f"⚠  No se pudo descargar feedback: {e}")
        return pd.DataFrame(columns=["text", "label"])


# ─────────────────── Entrenamiento ───────────────────────────────────────

def entrenar(X_texto: list, y: list):
    """
    Recrea el pipeline completo:
      HashingVectorizer → SGDClassifier (log_loss = regresión logística)
    Igual configuración que la usada en el notebook (sección 3-4).
    """
    vec = HashingVectorizer(
        n_features=2**18,
        ngram_range=(1, 2),
        alternate_sign=False,
        norm="l2",
    )
    clf = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-4,
        max_iter=1000,
        tol=1e-3,
        class_weight="balanced",
        random_state=42,
    )

    X = vec.transform(X_texto)
    clf.fit(X, y)
    return vec, clf


# ─────────────────── Evaluación ──────────────────────────────────────────

def evaluar(vec, clf, df_test: pd.DataFrame) -> dict:
    """Evalúa el modelo reentrenado con el conjunto de test."""
    X = vec.transform(df_test["text"].tolist())
    y_true = df_test["label"].tolist()
    y_pred = clf.predict(X)

    metricas = {
        "accuracy":  round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_spam":   round(float(f1_score(y_true, y_pred, pos_label=1)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1)), 4),
        "recall":    round(float(recall_score(y_true, y_pred, pos_label=1)), 4),
    }

    print("\n── Métricas en test ────────────────────────────────")
    print(classification_report(y_true, y_pred, target_names=["ham", "spam"]))
    return metricas


def cumple_criterios(metricas: dict) -> bool:
    ok = (
        metricas["f1_spam"]   >= CRITERIO_F1_SPAM
        and metricas["precision"] >= CRITERIO_PRECISION
        and metricas["recall"]    >= CRITERIO_RECALL
    )
    if ok:
        print("✅ El modelo reentrenado CUMPLE los criterios de calidad.")
    else:
        print("❌ El modelo NO cumple los criterios mínimos — NO se sobreescribe el actual.")
        print(f"   F1 spam   : {metricas['f1_spam']:.3f}  (mín. {CRITERIO_F1_SPAM})")
        print(f"   Precisión : {metricas['precision']:.3f}  (mín. {CRITERIO_PRECISION})")
        print(f"   Recall    : {metricas['recall']:.3f}  (mín. {CRITERIO_RECALL})")
    return ok


# ─────────────────── Guardado ────────────────────────────────────────────

def guardar(vec, clf, metricas: dict, dir_salida: str, umbral: float = 0.5):
    """Guarda vectorizador, clasificador y meta.json en dir_salida."""
    salida = Path(dir_salida)
    salida.mkdir(parents=True, exist_ok=True)

    joblib.dump(vec, salida / "vectorizador.joblib")
    joblib.dump(clf, salida / "clasificador.joblib")

    meta = {
        "modelo":           "SGDClassifier(log_loss) + HashingVectorizer",
        "fecha_entrenamiento": time.strftime("%Y-%m-%d %H:%M:%S"),
        "estrategia":       "reentrenamiento_completo",
        "f1_spam":          metricas["f1_spam"],
        "precision_spam":   metricas["precision"],
        "recall_spam":      metricas["recall"],
        "accuracy":         metricas["accuracy"],
        "umbral_decision":  umbral,
    }
    with open(salida / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\n✓  Modelos guardados en: {salida.resolve()}")
    print("   Próximo paso: git add -f api/modelo_desplegado/ && git push")
    print("   Render redesplegará automáticamente con el nuevo modelo.")


# ─────────────────── Main ────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Reentrenamiento completo del detector de spam con feedback del usuario."
    )
    parser.add_argument("--api",    default=None,
                        help="URL de la API Render (para descargar feedback)")
    parser.add_argument("--train",  default="datos/train.csv",
                        help="Ruta al CSV de entrenamiento original")
    parser.add_argument("--test",   default="datos/test.csv",
                        help="Ruta al CSV de test")
    parser.add_argument("--salida", default="api/modelo_desplegado",
                        help="Directorio donde guardar los nuevos .joblib")
    parser.add_argument("--umbral", type=float, default=0.5,
                        help="Umbral de decisión para spam")
    parser.add_argument("--forzar", action="store_true",
                        help="Guardar aunque no cumpla criterios (SOLO para pruebas)")
    args = parser.parse_args()

    print("=" * 55)
    print("  REENTRENAMIENTO COMPLETO — Detector de Spam SMS")
    print("=" * 55)

    # 1. Cargar datos originales
    print(f"\n[1/4] Cargando datos originales: {args.train}")
    df_train = cargar_csv(args.train)
    print(f"      {len(df_train)} ejemplos "
          f"({df_train['label'].sum()} spam, {(df_train['label']==0).sum()} ham)")

    # 2. Descargar feedback (si hay API)
    df_feedback = pd.DataFrame(columns=["text", "label"])
    if args.api:
        print(f"\n[2/4] Descargando feedback desde: {args.api}")
        df_feedback = descargar_feedback(args.api)
    else:
        print("\n[2/4] Sin URL de API — se usa solo el dataset original.")

    # 3. Combinar
    print("\n[3/4] Combinando datos...")
    df_combinado = pd.concat([df_train, df_feedback], ignore_index=True)
    df_combinado = df_combinado.sample(frac=1, random_state=42).reset_index(drop=True)
    print(f"      Total combinado: {len(df_combinado)} ejemplos "
          f"({int(df_combinado['label'].sum())} spam, "
          f"{int((df_combinado['label']==0).sum())} ham)")

    # 4. Reentrenar
    print("\n[4/4] Reentrenando (HashingVectorizer + SGDClassifier log_loss)…")
    vec, clf = entrenar(df_combinado["text"].tolist(), df_combinado["label"].tolist())

    # 5. Evaluar con test
    df_test = cargar_csv(args.test)
    metricas = evaluar(vec, clf, df_test)

    # 6. Decisión de guardar
    if cumple_criterios(metricas) or args.forzar:
        if args.forzar and not cumple_criterios(metricas):
            print("⚠  --forzar activo: guardando de todas formas.")
        guardar(vec, clf, metricas, args.salida, umbral=args.umbral)
        return 0
    else:
        print("\n💡 Sugerencias:")
        print("   - Verifica que el feedback esté bien etiquetado.")
        print("   - Revisa el CSV de entrenamiento (posible desbalance).")
        print("   - Ajusta el umbral con --umbral.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
