"""
evaluacion.py
Funciones de evaluación del modelo.
Extraídas del notebook de experimentación (puntos 7-8).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    roc_auc_score,
    confusion_matrix,
)


def evaluar_modelo(nombre: str, y_true, y_pred, y_score=None) -> dict:
    """
    Calcula métricas principales para clasificación binaria de spam.

    Retorna dict con: Precisión, Recall, F1, Exactitud, AUC-ROC (si hay scores).
    """
    resultado = {
        "Modelo":    nombre,
        "Precisión": round(precision_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "Recall":    round(recall_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "F1":        round(f1_score(y_true, y_pred, pos_label=1, zero_division=0), 4),
        "Exactitud": round(accuracy_score(y_true, y_pred), 4),
    }
    if y_score is not None:
        resultado["AUC-ROC"] = round(roc_auc_score(y_true, y_score), 4)
    return resultado


def tabla_metricas(modelos_dict: dict, y_true) -> pd.DataFrame:
    """
    Genera tabla comparativa de métricas para varios modelos.

    modelos_dict: {nombre: {'pred': array, 'score': array_or_None}}
    """
    filas = []
    for nombre, d in modelos_dict.items():
        filas.append(evaluar_modelo(nombre, y_true, d["pred"], d.get("score")))
    return pd.DataFrame(filas).set_index("Modelo")


def cumple_criterios(tabla: pd.DataFrame, nombre_modelo: str) -> pd.DataFrame:
    """
    Verifica los criterios de éxito del proyecto:
    - Precisión de spam > 95 %
    - F1 de spam > 93 %
    """
    e = tabla.loc[nombre_modelo]
    criterios = [
        {
            "Criterio": "Precisión de spam",
            "Meta": "> 95 %",
            "Resultado": f"{e['Precisión']*100:.1f} %",
            "Estado": "✓ Cumple" if e["Precisión"] > 0.95 else "✗ No cumple",
        },
        {
            "Criterio": "F1 de spam",
            "Meta": "> 93 %",
            "Resultado": f"{e['F1']*100:.1f} %",
            "Estado": "✓ Cumple" if e["F1"] > 0.93 else "✗ No cumple",
        },
    ]
    return pd.DataFrame(criterios)


def matriz_confusion(y_true, y_pred, titulo: str = "", guardar_en=None):
    """Muestra y opcionalmente guarda la matriz de confusión."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, ax = plt.subplots(figsize=(4, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred,
        display_labels=["Ham", "Spam"],
        cmap="Blues", colorbar=False, ax=ax,
    )
    ax.set(title=titulo, xlabel="Predicción", ylabel="Real")
    ax.grid(False)
    fig.tight_layout()
    if guardar_en:
        fig.savefig(guardar_en, dpi=180)
    plt.show()
    return fig
