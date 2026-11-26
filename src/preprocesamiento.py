"""
preprocesamiento.py
Funciones de limpieza y normalización de texto.
Extraídas del notebook de experimentación (puntos 3-4).
"""

import re
import html
import unicodedata


def normalizar_texto(texto: str) -> str:
    """
    Normaliza un mensaje SMS para clasificación.
    - Normaliza Unicode (NFKC) y convierte a minúsculas
    - Reemplaza URLs por 'token_url'
    - Reemplaza secuencias numéricas >= 4 dígitos por 'token_num'
    - Colapsa espacios múltiples
    """
    texto = unicodedata.normalize("NFKC", html.unescape(str(texto))).casefold()
    texto = re.sub(r"(?:https?://|www\.)\S+", " token_url ", texto)
    texto = re.sub(r"\b\d{4,}\b", " token_num ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def limpiar_dataframe(df):
    """
    Limpia un DataFrame con columnas 'text' y 'label'.
    - Elimina filas con texto nulo o etiqueta inválida
    - Elimina duplicados (por texto normalizado)
    - Agrega columna 'text_norm'

    Retorna: (df_limpio, auditoria_dict)
    """
    import pandas as pd

    auditoria = {"filas_originales": len(df)}

    df = df[["text", "label"]].copy()
    valido = df["text"].notna() & df["label"].isin([0, 1])
    auditoria["eliminados_invalidos"] = int((~valido).sum())
    df = df.loc[valido].copy()

    df["text_norm"] = df["text"].map(normalizar_texto)

    duplicados = df["text_norm"].duplicated()
    auditoria["eliminados_duplicados"] = int(duplicados.sum())
    df = df.loc[~duplicados].reset_index(drop=True)

    auditoria["filas_finales"] = len(df)
    return df, auditoria


def crear_vectorizador():
    """
    Crea el HashingVectorizer con la misma configuración del notebook.
    n_features=2^18, unigramas y bigramas, sin signo alternado, norma L2.
    """
    from sklearn.feature_extraction.text import HashingVectorizer

    return HashingVectorizer(
        n_features=2**18,
        ngram_range=(1, 2),
        alternate_sign=False,
        norm="l2",
        lowercase=False,
    )
