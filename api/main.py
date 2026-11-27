"""
main.py — API de detección de spam SMS
Plataforma: Render (render.com)

Endpoints:
  GET  /                 → estado del servicio y versión del modelo
  GET  /health           → health-check para Render
  POST /predecir         → clasifica un mensaje SMS
  GET  /stats            → estadísticas de predicciones en vivo (monitoreo)
  GET  /logs             → últimas N predicciones registradas
  POST /feedback         → registra una corrección del usuario (canal de retroalimentación)
  GET  /feedback/stats   → resumen del buffer de feedback acumulado
  GET  /feedback/export  → exporta todo el feedback para reentrenamiento externo
"""

import json
import time
import collections
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
import re, html, unicodedata

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ─────────────────── Rutas ───────────────────────────────────
BASE       = Path(__file__).parent
DIR_MODELO = BASE / "modelo_desplegado"

# ─────────────────── Normalización ───────────────────────────
def normalizar_texto(texto: str) -> str:
    texto = unicodedata.normalize("NFKC", html.unescape(str(texto))).casefold()
    texto = re.sub(r"(?:https?://|www\.)\S+", " token_url ", texto)
    texto = re.sub(r"\b\d{4,}\b", " token_num ", texto)
    return re.sub(r"\s+", " ", texto).strip()

# ─────────────────── Estado global ───────────────────────────
state: dict = {}

# Cola circular para los últimos 200 registros (monitoreo en vivo)
MAX_LOGS = 200
logs_recientes: collections.deque = collections.deque(maxlen=MAX_LOGS)

# Contadores acumulados (se reinician si Render reinicia el servidor)
contadores = {
    "total":    0,
    "spam":     0,
    "ham":      0,
    "inicio":   None,          # timestamp de primer uso
}

# ── Buffer de feedback (aprendizaje continuo) ──────────────────────────────
# Estrategia: reentrenamiento completo (demostrado superior al partial_fit en
# los experimentos de la sección 6.6 del notebook).
# El buffer acumula correcciones del usuario. Cuando lleguen suficientes,
# el equipo las descarga via /feedback/export, corre src/reentrenamiento.py
# con los datos originales + feedback, y sube los nuevos .joblib a GitHub →
# Render redespliega automáticamente.
MAX_FEEDBACK = 500
feedback_buffer: collections.deque = collections.deque(maxlen=MAX_FEEDBACK)

# Umbral sugerido para disparar un reentrenamiento
UMBRAL_REENTRENAMIENTO = 50

# ─────────────────── Lifespan ────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    state["vectorizador"] = joblib.load(DIR_MODELO / "vectorizador.joblib")
    state["clasificador"] = joblib.load(DIR_MODELO / "clasificador.joblib")
    with open(DIR_MODELO / "meta.json", encoding="utf-8") as f:
        state["meta"] = json.load(f)
    contadores["inicio"] = time.time()
    print(f"✓ Modelo cargado: {state['meta']['modelo']} | F1={state['meta']['f1_spam']}")
    yield
    state.clear()

# ─────────────────── App ─────────────────────────────────────
app = FastAPI(
    title="Detector de Spam SMS — Grupo 2 UPAO",
    description="API de clasificación de mensajes SMS como spam o ham, con monitoreo en vivo.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # En producción: URL exacta de Vercel
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# ─────────────────── Esquemas ─────────────────────────────────
class PeticionTexto(BaseModel):
    texto: str
    model_config = {
        "json_schema_extra": {
            "example": {"texto": "¡Has ganado un premio! Llame al 09050000327"}
        }
    }

class RespuestaPrediccion(BaseModel):
    texto_original:    str
    texto_normalizado: str
    prediccion:        str      # "spam" | "ham"
    probabilidad_spam: float
    probabilidad_ham:  float
    umbral:            float
    confianza:         str      # "alta" | "media" | "baja"


class PeticionFeedback(BaseModel):
    """Corrección enviada por el usuario tras ver una predicción."""
    texto:             str      # mensaje original analizado
    etiqueta_correcta: str      # "spam" | "ham"
    prediccion_modelo: Optional[str] = None  # lo que dijo el modelo (opcional)
    model_config = {
        "json_schema_extra": {
            "example": {
                "texto": "Felicitaciones, has ganado un premio",
                "etiqueta_correcta": "spam",
                "prediccion_modelo": "ham",
            }
        }
    }

# ─────────────────── Endpoints ───────────────────────────────

@app.get("/", tags=["Estado"])
def estado():
    """Estado del servicio y metadatos de la versión del modelo."""
    uptime_s = int(time.time() - contadores["inicio"]) if contadores["inicio"] else 0
    return {
        "estado":      "activo",
        "servicio":    "Detector de Spam SMS",
        "grupo":       "Grupo 2 — Machine Learning UPAO",
        "uptime_seg":  uptime_s,
        **state.get("meta", {}),
    }


@app.get("/health", tags=["Estado"])
def health():
    """Health-check para Render."""
    return {"ok": True}


@app.post("/predecir", response_model=RespuestaPrediccion, tags=["Predicción"])
def predecir(peticion: PeticionTexto):
    """
    Clasifica un mensaje SMS como **spam** o **ham**.
    - `texto`: el mensaje a analizar (mínimo 2 caracteres).
    """
    if len(peticion.texto.strip()) < 2:
        raise HTTPException(status_code=422, detail="El texto es demasiado corto.")

    texto_norm = normalizar_texto(peticion.texto)
    vec  = state["vectorizador"]
    clf  = state["clasificador"]
    meta = state["meta"]

    X      = vec.transform([texto_norm])
    prob   = clf.predict_proba(X)[0]
    p_spam = float(prob[1])
    p_ham  = float(prob[0])
    umbral = meta.get("umbral_decision", 0.5)
    pred   = "spam" if p_spam >= umbral else "ham"

    # Nivel de confianza
    dist = abs(p_spam - umbral)
    confianza = "alta" if dist >= 0.35 else ("media" if dist >= 0.15 else "baja")

    # ── Registrar en log de monitoreo ──
    registro = {
        "ts":          time.time(),
        "prediccion":  pred,
        "prob_spam":   round(p_spam, 4),
        "confianza":   confianza,
        "largo_texto": len(peticion.texto),
    }
    logs_recientes.append(registro)
    contadores["total"] += 1
    contadores["spam"]  += int(pred == "spam")
    contadores["ham"]   += int(pred == "ham")

    return RespuestaPrediccion(
        texto_original    = peticion.texto,
        texto_normalizado = texto_norm,
        prediccion        = pred,
        probabilidad_spam = round(p_spam, 4),
        probabilidad_ham  = round(p_ham,  4),
        umbral            = umbral,
        confianza         = confianza,
    )


@app.get("/stats", tags=["Monitoreo"])
def estadisticas():
    """
    Estadísticas de predicciones en vivo desde que el servidor está activo.
    Usado por el dashboard de monitoreo del frontend.
    """
    total = contadores["total"]
    spam  = contadores["spam"]
    ham   = contadores["ham"]

    # Confianza de los últimos 50 registros
    ultimos = list(logs_recientes)[-50:] if logs_recientes else []
    confianza_counts = {"alta": 0, "media": 0, "baja": 0}
    for r in ultimos:
        confianza_counts[r["confianza"]] = confianza_counts.get(r["confianza"], 0) + 1

    # Probabilidad media de spam en los últimos 50
    prob_media = (
        round(sum(r["prob_spam"] for r in ultimos) / len(ultimos), 4)
        if ultimos else None
    )

    uptime_s = int(time.time() - contadores["inicio"]) if contadores["inicio"] else 0

    return {
        "total_predicciones":  total,
        "spam_detectado":      spam,
        "ham_detectado":       ham,
        "pct_spam":            round(spam / total * 100, 1) if total else 0,
        "pct_ham":             round(ham  / total * 100, 1) if total else 0,
        "prob_spam_media":     prob_media,
        "confianza_ultimos50": confianza_counts,
        "uptime_seg":          uptime_s,
        "modelo":              state.get("meta", {}).get("modelo", "—"),
        "f1_spam_entrenamiento": state.get("meta", {}).get("f1_spam", None),
    }


@app.get("/logs", tags=["Monitoreo"])
def ultimos_logs(n: int = Query(default=10, ge=1, le=MAX_LOGS)):
    """
    Devuelve las últimas N predicciones registradas (máx. 200).
    Usado por el dashboard para mostrar el historial reciente.
    """
    registros = list(logs_recientes)[-n:]
    # Convertir timestamps a strings legibles
    for r in registros:
        import datetime
        r["hora"] = datetime.datetime.fromtimestamp(r["ts"]).strftime("%H:%M:%S")
    return {"total_en_buffer": len(logs_recientes), "registros": registros}


# ─────────────────── Feedback (aprendizaje continuo) ─────────────────────

@app.post("/feedback", tags=["Aprendizaje continuo"])
def recibir_feedback(fb: PeticionFeedback):
    """
    Canal de retroalimentación del usuario.

    Almacena la corrección en el buffer en memoria.
    Cuando el buffer supere el umbral (UMBRAL_REENTRENAMIENTO),
    el equipo descarga los datos vía /feedback/export, ejecuta
    src/reentrenamiento.py y sube los nuevos modelos a GitHub
    para que Render redesplieguetomáticamente.

    Estrategia elegida: **reentrenamiento completo** (demostrado
    superior al aprendizaje incremental con partial_fit en la
    sección 6.6 del notebook de experimentación).
    """
    if fb.etiqueta_correcta not in ("spam", "ham"):
        raise HTTPException(
            status_code=422,
            detail="etiqueta_correcta debe ser 'spam' o 'ham'.",
        )

    registro = {
        "ts":                time.time(),
        "texto":             fb.texto.strip(),
        "etiqueta_correcta": fb.etiqueta_correcta,
        "prediccion_modelo": fb.prediccion_modelo,
        "es_correccion":     fb.prediccion_modelo is not None
                             and fb.prediccion_modelo != fb.etiqueta_correcta,
    }
    feedback_buffer.append(registro)

    n = len(feedback_buffer)
    necesita_retrain = n >= UMBRAL_REENTRENAMIENTO

    return {
        "ok":                   True,
        "feedback_acumulado":   n,
        "umbral_reentrenamiento": UMBRAL_REENTRENAMIENTO,
        "reentrenamiento_sugerido": necesita_retrain,
        "mensaje": (
            f"⚠️ Se recomienda reentrenar: {n}/{UMBRAL_REENTRENAMIENTO} correcciones acumuladas."
            if necesita_retrain
            else f"Feedback registrado ({n}/{UMBRAL_REENTRENAMIENTO})."
        ),
    }


@app.get("/feedback/stats", tags=["Aprendizaje continuo"])
def stats_feedback():
    """
    Resumen del buffer de feedback: cuántos hay, cuántas son
    correcciones reales (el modelo se equivocó) y si ya es
    hora de reentrenar.
    """
    buf = list(feedback_buffer)
    total  = len(buf)
    correcciones = sum(1 for r in buf if r.get("es_correccion"))
    spam_fb = sum(1 for r in buf if r["etiqueta_correcta"] == "spam")
    ham_fb  = sum(1 for r in buf if r["etiqueta_correcta"] == "ham")

    return {
        "feedback_total":           total,
        "correcciones_reales":      correcciones,   # modelo se equivocó
        "confirmaciones":           total - correcciones,
        "feedback_spam":            spam_fb,
        "feedback_ham":             ham_fb,
        "umbral_reentrenamiento":   UMBRAL_REENTRENAMIENTO,
        "reentrenamiento_sugerido": total >= UMBRAL_REENTRENAMIENTO,
    }


@app.get("/feedback/export", tags=["Aprendizaje continuo"])
def exportar_feedback():
    """
    Exporta todo el buffer de feedback como JSON.
    Úsalo para descargar los datos, ejecutar src/reentrenamiento.py
    localmente y subir los nuevos .joblib a GitHub.
    """
    buf = list(feedback_buffer)
    return {
        "total":    len(buf),
        "registros": buf,
    }
