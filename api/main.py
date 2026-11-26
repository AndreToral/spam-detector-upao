"""
main.py — API de detección de spam SMS
Plataforma: Render (render.com)

Endpoints:
  GET  /          → estado del servicio y versión del modelo
  GET  /health    → health-check para Render
  POST /predecir  → clasifica un mensaje SMS
  GET  /stats     → estadísticas de predicciones en vivo (monitoreo)
  GET  /logs      → últimas N predicciones registradas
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
