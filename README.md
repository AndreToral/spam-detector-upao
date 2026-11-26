# Detector de Spam SMS — Grupo 2 UPAO

> **Universidad Privada Antenor Orrego | Machine Learning 2024**  
> Integrantes: Calderon, Salas Torres, Santillan, Rodríguez Toral, Rodríguez Ruiz, Trigoso Zarate

Clasificador de mensajes SMS en **spam / ham** con aprendizaje continuo.

---

## Estructura del proyecto

```
spam-detector/
├── src/                               ← Módulos Python reutilizables
│   ├── preprocesamiento.py            (normalización y limpieza de texto)
│   ├── entrenamiento.py               (entrena y serializa el modelo)
│   └── evaluacion.py                  (métricas y gráficas)
│
├── api/                               ← Backend → desplegado en Render
│   ├── main.py                        (FastAPI: /predecir, /stats, /logs)
│   ├── requirements.txt
│   └── modelo_desplegado/
│       ├── vectorizador.joblib        ← generado por src/entrenamiento.py
│       ├── clasificador.joblib
│       └── meta.json
│
├── frontend/                          ← Frontend → desplegado en Vercel
│   └── index.html                     (UI + dashboard de monitoreo en vivo)
│
├── render.yaml                        ← Config automática de Render
├── vercel.json                        ← Config automática de Vercel
└── README.md
```

---

## Configuración rápida

### 1. Instalar dependencias

```bash
pip install -r api/requirements.txt
pip install pandas scikit-learn joblib
```

### 2. Entrenar el modelo

```bash
# Coloca train.csv y test.csv en la carpeta datos/
python src/entrenamiento.py --train datos/train.csv --test datos/test.csv
```

Genera automáticamente `api/modelo_desplegado/*.joblib`.

### 3. Levantar la API localmente

```bash
cd api
uvicorn main:app --reload
# → http://localhost:8000
# → http://localhost:8000/docs  (documentación interactiva)
```

---

## Despliegue en producción

| Componente | Plataforma | URL |
|---|---|---|
| Backend (API) | Render | `https://spam-detector-api.onrender.com` |
| Frontend (UI) | Vercel | `https://spam-detector-upao.vercel.app` |

---

## Endpoints de la API

| Método | Endpoint | Descripción |
|---|---|---|
| GET  | `/`         | Estado del servicio y versión del modelo |
| GET  | `/health`   | Health-check para Render |
| POST | `/predecir` | Clasifica un SMS (`{"texto": "..."}`) |
| GET  | `/stats`    | Estadísticas en vivo (monitoreo) |
| GET  | `/logs`     | Últimas predicciones registradas |

---

## Tecnologías

- **Modelo:** Scikit-learn (Naive Bayes / Regresión Logística SGD)
- **API:** FastAPI + Uvicorn
- **Frontend:** HTML + CSS + JavaScript (vanilla)
- **Despliegue:** Render (backend) + Vercel (frontend)
