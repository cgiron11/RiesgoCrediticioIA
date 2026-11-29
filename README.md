# Proyecto de Riesgo Crediticio

Sistema de evaluación de riesgo crediticio que combina **machine learning**,
una **API REST** y un **agente LLM local** para evaluar solicitudes escritas en
lenguaje natural y devolver una decisión justificada.

---

## Descripción general

El usuario escribe una solicitud de crédito en lenguaje natural
(*"uso el 47% de mi cupo, debo 3.600 dólares, pago 45 días tarde…"*) y el
sistema:

1. **Extrae** las 10 características del modelo usando un LLM local (Ollama).
2. **Predice** el nivel de riesgo (`0=bajo`, `1=medio`, `2=alto`) con el mejor
   clasificador entrenado, servido por una API FastAPI.
3. **Aplica** una regla de negocio determinista según el nivel.
4. **Justifica** la decisión en texto natural, otra vez con el LLM.

Todo corre en local: ni datos ni llamadas salen de la máquina.

---

## Arquitectura

```
┌────────────────────────────────────────────────────────────────────────┐
│                     INTERFAZ GRADIO  (puerto 7860)                     │
│          agent/app_gradio.py  ·  Blocks / JSON / HTML / Markdown       │
└────────────────────────────────┬───────────────────────────────────────┘
                                 │  POST texto de la solicitud
                                 ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     AGENTE LLM  (agent/agent_logic.py)                 │
│                                                                        │
│  (1) EXTRAER ──► prompts.py::EXTRACTION_PROMPT ──► Ollama (qwen2.5-coder:3b)       │
│                  JSON con las 10 características                       │
│                                                                        │
│  (2) PREDICIR ─► POST http://localhost:8000/predict                    │
│                                                                        │
│  (3) DECIDIR ──► REGLAS_NEGOCIO:  low→aprobar /                       │
│                                medium→documentación / high→rechazar    │
│                                                                        │
│  (4) JUSTIFICAR ► prompts.py::JUSTIFICATION_PROMPT ─► Ollama (qwen2.5-coder:3b)    │
└────────────────────────────────┬───────────────────────────────────────┘
                                 │  10 características (JSON)
                                 ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     API FASTAPI  (puerto 8000)  ·  api/                │
│                                                                        │
│  routes/prediction.py ──► controllers/prediction.py                    │
│                                │ errores → HTTP 422/500                │
│                                ▼                                       │
│                         services/prediction.py                         │
│      vector (orden de columnas.joblib, categorías ya mapeadas)          │
│           → árbol → clase + probabilidades → top 3 factores             │
│                                │                                       │
│                                ▼                                       │
│                  api/models/artifacts.py  (carga perezosa)              │
│            modelo_riesgo.joblib · columnas.joblib ·                     │
│            importancias.joblib                                         │
└────────────────────────────────────────────────────────────────────────┘

Exportación de artefactos:  data/entrenamiento_riesgo.ipynb ──► data/train.csv
                                        │
                                        └──► models/{modelo_riesgo,columnas,importancias}.joblib
                                             models/metadata.json  ◄── src/train_model.py
                                                                      (prompts del agente)
```

### Capas de la API

| Capa | Carpeta | Responsabilidad |
|---|---|---|
| Contratos | `api/schemas/` | Modelos Pydantic (`CreditRequest`, `CreditResponse`, `HealthResponse`) |
| Acceso a datos | `api/models/` | Carga de artefactos (`ArtifactStore`) |
| Lógica | `api/services/` | Inferencia: vector → árbol → `top_factors` (valor + `weight_pct`) |
| Controladores | `api/controllers/` | Traducción de errores de negocio a HTTP |
| Rutas | `api/routes/` | Endpoints FastAPI (`/health`, `/predict`) |
| Entrada | `api/main.py` | `create_app()` → `app = create_app()` |

---

## Estructura del proyecto

```
proyecto-riesgo-crediticio/
├── README.md
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── data/
│   ├── entrenamiento_riesgo.ipynb  # notebook que entrena y exporta los artefactos
│   ├── train.csv                  # dataset con etiquetas
│   └── test.csv                   # 50.000 filas sin etiqueta
├── models/
│   ├── modelo_riesgo.joblib       # DecisionTreeClassifier (sin escalado)
│   ├── columnas.joblib            # orden exacto de las 10 columnas
│   ├── importancias.joblib        # feature_importances_ por columna
│   └── metadata.json              # características/rangos (prompts del agente)
├── src/
│   └── train_model.py             # experimento comparativo + metadata.json
├── api/
│   ├── main.py                    # create_app()
│   ├── schemas/                   # contratos Pydantic
│   ├── models/                    # artefactos de ML
│   ├── services/                  # lógica de predicción
│   ├── controllers/               # errores → HTTP
│   └── routes/                    # endpoints
├── agent/
│   ├── app_gradio.py              # interfaz de usuario
│   ├── agent_logic.py             # flujo del agente
│   ├── prompts.py                 # extracción + justificación
│   └── server.py                  # wrapper FastAPI opcional
└── docs/
    ├── Manual_Instalacion.md
    └── Manual_Usuario.md
```

---

## Dataset y características

| | |
|---|---|
| Origen | Kaggle — *Credit Score Classification* (Yashraj Mishra) |
| `data/train.csv` | 100.000 filas × 28 columnas, con `Credit_Score` |
| Tras limpieza | 83.318 filas (16.682 outliers eliminados por IQR) |
| Target | `Good→0 (bajo)`, `Standard→1 (medio)`, `Poor→2 (alto)` |

Las **10 características** del modelo (orden fijo en `models/columnas.joblib`):

| # | Característica | Tipo |
|---|---|---|
| 1 | `Credit_Utilization_Ratio` | numérica |
| 2 | `Outstanding_Debt` | numérica |
| 3 | `Interest_Rate` | numérica |
| 4 | `Num_Credit_Inquiries` | entero |
| 5 | `Delay_from_due_date` | entero |
| 6 | `Credit_Mix` | categórica ordinal |
| 7 | `Payment_of_Min_Amount` | categórica ordinal |
| 8 | `Credit_History_Age` | meses |
| 9 | `Num_of_Delayed_Payment` | entero |
| 10 | `Monthly_Inhand_Salary` | numérica |

---

## Métricas del modelo

Modelo desplegado en `models/modelo_riesgo.joblib`, exportado por
`data/entrenamiento_riesgo.ipynb`: split 80/20 estratificado (`random_state=42`),
`DecisionTreeClassifier(criterion='gini', max_depth=10)` **sin escalado**.

| Métrica (test) | Valor |
|---|---|
| Accuracy | **0.7100** |
| F1 weighted | **0.7144** |

Matriz de confusión (filas = real, columnas = predicho):

| | Pred 0 | Pred 1 | Pred 2 |
|---|---|---|---|
| Real 0 (Good) | 2205 | 782 | 74 |
| Real 1 (Standard) | 1502 | 6491 | 1083 |
| Real 2 (Poor) | 455 | 936 | 3136 |

Top 3 variables por `feature_importances_` — esto es exactamente lo que la API
devuelve en `top_factors`:

| Variable | Peso (`weight_pct`) |
|---|---|
| `Outstanding_Debt` | 39.19 % |
| `Credit_Mix` | 25.14 % |
| `Interest_Rate` | 14.27 % |

---

## Inicio rápido

1. Clona el repositorio, entra al directorio del proyecto y crea tu archivo de las variables de entorno a partir de la plantilla:
   ```bash
   git clone [https://github.com/cgiron11/RiesgoCrediticioIA.git](https://github.com/cgiron11/RiesgoCrediticioIA.git)
   cd RiesgoCrediticioIA
   cp .env.example .env

### Local

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5-coder:3b

uvicorn api.main:app --port 8000              # terminal 1: API → :8000
python agent/app_gradio.py                    # terminal 2: UI → :7860
```

> Los artefactos ya están en `models/` (exportados por
> `data/entrenamiento_riesgo.ipynb`). Opcional: `python src/train_model.py`
> regenera `metadata.json` y compara modelos — **sobrescribe**
> `models/modelo_riesgo.joblib`.

### Docker

```bash
ollama pull qwen2.5-coder:3b
docker compose up --build
# UI  → http://localhost:7860
# API → http://localhost:8000/docs
```

> **Nota:** si Ollama corre en el host, los contenedores necesitan verlo en
> `0.0.0.0:11434`. Ver paso 8.2 de
> [Manual de Instalación](docs/Manual_Instalacion.md).

---

## Documentación

| Documento | Contenido |
|---|---|
| [docs/Manual_Instalacion.md](docs/Manual_Instalacion.md) | Requisitos, entorno virtual, entrenamiento, API, Gradio, Docker, troubleshooting |
| [docs/Manual_Usuario.md](docs/Manual_Usuario.md) | Uso de la UI, las 10 variables, interpretación de resultados y errores |

---

## Variables de entorno

| Variable | Por defecto | Descripción |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Servidor Ollama |
| `OLLAMA_MODEL` | `qwen2.5-coder:3b` | Modelo LLM |
| `API_URL` | `http://localhost:8000` | API de predicción |
| `OLLAMA_TIMEOUT` | `180` | Timeout LLM (s) |
| `API_TIMEOUT` | `30` | Timeout API (s) |
| `GRADIO_SERVER_PORT` | `7860` | Puerto de la UI |
