# Manual de Instalación

Guía paso a paso para montar el proyecto **desde cero**, tanto en local como con Docker.

---

## 1. Requisitos previos

| Requisito | Versión mínima | Comprobación |
|---|---|---|
| Python | 3.10+ (probado con 3.11 y 3.14) | `python3 --version` |
| Git | 2.x | `git --version` |
| Ollama | 0.4+ | `ollama --version` |
| Docker (opcional) | 24+ / Compose v2 | `docker compose version` |

### 1.1 Instalar Ollama y descargar el modelo

```bash
# Linux/macOS (instalador oficial)
curl -fsSL https://ollama.com/install.sh | sh

# Windows: descargar el instalador desde https://ollama.com/download

# Verificar que el servidor esté corriendo
ollama --version
```

Descarga el modelo del LLM utilizado por el agente:

```bash
ollama pull qwen2.5-coder:3b
```

Verifica que el modelo esté disponible:

```bash
ollama list        # debe aparecer qwen2.5-coder:3b:latest
curl http://localhost:11434/api/tags
```

> **Alternativa más ligera:** el proyecto también fue probado con
> `qwen2.5-coder:3b` (1.9 GB frente a los 2.2 GB de `qwen2.5-coder:3b`).
> Para usarlo: `ollama pull qwen2.5-coder:3b` y luego `export OLLAMA_MODEL=qwen2.5-coder:3b`.
> El modelo activo se controla **siempre** con la variable de entorno `OLLAMA_MODEL`.

---

## 2. Obtener el código

```bash
git clone https://github.com/cgiron11/RiesgoCrediticioIA.git
cd RiesgoCrediticioIA
cp .env.example .env
```

---

## 3. Crear el entorno virtual e instalar dependencias

```bash
# 3.1 Crear el entorno aislado
python3 -m venv .venv

# 3.2 Activarlo
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows

# 3.3 Actualizar pip e instalar dependencias
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` incluye: `pandas`, `numpy`, `scikit-learn`, `joblib`, `fastapi`,
`uvicorn[standard]`, `pydantic`, `gradio` y `requests`.

---

## 4. Artefactos del modelo

La API carga tres archivos de `models/`, exportados por el notebook
`data/entrenamiento_riesgo.ipynb`:

| Archivo | Contenido |
|---|---|
| `modelo_riesgo.joblib` | `DecisionTreeClassifier` (gini, `max_depth=10`), **sin escalado** |
| `columnas.joblib` | Orden exacto de las 10 características (`list(X.columns)`) |
| `importancias.joblib` | `feature_importances_` por columna (dict) |
| `metadata.json` | Características, rangos y métricas (la leen los prompts del agente) |

El árbol no necesita `scaler` ni `encoder`: las categorías llegan ya mapeadas,
igual que en el notebook:

- `Credit_Mix`: `0=Bad`, `1=Standard`, `2=Good`
- `Payment_of_Min_Amount`: `0=No`, `1=NM`, `2=Yes`

### 4.1 Recrear los artefactos desde el notebook

El notebook hace todo el pipeline (limpieza, parseo de `Credit_History_Age`,
imputación, mapeo de categorías y target, outliers IQR, split 80/20 con
`stratify=y`) y en sus últimas celdas exporta:

```python
joblib.dump(modelo, 'modelo_riesgo.joblib')
joblib.dump(list(X.columns), 'columnas.joblib')
joblib.dump(pd.Series(modelo.feature_importances_, index=X.columns).to_dict(),
            'importancias.joblib')
```

> Las celdas escriben en el directorio de trabajo: si ejecutas el notebook
> desde `data/`, copia los tres `.joblib` generados a `models/`.

### 4.2 Experimento opcional con `src/train_model.py`

```bash
python src/train_model.py
```

Compara `DecisionTree`, `KNeighbors` y `SVC(probability=True)` con
`StandardScaler`, y regenera `models/metadata.json` (rangos, descripciones y
categorías que usa el agente en sus prompts).

> ⚠ **Advertencia:** este script **sobrescribe** `models/modelo_riesgo.joblib`
> con su propio ganador. Si quieres conservar el árbol del notebook, copia
> antes los tres `.joblib` a otra carpeta.

> El dataset (`data/train.csv`) no viene en el repositorio por tamaño. Si no lo
> tienes, coloca el `train.csv` del dataset de Kaggle
> *Credit Score Classification* dentro de `data/` antes de entrenar.

---

## 5. Levantar la API FastAPI

```bash
# con el entorno virtual activado
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Comprobaciones:

```bash
curl http://localhost:8000/health
# {"status":"ok","model_loaded":true,"model_name":"DecisionTreeClassifier","n_features":10}

# Swagger UI (interfaz para probar a mano)
# → http://localhost:8000/docs
```

Ejemplo de predicción directa:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Credit_Utilization_Ratio":45,"Outstanding_Debt":2500,"Interest_Rate":28,
       "Num_Credit_Inquiries":9,"Delay_from_due_date":40,"Credit_Mix":"Bad",
       "Payment_of_Min_Amount":"Yes","Credit_History_Age":30,
       "Num_of_Delayed_Payment":18,"Monthly_Inhand_Salary":1500}'
```

---

## 6. Levantar la interfaz Gradio

En una **segunda terminal** (mismo entorno virtual):

```bash
python agent/app_gradio.py
```

Abre en el navegador: **http://127.0.0.1:7860**

> La API debe estar levantada primero: el agente llama a `http://localhost:8000/predict`.

---

## 7. Variables de entorno

| Variable | Por defecto | Descripción |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Servidor Ollama |
| `OLLAMA_MODEL` | `qwen2.5-coder:3b` | Modelo a usar |
| `API_URL` | `http://localhost:8000` | API de predicción |
| `OLLAMA_TIMEOUT` | `180` | Segundos máx. por llamada al LLM |
| `API_TIMEOUT` | `30` | Segundos máx. por llamada a la API |
| `GRADIO_SERVER_NAME` | `127.0.0.1` | Interfaz de red de Gradio |
| `GRADIO_SERVER_PORT` | `7860` | Puerto de Gradio |

```bash
export OLLAMA_MODEL=qwen2.5-coder:3b
export API_URL=http://localhost:8000
```

---

## 8. Todo con Docker Compose

### 8.1 Levantar

```bash
docker compose up --build
```

Esto levanta **dos servicios**:

| Servicio | Imagen | Puerto | Comando |
|---|---|---|---|
| `api` | `python:3.11-slim` | **8000** | `uvicorn api.main:app` |
| `agent` | `python:3.11-slim` | **7860** | `python agent/app_gradio.py` |

- La UI queda en **http://localhost:7860**
- La API queda en **http://localhost:8000** (`/docs`, `/health`)
- El agente dentro de Docker usa `http://api:8000/predict` (red interna de Compose)
- El agente usa Ollama del **host** vía `http://host.docker.internal:11434`
  (resuelto con `extra_hosts: host.docker.internal:host-gateway`)

### 8.2 Configuración necesaria: Ollama visible desde los contenedores

Por defecto Ollama solo escucha en `127.0.0.1`, y desde un contenedor ese
puerto **no** es accesible. Haz que escuche en todas las interfaces:

```bash
# Linux (systemd)
sudo systemctl edit ollama.service
```

Añade:

```ini
[Service]
Environment="OLLAMA_HOST=0.0.0.0:11434"
```

```bash
sudo systemctl restart ollama
curl http://localhost:11434/api/tags     # debe responder
```

### 8.3 Verificación

```bash
docker compose ps
curl http://localhost:8000/health        # API
curl -I http://localhost:7860            # Gradio (HTTP 200)
docker compose logs -f agent             # logs del agente
```

### 8.4 Comandos útiles

```bash
docker compose up -d --build             # arranque en segundo plano
docker compose down                      # parar y borrar contenedores
docker compose down --volumes            # además, borrar volúmenes
docker compose logs -f api agent         # ver logs combinados
API_PORT=8001 docker compose up          # si el 8000 está ocupado en tu máquina
```

---

## 9. Solución de problemas

| Síntoma | Causa probable | Solución |
|---|---|---|
| `No se pudo conectar a Ollama...` | Ollama parado | `ollama serve` |
| `El modelo 'qwen2.5-coder:3b' no existe` | Modelo no descargado | `ollama pull qwen2.5-coder:3b` |
| `No se pudo conectar a la API...` | API caída | `uvicorn api.main:app --port 8000` |
| `Faltan datos obligatorios...` | Prompt incompleto | Ver [Manual de Usuario](Manual_Usuario.md) |
| `HTTP 422` | Valor fuera de rango | Revisar tipos/límites en `/docs` |
| Contenedor `agent` sin conexión a Ollama | Ollama en loopback | apartado 8.2 |
| Puerto ocupado | Otro proceso en 8000/7860 | `API_PORT=8001` o `AGENT_PORT=7861` |
| Sin advertencias de Gradio | — | Gradio 6: `theme`/`css` van en `launch()` |
