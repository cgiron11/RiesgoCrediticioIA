# Manual de Usuario

Guía para usar el **Agente de Evaluación de Riesgo Crediticio** sin tocar código.

---

## 1. Acceso a la aplicación

1. Comprueba que el proceso del agente esté corriendo (ver [Manual de Instalación](Manual_Instalacion.md)).
2. Abre en el navegador: **http://127.0.0.1:7860**
3. Verás el título *"Agente de Evaluación de Riesgo Crediticio"* y una caja de texto.

> Si usaste Docker: **http://localhost:7860**.

---

## 2. Flujo de trabajo (4 pasos)

```
  1. Escribes la solicitud        3. Botón "Evaluar solicitud"
  2. (opcional) eliges ejemplo  ─────────────────────────────►
                                                              │
  ◄────────────────────────────────────────────────────────────┘
  4. Lees: Decisión · Justificación · JSON · Respuesta API
```

1. **Escribe en lenguaje natural** los datos del cliente en la caja
   *"Solicitud del cliente"*. No hace falta ningún formato: frases, una lista o
   un texto corrido sirven.
2. **Pulsa "Evaluar solicitud"** (o pulsa `Enter`).
3. **Espera** de 30 a 90 segundos: el agente hace dos llamadas a Ollama
   (extracción de datos y justificación) más una llamada a la API.
4. **Lee los resultados** en los cuatro bloques de abajo.

> **Atajo:** el acordeón *"Ejemplos precargados"* tiene tres perfiles listos
> (bajo, medio, alto). Haz clic en uno y se rellena la caja automáticamente.

---

## 3. Qué debe contener la solicitud

El modelo necesita exactamente **10 características**. Si falta alguna, el agente
te lo indica y no hace la predicción.

| # | Variable (inglés) | Qué es | Tipo | Ejemplo de frase |
|---|---|---|---|---|
| 1 | `Credit_Utilization_Ratio` | % del cupo usado | numérico 20.1–48.3 | *"uso el 35% de mi cupo"* |
| 2 | `Outstanding_Debt` | Deuda total en USD | numérico 0.2–4014 | *"debo 2.500 dólares"* |
| 3 | `Interest_Rate` | Tasa de interés anual | numérico 1–34 | *"me cobran una tasa del 28%"* |
| 4 | `Num_Credit_Inquiries` | Consultas al crédito | entero 0–17 | *"me consultaron 9 veces"* |
| 5 | `Delay_from_due_date` | Días de retraso | entero -5–55 | *"pago 40 días tarde"* |
| 6 | `Credit_Mix` | Mezcla de créditos | categórica: `Bad`, `Standard`, `Good` | *"mi mezcla es mala"* |
| 7 | `Payment_of_Min_Amount` | Paga solo el mínimo | categórica: `No`, `Yes`, `NM` | *"siempre pago el mínimo"* |
| 8 | `Credit_History_Age` | Antigüedad en meses | numérico 1–404 | *"llevo 150 meses de historial"* |
| 9 | `Num_of_Delayed_Payment` | Pagos atrasados | entero -3–28 | *"he tenido 18 pagos atrasados"* |
| 10 | `Monthly_Inhand_Salary` | Ingreso mensual neto | numérico 303–10739 | *"gano 3.800 dólares al mes netos"* |

**Reglas de conversión:**

- `Credit_Mix`: *mala* → `Bad`, *estándar* → `Standard`, *buena* → `Good`.
- `Payment_of_Min_Amount`: *"siempre/pago el mínimo"* → `Yes`; *"pago más del mínimo"* → `No`.
- Si la solicitud no menciona el mínimo, el agente marca el campo como
  faltante aunque lo haya inferido: en caso de confliclo **gana el dato explícito**.

### Ejemplo de solicitud completa

```
Solicito un crédito personal. Uso el 35% de mi cupo, debo 2.500 dólares,
me cobran una tasa de 28%, me consultaron el crédito 9 veces, pago 40 días
tarde, mi mezcla de crédito es mala, siempre pago el mínimo, llevo 30 meses
de historial, he tenido 18 pagos atrasados y gano 1.500 dólares al mes netos.
```

---

## 4. Interpretación de los resultados

### Bloque A — Decisión del Agente (cuadro de color)

| Color | Nivel | Código | Significado |
|---|---|---|---|
| 🟢 Verde | `low` | 0 | Riesgo bajo — perfil sólido |
| 🟠 Naranja | `medium` | 1 | Riesgo medio — requiere revisión |
| 🔴 Rojo | `high` | 2 | Riesgo alto — perfil crítico |
| 🟡 Amarillo | *Faltan datos* | — | No se pudo evaluar |

Dentro del cuadro verás también:

- **Nivel de riesgo** y su **código** interno (`0`, `1` o `2`).
- **Score**: probabilidad de la clase predicha (0–1). Cuanto más cercana a 1,
  más seguro está el modelo.

### Reglas de negocio aplicadas (decisión final)

| Nivel | Decisión devuelta |
|---|---|
| `low` (0) | **Aprobación**: "Aprobar solicitud con condiciones estándar." |
| `medium` (1) | **Revisión**: "Solicitar documentación adicional y evaluar nuevamente." |
| `high` (2) | **Rechazo**: "Rechazar solicitud y recomendar educación financiera." |

### Bloque B — Justificación Detallada

Texto generado por el LLM en lenguaje humano que **empieza siempre con la
etiqueta oficial** devuelta por la API (`Riesgo bajo`, `Riesgo medio` o
`Riesgo alto`), con como máximo **3 oraciones**, y cita únicamente:

- los **3 factores** de `top_factors` con su **peso porcentual**, y
- la **regla de negocio** aplicada.

Está prohibido mencionar otros niveles de riesgo o promedios/medias del
dataset, así que la explicación nunca se contradice con la decisión.
No es una plantilla: cada solicitud produce una redacción distinta.

### Bloque C — JSON extraído (acordeón técnico)

```json
{
  "status": "ok",
  "datos_extraidos": { "...": "las 10 características ya convertidas a valores" },
  "missing_fields": [],
  "advertencias": []
}
```

Útil para comprobar **qué entendió** el LLM de tu texto. Si un número salió
mal, corrígelo en la solicitud y vuelve a evaluar.

### Bloque D — Respuesta cruda de la API

El JSON tal cual lo devuelve `POST /predict`:

```json
{
  "risk_code": 2,
  "risk_level": "high",
  "score": 0.7723,
  "top_factors": [
    { "feature": "Outstanding_Debt", "value": 2500, "weight_pct": 39.17 },
    { "feature": "Credit_Mix", "value": "Bad", "weight_pct": 25.16 },
    { "feature": "Interest_Rate", "value": 28, "weight_pct": 14.28 }
  ]
}
```

`top_factors` son las **3 variables con mayor peso** (`feature_importances_`)
del árbol de decisión:

- `feature` → nombre de la variable.
- `value` → **valor real** que aportó el cliente (las categorías se muestran tal
  cual: `Bad`, `Standard`, `Good` / `No`, `NM`, `Yes`).
- `weight_pct` → **peso porcentual** de esa variable dentro del modelo (%).

---

## 5. Situaciones de error y cómo resolverlas

| Mensaje | Qué ocurre | Qué hacer |
|---|---|---|
| *"Faltan datos obligatorios: …"* | El LLM no encontró alguna de las 10 variables | Reescribir la solicitud incluyendo los campos listados y volver a evaluar |
| *"No se pudo conectar a Ollama…"* | Ollama no está corriendo o el modelo no existe | Ver paso 1.1 del [Manual de Instalación](Manual_Instalacion.md) |
| *"No se pudo conectar a la API…"* | La API FastAPI no está levantada | Arrancar `uvicorn api.main:app --port 8000` |
| *"Error en la inferencia"* | Artefactos del modelo ausentes o corruptos | Regenerarlos desde el notebook (paso 4 del [Manual de Instalación](Manual_Instalacion.md)) |
| *"HTTP 422"* | Valor fuera de rango o tipo incorrecto | Revisar los límites de la tabla 3 o probar en `/docs` |
| Pantalla vacía / sin respuesta | Primera llamada lenta | Esperar: el LLM tarda 30–90 s por solicitud |

> Los errores **nunca rompen la interfaz**: el cuadro de decisión se vuelve rojo
> con el motivo, y el JSON técnico muestra el detalle completo.

---

## 6. Acceso alternativo a la API (para desarrolladores)

La misma lógica está expuesta en REST:

| Método | Ruta | Descripción |
|---|---|---|
| `GET` | `/health` | Estado del modelo cargado |
| `POST` | `/predict` | Predicción a partir de las 10 características |
| `GET` | `/docs` | Swagger UI para probar a mano |

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Credit_Utilization_Ratio":35,"Outstanding_Debt":2500,"Interest_Rate":28,
       "Num_Credit_Inquiries":9,"Delay_from_due_date":40,"Credit_Mix":"Bad",
       "Payment_of_Min_Amount":"Yes","Credit_History_Age":30,
       "Num_of_Delayed_Payment":18,"Monthly_Inhand_Salary":1500}'
```
