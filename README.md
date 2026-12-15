# Servicio de IA para el monitoreo de equipos industriales

Prototipo académico del caso integrador, parte 3. Procesa una imagen y una secuencia sintéticas con los modelos CNN y LSTM recuperados del Núcleo 2. Sus etiquetas y dos alertas se incorporan al sistema experto del Núcleo 3 para devolver una recomendación explicable. No se entrenan modelos al iniciar el servicio.

**Servicio publicado:** https://ia-industrial-n4.onrender.com  
**Salud:** https://ia-industrial-n4.onrender.com/salud  
**Documentación interactiva:** https://ia-industrial-n4.onrender.com/docs

## Arquitectura

```mermaid
flowchart TD
    A[Solicitud HTTP] --> B[CNN y LSTM]
    B --> C[Hechos con valores]
    A --> C
    C --> D[Motor y 13 reglas del N3]
    D --> E[Recomendación y explicación]
```

La CNN tiene entrada 32 × 32 × 1, 16 filtros y 65.729 parámetros. La LSTM recibe 10 × 3 valores, tiene 16 unidades y 1.297 parámetros. La DNN permanece como referencia comparativa y no se carga en el servicio. El umbral de ambas redes es 0,5. Se conservó la selección original: mayor F1 de validación; en empate, menor pérdida; después menor cantidad de parámetros. Las dos configuraciones iniciales tuvieron menor pérdida que las ajustadas, aunque empataron en F1.

## Archivos

| Archivo | Función |
|---|---|
| `main.py` | FastAPI, carga real de los modelos, validación y rutas |
| `motor.py` | Motor N3 con hechos verdaderos, falsos y desconocidos; prioridades y explicaciones |
| `cnn_seleccionada.keras` | CNN inicial seleccionada y entrenada en N2 |
| `lstm_seleccionada.keras` | LSTM inicial seleccionada y entrenada en N2 |
| `reglas_mejoradas.json` | Copia sin cambios de las 13 reglas del N3 |
| `requirements.txt` | Dependencias del servicio |
| `.python-version` | Python 3.13.18, igual a la exportación de los modelos |
| `render.yaml` | Configuración de Render con instancia gratuita y un proceso |
| `solicitud_prueba.json` | Ejemplo completo de solicitud sintética |
| `pruebas_servicio.py` | Pruebas locales y comprobaciones P1-P7 contra una URL real |
| `test_contrato.py` | Pruebas unitarias con dobles, separadas de la inferencia real |
| `metricas_prueba.json` | Métricas y matrices medidas sobre los modelos exportados |
| `comparacion_configuraciones.json` | Comparación real de las configuraciones con validación |
| `procedencia_publica.json` | Versiones, fecha, configuración y huellas de los componentes |

## Compatibilidad con la plantilla

La API se basa en el generador de la plantilla del curso. Se adaptó `motor.py` porque las reglas reales del N3 representan condiciones como pares `[hecho, valor]`, mientras el ejemplo de la plantilla utiliza proposiciones simples. Se mantienen sin modificar el JSON de reglas, sus prioridades y los pesos. Los pares se convierten a tuplas al cargar, conservando el significado.

Se conserva `None`/`null` como información desconocida y `false` como ausencia confirmada. La selección de una única ruta principal ocurre después del punto fijo. Una propuesta descartada por prioridad no se comunica como recomendación principal.

## Rutas y contrato

- `GET /salud`: HTTP 200 si los dos modelos y las reglas se cargaron. Informa versión del servicio, Python, TensorFlow y cantidad de reglas.
- `POST /predecir`: recibe `imagen`, `secuencia`, `alerta_temperatura` y `alerta_vibracion`.
- `GET /docs`: documentación interactiva generada por FastAPI.

`imagen` es una lista de 32 filas, 32 columnas y 1 canal. `secuencia` contiene 10 pasos de 3 variables. Todos los valores deben ser numéricos, finitos y pertenecer a [0,1]. Las alertas aceptan `true`, `false` o `null`, sin conversión de cadenas ni enteros a booleanos. No se aceptan campos adicionales. Una solicitud inválida devuelve HTTP 422 sin recomendación.

El ejemplo completo y ejecutable está en `solicitud_prueba.json`:

```bash
curl -X POST https://ia-industrial-n4.onrender.com/predecir \
  -H 'Content-Type: application/json' \
  --data-binary @solicitud_prueba.json
```

La respuesta incluye `clasificacion_cnn`, `clasificacion_lstm`, `puntuaciones`, `hechos`, `reglas_aplicadas`, `recomendacion`, `descripcion`, `explicacion`, `conflicto`, `reglas_no_evaluables` y `validacion`. Para dos etiquetas de posible anomalía y ambas alertas presentes, R01 y R02 respaldan `revision_prioritaria`. Los valores numéricos se obtienen del modelo al ejecutar; no se fijan como respuestas simuladas en la API.

### Ejemplo de respuesta HTTP 200

Fragmento de la respuesta realmente observada con `solicitud_prueba.json` durante la verificación local. La respuesta completa también contiene los hechos, las reglas aplicadas, el conflicto resuelto y las reglas no evaluables.

```json
{
  "clasificacion_cnn": "Posible anomalía",
  "clasificacion_lstm": "Posible anomalía",
  "puntuaciones": {
    "cnn": 0.9981805682182312,
    "lstm": 0.9913192391395569
  },
  "recomendacion": "revision_prioritaria",
  "descripcion": "Priorizar una revisión humana de las evidencias del escenario.",
  "explicacion": [
    "revision_prioritaria por R02",
    "  Condición: coincidencia_anomala = True",
    "  coincidencia_anomala por R01",
    "    Condición: cnn_resultado = 'Posible anomalía'",
    "    cnn_resultado = 'Posible anomalía' (hecho de entrada)",
    "    Condición: lstm_resultado = 'Posible anomalía'",
    "    lstm_resultado = 'Posible anomalía' (hecho de entrada)",
    "  Condición: alerta_temperatura = True",
    "  alerta_temperatura = True (hecho de entrada)",
    "  Condición: alerta_vibracion = True",
    "  alerta_vibracion = True (hecho de entrada)"
  ],
  "validacion": "Pendiente de validación técnica humana; datos sintéticos independientes."
}
```

Las puntuaciones corresponden a esa entrada sintética; no son riesgos físicos calibrados. Una entrada con dimensiones incorrectas produce HTTP 422 y un objeto `detail`, sin recomendación.

## Preparar y probar en Colab

Ejecutar la plantilla completada del N4. Antes de publicar, `probar_local()` comprueba /salud, predicción real y HTTP 422 para dimensiones incorrectas. La función guarda `evidencias_locales.json`. No confundir `test_contrato.py`, que usa dobles explícitos, con estas pruebas de TensorFlow.

Para ejecutar el servicio fuera de Colab:

```bash
python -m pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
```

## Despliegue gratuito en Render

1. Subir los archivos individuales del servicio a la raíz de un repositorio GitHub; incluir los archivos cuyo nombre empieza por punto. No subir el ZIP como sustituto del código.
2. Crear un Web Service con lenguaje Python 3, rama `main` e instancia **Free**.
3. Build Command: `pip install -r requirements.txt`.
4. Start Command: `uvicorn main:app --host 0.0.0.0 --port $PORT --workers 1`.
5. Health Check Path: `/salud`.
6. Mantener los tres límites de hilos del archivo `render.yaml` en 1. No contratar planes de pago.
7. Guardar la URL HTTPS, evidencia del estado del despliegue y registros de incidencias. Mantenerlo disponible hasta la evaluación.

El plan gratuito puede suspenderse por inactividad y demorar al reactivarse. El consumo real de TensorFlow debe comprobarse en los registros. Si aparece una restricción, documentar el error y acordar la alternativa con el tutor, conservando las pruebas de Colab. No declarar un despliegue exitoso hasta comprobar su estado y /salud.

## Pruebas de calidad

`probar_nube(url, referencia_local)` ejecuta disponibilidad, funcionamiento, coherencia Colab-nube, dos escenarios adicionales, cinco entradas inválidas, tres repeticiones y cinco mediciones de latencia. Son siete tipos de prueba y ocho filas por los dos escenarios P4. Las expectativas se registran antes de cada consulta. Las mediciones remotas incluyen Internet; las pruebas locales con TestClient no lo incluyen. Objetivo educativo de latencia: media caliente ≤ 5 s. Un fallo se registra como tal.

## Verificación del despliegue

Render Free, Ohio, 0,1 CPU y 512 MB RAM. El primer despliegue alcanzó estado operativo el 14 de diciembre de 2026 a las 21:56:56 GMT-5. La API utiliza el commit e9d63af9a89f9f61ee580c98c93885526270429e; el cliente de pruebas actualizado se conserva en 5a8f1b2122459f3abd45bdf10a42bf383acf03c9.

La ejecución final desde Colab (15 de diciembre de 2026, 02:59:39 UTC) cumplió las ocho filas de los siete tipos P1-P7. Cinco solicitudes posteriores al calentamiento: media 0,2618 s, mínimo 0,2062 s y máximo 0,3862 s. Estos tiempos incluyen Internet y describen esa ejecución; no son un compromiso de latencia permanente. Las etiquetas y la recomendación coincidieron entre Colab y Render. Cinco entradas inválidas recibieron 422 sin recomendación.

## Versiones y procedencia

Modelos exportados con TensorFlow 2.21.0, Keras 3.15.1 y Python 3.13.18. La carga utiliza `compile=False` y `safe_mode=True`. El archivo de procedencia contiene huellas SHA-256. Las métricas perfectas sobre 36 muestras sintéticas por modalidad no demuestran desempeño industrial. No se comparan directamente las cifras de LSTM con las de las redes de imágenes.

## Límites y mantenimiento

Las imágenes y secuencias son independientes. Asociarlas a un mismo equipo es ilustrativo. Las puntuaciones no están calibradas como riesgos reales. Las reglas y prioridades requieren revisión experta. El prototipo no implementa autenticación de usuarios, monitoreo de deriva ni un SLA de producción. No enviar datos reales, personales o sensibles a esta demostración. No guardar credenciales en el repositorio. Versionar cambios, revisar registros y retirar el servicio después de la calificación.

## Referencias

FastAPI. (s. f.). *Testing*. https://fastapi.tiangolo.com/tutorial/testing/

Render. (s. f.-a). *Deploy a FastAPI app*. https://render.com/docs/deploy-fastapi

Render. (s. f.-b). *Deploy for free*. https://render.com/docs/free

TensorFlow. (s. f.). *tf.keras.models.load_model*. https://www.tensorflow.org/api_docs/python/tf/keras/models/load_model
