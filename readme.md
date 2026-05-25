# 🧠 Detección de Tumores Cerebrales con YOLO — Few-Shot Learning

> Proyecto final de Visión por Computadora · Escala large · Entrenamiento local con GPU

---

## 📌 Descripción

Este proyecto implementa un pipeline completo de **detección de tumores cerebrales** usando modelos YOLO con **Few-Shot Learning** y transferencia de pesos pre-entrenados en COCO. El objetivo es evaluar si es posible obtener un detector médico robusto con tan solo 100–300 imágenes etiquetadas, aprovechando el conocimiento previo de modelos entrenados en grandes datasets.

El entrenamiento se realizó **localmente con GPU** en escala `large`, superando las limitaciones de Google Colab donde previamente solo era viable la escala `nano`.

---

## 🏗️ Arquitectura del Pipeline

```
Dataset (Roboflow)
        │
        ▼
Transferencia de Pesos COCO          ← Fase 1
  ├── YOLOv8l  →  models/YOLOv8/pesos_coco/
  ├── YOLO11l  →  models/YOLO11/pesos_coco/
  └── YOLO26l  →  models/YOLO26/pesos_coco/
        │
        ▼
Entrenamiento Few-Shot               ← Fase 2
  ├── 100 imágenes (freeze backbone)
  ├── 200 imágenes (freeze backbone)
  └── 300 imágenes (freeze backbone)
        │
        ▼
Evaluación & Inferencia
  └── Modelo ganador: YOLO11 Large · 300 imgs
```

---

## 📊 Resultados

### Métricas Finales (última época)

| Modelo | Precisión | Recall | mAP50 | mAP50-95 |
|--------|-----------|--------|-------|----------|
| YOLOv8 · 100 imgs | 0.770 | 0.596 | 0.679 | 0.432 |
| YOLOv8 · 200 imgs | 0.898 | 0.734 | 0.840 | 0.569 |
| YOLOv8 · 300 imgs | **0.917** | 0.704 | **0.858** | **0.588** |
| YOLO11 · 100 imgs | 0.717 | 0.638 | 0.714 | 0.433 |
| YOLO11 · 200 imgs | 0.716 | 0.692 | 0.796 | 0.505 |
| YOLO11 · 300 imgs | 0.726 | **0.762** | 0.809 | 0.541 |
| YOLO26 · 100 imgs | 0.716 | 0.563 | 0.591 | 0.297 |
| YOLO26 · 200 imgs | 0.745 | 0.713 | 0.795 | 0.475 |
| YOLO26 · 300 imgs | 0.653 | 0.777 | 0.766 | 0.508 |

### Comparación Nano vs Large (300 imágenes · mAP50)

| Modelo | Nano | Large | Mejora |
|--------|------|-------|--------|
| YOLOv8 | 0.595 | 0.858 | +26.3% |
| YOLO11 | 0.628 | 0.809 | +28.8% |
| YOLO26 | 0.438 | 0.766 | +74.9% |

---

## 🥇 Modelo Ganador

**YOLO11 Large · 300 imágenes**

Aunque YOLOv8 obtiene el mayor mAP50 (0.858), YOLO11 fue seleccionado como modelo ganador por tener el **mejor recall (0.762)** del grupo. En detección de tumores, un falso negativo —tumor no detectado— tiene consecuencias clínicas graves, por lo que el recall es la métrica prioritaria.

### Matriz de Confusión

| | Predicho: positive | Predicho: background |
|---|---|---|
| **Real: positive** | 88 ✅ | 6 ❌ |
| **Real: background** | 87 ⚠️ | 0 |

- **Recall en positivos: 0.94** — detecta 9 de cada 10 tumores reales.
- **Falsos positivos: 87** — el modelo es muy sensible; tiende a detectar tumores donde no los hay. Subir el umbral de confianza reduce este comportamiento.

---

## 📁 Estructura del Proyecto

```
.
├── dataset/                  # Imágenes y etiquetas (Roboflow)
├── models/
│   ├── YOLOv8/
│   │   ├── yolov8.yaml
│   │   ├── yolov8Extended.yaml
│   │   ├── yolov8ExtendedFewShot.yaml
│   │   ├── yolov8l.pt
│   │   └── pesos_coco/weights/best.pt
│   ├── YOLO11/
│   │   └── ...
│   └── YOLO26/
│       └── ...
├── resultados/               # Outputs de entrenamiento por modelo
├── runs/                     # Runs de Ultralytics
├── Detección de tumores.ipynb
└── README.md
```

---

## ⚙️ Requisitos

```bash
pip install ultralytics pillow matplotlib pyyaml
```

- Python 3.10+
- CUDA compatible (entrenado con GPU local)
- Dataset descargado desde Roboflow en formato YOLOv8

---

## 🚀 Uso

1. Clona el repositorio y activa tu entorno virtual.
2. Descarga el dataset desde Roboflow y colócalo en `dataset/`.
3. Ejecuta el notebook celda por celda:
   - **Celda 6** — Transferencia de pesos COCO → `models/<version>/pesos_coco/`
   - **Celda 7** — Entrenamiento Few-Shot con 100 / 200 / 300 imágenes
   - **Celda 8+** — Evaluación, matriz de confusión e inferencia

Cambia la variable `SCALE` en la celda 6 para experimentar con otras escalas (`n`, `s`, `m`, `l`, `x`).

---

## 📚 Referencias

- [Ultralytics YOLO](https://docs.ultralytics.com/)
- [Roboflow Brain Tumor Dataset](https://roboflow.com/)
- YOLO11 / YOLO26: arquitecturas extendidas con capa Identity para transferencia de pesos

---

*Proyecto final · Visión por Computadora*