# 🧠 Detección de Tumores Cerebrales con YOLO — Few-Shot Learning

> Proyecto final de Visión por Computadora · Escala large · Entrenamiento local con GPU

---

## 📌 ¿De qué trata el proyecto?

Este proyecto implementa un pipeline completo de **detección de tumores cerebrales**
usando modelos YOLO con **Few-Shot Learning**. La pregunta central es:

> ¿Es posible entrenar un detector médico robusto con tan solo 100–300 imágenes etiquetadas?

Para responderla, aprovechamos el conocimiento previo de modelos entrenados en COCO
y lo transferimos a una tarea de dominio especializado, comparando tres arquitecturas
YOLO distintas y tres tamaños de dataset de forma controlada y reproducible.

El entrenamiento se realizó **localmente con GPU** en escala `large`, superando las
limitaciones de Google Colab donde previamente solo era viable la escala `nano`.

---

## 🧪 Metodología

### Fase 1 — Transferencia de Pesos COCO

Las arquitecturas YOLOv8, YOLO11 y YOLO26 fueron extendidas con una capa **Identity**
al inicio de la red. Esto permite reutilizar los pesos pre-entrenados en COCO
desplazando los índices de cada capa en +1, preservando el conocimiento general
adquirido en millones de imágenes antes de ver una sola imagen médica.

### Fase 2 — Entrenamiento Few-Shot

Partiendo de los pesos transferidos, se entrena cada modelo con el dataset de tumores
cerebrales **congelando el backbone** (`freeze`), de modo que solo se actualizan las
capas finales de detección (head). Esto permite aprender la tarea específica con
pocas imágenes sin perder el conocimiento general.

### Subconjuntos Anidados Determinísticos

Para garantizar que los experimentos sean **reproducibles y comparables**, los
subsets de entrenamiento se construyen con subconjuntos anidados fijos:

- Las imágenes se ordenan **alfabéticamente** → mismo orden en cualquier sesión o máquina
- Se separan en *con tumor* (label no vacío) y *sin tumor* (label vacío)
- Cada subset respeta la **proporción real** del dataset entre ambas clases
- Los subsets son anidados: **100 ⊂ 200 ⊂ 300**

Esto permite atribuir diferencias de rendimiento a la cantidad de datos, no a la
aleatoriedad de la selección, a diferencia del parámetro `fraction` de Ultralytics.

### Arquitecturas evaluadas

| Arquitectura | Descripción |
|---|---|
| **YOLOv8** | Modelo base de referencia, ampliamente usado en detección de objetos |
| **YOLO11** | Versión más reciente de Ultralytics con mejoras en el backbone |
| **YOLO26** | Arquitectura más profunda, mayor capacidad de representación |

Cada una fue extendida con una capa Identity y entrenada en tres escalas de dataset
(100, 200 y 300 imágenes) para analizar el efecto de la cantidad de datos.

---

## 📁 Estructura del Proyecto

```
.
├── dataset/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── valid/
│   │   ├── images/
│   │   └── labels/
│   └── subsets/              # .txt y data.yaml por subset anidado
│       ├── train_100.txt
│       ├── data_100.yaml
│       ├── train_200.txt
│       ├── data_200.yaml
│       ├── train_300.txt
│       └── data_300.yaml
├── models/
│   ├── YOLOv8/
│   │   ├── yolov8.yaml
│   │   ├── yolov8Extended.yaml
│   │   ├── yolov8ExtendedFewShot.yaml
│   │   ├── yolov8l.pt                    # peso oficial (ignorado por git)
│   │   └── pesos_coco/weights/best.pt    # peso transferido (ignorado por git)
│   ├── YOLO11/
│   │   └── ...
│   └── YOLO26/
│       └── ...
├── resultados/               # Outputs de entrenamiento por modelo
├── runs/                     # Runs de Ultralytics
├── Detección de tumores.ipynb
└── README.md
```

> Los archivos `.pt` y las carpetas `dataset/`, `resultados/` y `runs/` están
> excluidos del repositorio por su tamaño. Ver `.gitignore`.

---

## ⚙️ Requisitos

```bash
pip install ultralytics pillow matplotlib pyyaml
```

- Python 3.10+
- GPU con CUDA compatible
- Dataset descargado desde Roboflow en formato YOLOv8

---

## 🚀 Cómo correrlo

**1. Clonar el repositorio y crear el entorno virtual**
```bash
git clone https://github.com/<usuario>/<repo>.git
cd <repo>
python -m venv venv
venv\Scripts\activate      # Windows
pip install ultralytics pillow matplotlib pyyaml
```

**2. Descargar el dataset**

Descarga el dataset desde Roboflow en formato YOLOv8 y colócalo en `dataset/`
respetando la estructura `train/images`, `train/labels`, `valid/images`, `valid/labels`.

**3. Ejecutar el notebook**

Abre `Detección de tumores.ipynb` y ejecuta las celdas en orden:

| Celda | Descripción |
|---|---|
| 1–3 | Instalación de dependencias y configuración de rutas |
| 4 | Verificación de GPU |
| 5 | Descarga del dataset desde Roboflow |
| 6 | Verificación de YAMLs |
| 7 | **Fase 1** — Transferencia de pesos COCO |
| 8 | Construcción de subconjuntos anidados |
| 9 | **Fase 2** — Entrenamiento Few-Shot |
| 10+ | Análisis de métricas, matriz de confusión e inferencia |

**4. Ajustar la escala del modelo** *(opcional)*

Cambia la variable `SCALE` en la celda 7 para experimentar con otras escalas:

```python
SCALE = 'l'   # n · s · m · l · x
```

---

## 📚 Referencias

- [Ultralytics YOLO](https://docs.ultralytics.com/)
- [Roboflow Brain Tumor Dataset](https://roboflow.com/)
- YOLO11 / YOLO26: arquitecturas extendidas con capa Identity para transferencia de pesos

---

*Proyecto final · Visión por Computadora*