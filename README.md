<div align="center">

# 🌌 GalaxIA

**Clasificador de galaxias con redes neuronales en PyTorch: 23 modelos, desde una red densa con sigmoides hasta una CNN con *transfer learning*, compitiendo con fotos reales de telescopio.**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Licencia MIT](https://img.shields.io/badge/licencia-MIT-2ea44f)](LICENSE)
[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Enrickq/GalaxIA/blob/main/GalaxIA.ipynb)

<img src="resultados/figuras/mosaico_galaxias.jpg" width="760" alt="Mosaico con 7 galaxias de cada una de las 7 clases">

</div>

> **In English.** GalaxIA is coursework for *Fundamentals of Intelligent Systems* at ULPGC. It pits 23 neural networks against real telescope images from **Galaxy10 DECaLS** (7 morphology classes, 700 images). The best model, **EfficientNet-B0 fine-tuned with test-time augmentation, reaches 78.1% test accuracy**; the best network trained from scratch (a 4-layer CNN with BatchNorm, global average pooling, dropout and augmentation) reaches 74.3% on validation. The notebook also documents a BatchNorm-momentum pitfall, shows with repeated seeds that gaps under ~6 points are noise, compares cross-entropy with MSE (cross-entropy wins every time, by 15 points with SGD) and uses Grad-CAM to check that the network looks at discs, spiral arms and merging nuclei. The rest of this README is in Spanish.

## ✨ Resultados

| | Modelo | Validación | Test |
|---|---|---:|---:|
| ⭐ **Mejor modelo** | **T2** · EfficientNet-B0 + ajuste fino + predicción por giros (TTA) | 79,0 % | **78,1 %** |
| 🥇 **Mejor red propia** (desde cero) | **M10** · CNN de 4 capas + BatchNorm + GAP + *dropout* + aumento de datos | 74,3 % | **61,9 %** |
| 📈 **Misma red con más datos** | **D2** · M10 con 270 imágenes por clase | 80,0 % | **76,2 %** |
| 🎲 Azar | — | 14,3 % | 14,3 % |

<p align="center"><img src="resultados/figuras/comparativa_modelos.png" width="820" alt="Precisión en validación y test de los 26 entrenamientos"></p>

### Lo que hemos aprendido

1. **Las gráficas de entrenamiento lo explican casi todo.** Viendo la pérdida y la precisión de entrenamiento y validación época a época se distingue un modelo que no aprende, uno que memoriza y uno que entrena de forma sana. El *early stopping* corta en la cima de la validación.
2. **Las convoluciones necesitan regularización.** Una CNN sin regularizar sobreajusta (99 % en entrenamiento, 40 % en validación) y apenas supera a una red densa (29-39 %).
3. **La sigmoide no sirve en las capas ocultas.** Con sigmoides, la CNN (M05) se queda en el azar por el desvanecimiento del gradiente.
4. **🪤 La trampa de BatchNorm.** Con `momentum=0.01` (el 0,99 que Keras usa por defecto, escrito a la manera de PyTorch), la validación tarda unas 35 épocas en despegar. Si el *early stopping* la corta antes, el modelo parece inútil.
5. **Regularización, aumento de datos y profundidad.** BatchNorm + *Global Average Pooling* + *dropout* llegan al 54 %. El aumento de datos (giros y volteos: una galaxia no tiene "arriba") elimina el sobreajuste, y con 4 capas llegamos al **74 %** en validación.
6. **Con pocos datos hay mucho ruido.** La misma red con otra semilla varía ±6 puntos, así que las diferencias pequeñas entre hiperparámetros no son concluyentes.
7. **📐 La entropía cruzada gana al error cuadrático** en las cuatro comparaciones del experimento; con SGD, por 15 puntos.
8. **Transfer learning + TTA.** EfficientNet-B0 llega al 75 % en test, y al **78 %** si cada galaxia se clasifica en sus 8 orientaciones y se promedia.
9. **📈 Más datos ganan a más capas.** Con 270 imágenes por clase, la misma red propia pasa del 62 % al **76 %** en test.

## 📋 La práctica

| Lo que pide el enunciado | Dónde está en el cuaderno |
|---|---|
| *Dataset* de 4 a 7 clases, con al menos 20 imágenes de entrenamiento y 5 de validación por clase | 7 clases con 70 de entrenamiento, 15 de validación y 15 de test cada una |
| Entrenar la red y ver la evolución del *accuracy* de entrenamiento y validación con el diccionario `history` | Gráficas de pérdida y precisión de cada modelo, dibujadas en directo durante el entrenamiento y con el punto de corte marcado |
| *Data augmentation* sobre el conjunto de entrenamiento | `RandomHorizontalFlip`, `RandomVerticalFlip` y `RandomRotation` desde el modelo M08 |
| Probar distintas configuraciones de hiperparámetros y escoger la mejor | 23 modelos (+3 repeticiones con otras semillas) y selección automática del mejor por validación |
| Explicar cómo y por qué funciona la entropía cruzada (`nn.CrossEntropyLoss`) | Sección 5: teoría, comprobación numérica, gradientes y experimento frente al MSE |

El código sigue la estructura vista en clase: `ImageFolder` + `transforms.v2` + `DataLoader`, funciones `run_epoch` y `fit` con el diccionario `history`, *early stopping* que recupera los mejores pesos con `copy.deepcopy(model.state_dict())` y guardado con `torch.save(model.state_dict(), ...)`.

## 📉 Cómo leer las gráficas: ¿cuándo parar de entrenar?

Cada modelo dibuja, mientras entrena, su **pérdida** y su **precisión** en entrenamiento y validación:

- **La pérdida** solo tiene sentido comparada consigo misma a lo largo de las épocas. Lo normal es que baje, y cuando se aplana, la red ya no da más de sí.
- **La validación** suele quedarse por debajo del entrenamiento, porque son imágenes que la red nunca ha visto.
- **Si la validación deja de subir y empieza a empeorar mientras el entrenamiento sigue mejorando, hay sobreajuste.** La red ajusta tanto sus fronteras de decisión a las imágenes de entrenamiento que pierde capacidad de generalización. El punto ideal para cortar es **la cima de la validación**, y eso es lo que hace nuestro *early stopping* (la línea vertical).

<p align="center"><img src="resultados/figuras/sobreajuste.png" width="820" alt="M04 sobreajusta y M10 entrena de forma sana"></p>

- **M04 (arriba)** memoriza: su pérdida de entrenamiento llega a cero mientras la de validación sube de 2 a 6, y la precisión de validación se estanca en el 40 %.
- **M10 (abajo)** entrena de forma sana: las curvas van juntas unas 80 épocas, y el corte llega justo cuando la validación deja de mejorar.

<details>
<summary><b>Curvas de los 26 entrenamientos (precisión y pérdida)</b></summary>
<br>
<img src="resultados/figuras/curvas_aprendizaje.png" alt="Curvas de precisión de los 26 entrenamientos">
<img src="resultados/figuras/curvas_perdida.png" alt="Curvas de pérdida de los 26 entrenamientos">
</details>

## 🔭 El problema

Las galaxias tienen formas muy distintas: bolas rojizas sin estructura, espirales con brazos, discos vistos de canto o parejas que están chocando. Esa **morfología** cuenta su historia: las elípticas son viejas y ya no forman estrellas, las espirales siguen activas y las fusiones son galaxias en plena transformación. Clasificarlas a mano es tan costoso que el proyecto [Galaxy Zoo](https://www.zooniverse.org/projects/zookeeper/galaxy-zoo) ha necesitado a cientos de miles de voluntarios.

## 🗂️ Los datos

Subconjunto de **[Galaxy10 DECaLS](https://astronn.readthedocs.io/en/latest/galaxy10.html)**: 17.736 galaxias fotografiadas por los telescopios del *DESI Legacy Imaging Surveys* y etiquetadas por los voluntarios de Galaxy Zoo. Nos quedamos con **7 clases** que recorren la secuencia de Hubble y con **100 imágenes por clase**.

| Clase | Qué la distingue |
|---|---|
| **Elíptica redonda** | Bola de estrellas viejas, rojiza y sin estructura |
| **Elíptica en cigarro** | Elíptica muy alargada, sin brazos ni disco |
| **Espiral barrada** | Una barra central de la que nacen los brazos (como la Vía Láctea) |
| **Espiral abierta** | Brazos sueltos y bien separados, sin barra |
| **De canto sin bulbo** | Un disco visto de lado: una aguja fina y azulada |
| **De canto con bulbo** | Disco de lado con un abultamiento central |
| **En fusión** | Dos galaxias que chocan o se están fusionando |

- **700 imágenes** RGB de 256×256 px: 490 de entrenamiento, 105 de validación y 105 de test (70/15/15, estratificado y con semilla fija), con una carpeta por clase como espera `ImageFolder`.
- Se comprobó que **no hay imágenes repetidas** entre conjuntos (con una huella perceptual), así que no hay fuga de datos.
- Hay una reserva de 1.400 imágenes más (`data/galaxias_extra`) que solo se usa en el experimento *¿más capas o más datos?*.
- Todo se genera con [`src/preparar_dataset.py`](src/preparar_dataset.py), a partir de la [versión publicada en Hugging Face](https://huggingface.co/datasets/mwalmsley/galaxy10_decals) por uno de los autores de Galaxy Zoo.

Cada imagen pasa por las mismas transformaciones: aumento de datos (solo en entrenamiento), recorte central y redimensionado. Girar **antes** de recortar evita que aparezcan esquinas vacías:

<p align="center"><img src="resultados/figuras/preprocesado.jpg" width="760" alt="Original, giro, recorte central y entrada de la red"></p>

## 🧪 Los 23 modelos

Todos se entrenan igual: Adam, `nn.CrossEntropyLoss`, *early stopping* (30 épocas sin mejorar en validación, como mucho 150), `ReduceLROnPlateau` y guardado automático del mejor modelo en `modelos/`. El mejor se elige siempre por **validación**; el test solo se usa para informar.

| Modelo | Descripción | Parámetros entrenables | Épocas | Tiempo | Train | **Val** | Test |
|---|---|---:|---:|---:|---:|---:|---:|
| **M01** | Densa 128 (sigmoide) | 6.292.487 | 50 | 28 s | 27,1% | **28,6%** | 27,6% |
| **M02** | Densa 256-128 (ReLU) + dropout | 12.616.967 | 75 | 35 s | 46,5% | **39,0%** | 30,5% |
| **M03** | CNN 1 conv (16) + densa 64 | 4.195.271 | 43 | 20 s | 66,5% | **38,1%** | 37,1% |
| **M04** | CNN 3 conv (16-32-64) + densa 128 | 2.121.767 | 45 | 21 s | 99,4% | **40,0%** | 32,4% |
| **M05** | CNN 3 conv con sigmoide | 2.121.767 | 31 | 14 s | 14,3% | **14,3%** | 14,3% |
| **M06** | M04 + BatchNorm (momentum 0.01) + GAP + dropout | 32.919 | 100 | 46 s | 51,2% | **47,6%** | 47,6% |
| **M07** | M06 con BatchNorm momentum 0.1 (por defecto) | 32.919 | 120 | 55 s | 68,6% | **54,3%** | 43,8% |
| **M08** | M07 + aumento de datos (volteos y giros) | 32.919 | 71 | 68 s | 54,3% | **52,4%** | 49,5% |
| **M09** | M08 + 4ª capa conv (16-32-64-128) | 115.095 | 109 | 97 s | 67,6% | **72,4%** | 59,0% |
| **M10** 🥇 | M09 con el doble de filtros (32-64-128-256) | 422.695 | 114 | 105 s | 72,0% | **74,3%** | 61,9% |
| **H1** | M10 con learning rate 0.003 | 422.695 | 150 | 136 s | 71,8% | **72,4%** | 65,7% |
| **H2** | M10 con learning rate 0.0003 | 422.695 | 88 | 81 s | 68,2% | **63,8%** | 59,0% |
| **H3** | M10 con lote de 16 | 422.695 | 121 | 113 s | 77,8% | **73,3%** | 68,6% |
| **H4** | M10 con lote de 64 | 422.695 | 100 | 104 s | 74,9% | **71,4%** | 62,9% |
| **H5** | M10 con SGD + momentum (lr 0.01) | 422.695 | 150 | 141 s | 71,8% | **69,5%** | 68,6% |
| **T1** | EfficientNet-B0 congelada + capa de salida | 8.967 | 40 | 95 s | 79,4% | **74,3%** | 71,4% |
| **T2** ⭐ | T1 + ajuste fino de los últimos bloques | 3.164.707 | 30 | 41 s | 87,3% | **78,1%** | 75,2% |
| **D1** | M10 con 170 imágenes por clase | 422.695 | 140 | 269 s | 78,6% | **78,1%** | 70,5% |
| **D2** | M10 con 270 imágenes por clase | 422.695 | 130 | 356 s | 80,6% | **80,0%** | 76,2% |
| **R1** | M10 con semilla 1 | 422.695 | 112 | 108 s | 72,9% | **68,6%** | 64,8% |
| **R2** | M10 con semilla 2 | 422.695 | 97 | 93 s | 64,7% | **61,0%** | 54,3% |
| **R3** | M10 con semilla 3 | 422.695 | 121 | 115 s | 76,1% | **74,3%** | 65,7% |
| **E1** | M10 · Adam + entropía cruzada · 80 épocas fijas | 422.695 | 80 | 78 s | 72,7% | **71,4%** | 59,0% |
| **E2** | M10 · Adam + MSE · 80 épocas fijas | 422.695 | 80 | 72 s | 68,6% | **59,0%** | 56,2% |
| **E3** | M10 · SGD + entropía cruzada · 80 épocas fijas | 422.695 | 80 | 72 s | 66,5% | **61,9%** | 63,8% |
| **E4** | M10 · SGD + MSE · 80 épocas fijas | 422.695 | 80 | 72 s | 52,2% | **51,4%** | 44,8% |

*Tiempos con una GPU NVIDIA RTX 4060. D1-D2 (más datos), R1-R3 (repeticiones con otra semilla) y E1-E4 (funciones de pérdida) son experimentos y no compiten por el puesto de mejor modelo. Sin TTA; con TTA, T2 llega al 78,1 % en test.*

### Ajuste de hiperparámetros y variabilidad

<p align="center"><img src="resultados/figuras/hiperparametros.png" width="820" alt="Precisión en validación según learning rate, tamaño de lote y optimizador"></p>

Ningún hiperparámetro mejora con claridad a M10. Repitiendo M10 con otras 3 semillas obtenemos **69,5 % ± 6,3 % en validación y 61,7 % ± 5,2 % en test**: las diferencias de menos de unos 6 puntos entre modelos son ruido.

### ¿Más capas o más datos?

<p align="center"><img src="resultados/figuras/mas_datos.png" width="560" alt="La misma red con 70, 170 y 270 imágenes por clase"></p>

## 📐 La entropía cruzada: cómo y por qué funciona

La red da 7 números (*logits*) y la softmax los convierte en probabilidades $\hat{y}_c = e^{z_c} / \sum_k e^{z_k}$. La entropía cruzada de cada imagen es **menos el logaritmo de la probabilidad que la red da a la clase correcta**:

$$\text{CE} = -\frac{1}{m}\sum_{i=1}^{m}\log \hat{y}_{i,c^*_i}$$

Funciona mejor que el error cuadrático por tres razones:

- **Tiene sentido probabilístico.** Minimizarla equivale a maximizar la probabilidad de las etiquetas reales (máxima verosimilitud).
- **Castiga sin límite los errores seguros**, porque $-\log p \to \infty$ cuando $p \to 0$.
- **Su gradiente no se desvanece.** Respecto a los *logits* vale $\partial\,\text{CE}/\partial z_c = \hat{y}_c - y_c$, el error de la predicción. Con el MSE, el gradiente pasa por la derivada de la softmax y casi se anula justo cuando la red está segura y se equivoca.

<p align="center"><img src="resultados/figuras/entropia_cruzada.png" width="820" alt="Pérdida y gradiente de la entropía cruzada frente al MSE"></p>

El cuaderno lo comprueba también con números: calcula la pérdida "a mano" y coincide con `nn.CrossEntropyLoss`, y muestra por qué PyTorch usa `log_softmax` (con un *logit* de 1000, la softmax a mano da `nan`). Por último, entrena la misma red con las dos pérdidas:

<p align="center"><img src="resultados/figuras/ce_vs_mse.png" width="820" alt="La misma red entrenada con entropía cruzada y con MSE, con Adam y con SGD"></p>

| | Mejor validación | Validación media (últimas 20 épocas) | Entrenamiento final |
|---|---:|---:|---:|
| Adam + entropía cruzada | **71,4 %** | **61,9 %** | **72,2 %** |
| Adam + MSE | 59,0 % | 54,2 % | 68,2 % |
| SGD + entropía cruzada | **61,9 %** | **57,4 %** | **63,3 %** |
| SGD + MSE | 51,4 % | 41,9 % | 48,4 % |

Con SGD la diferencia es de 15 puntos: el gradiente pequeño del MSE se nota directamente. Adam compensa en parte, porque divide cada gradiente por su tamaño típico, pero la entropía cruzada sigue por delante.

## 🔍 Análisis del mejor modelo

<p align="center"><img src="resultados/figuras/matriz_confusion.png" width="820" alt="Matrices de confusión de M10 y T2"></p>

Los errores tienen sentido físico. Las confusiones más frecuentes son entre espirales con y sin barra, entre galaxias de canto con y sin bulbo y entre fusiones y espirales. Las elípticas redondas se aciertan las 15.

**Mejora gratis con TTA.** Como una galaxia no tiene "arriba", clasificamos cada imagen en sus 8 orientaciones (giros de 90° y volteo) y promediamos. T2 pasa del 75,2 % al **78,1 %** en test sin reentrenar nada.

<p align="center"><img src="resultados/figuras/predicciones.jpg" width="820" alt="Predicciones del mejor modelo en imágenes de test"></p>

### ¿En qué se fija la red? (Grad-CAM)

<p align="center"><img src="resultados/figuras/gradcam.jpg" width="820" alt="Mapas Grad-CAM de la mejor red propia"></p>

La red se fija en rasgos con sentido físico: el **disco** en las galaxias de canto, el **anillo de los brazos** en las espirales y la **pareja de núcleos** en la fusión.

## 🚀 Cómo ejecutarlo

**En Google Colab (recomendado):** pulsa el botón *Abrir en Colab*, activa la GPU (*Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 GPU*) y ejecuta todas las celdas. La primera celda clona el repositorio con las imágenes. Con GPU, el cuaderno completo tarda unos 45 minutos, y las gráficas de cada modelo se ven crecer mientras entrena.

**En local:**

```bash
git clone https://github.com/Enrickq/GalaxIA.git
cd GalaxIA
python -m venv .venv
.venv\Scripts\activate          # Windows  (en Linux/Mac: source .venv/bin/activate)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126   # con GPU NVIDIA
pip install -r requirements.txt
jupyter notebook GalaxIA.ipynb
```

**Clasificar una imagen con el modelo guardado:**

```bash
python src/predecir.py data/galaxias/test/fusion/decals10_train_3644.jpg
```

```
decals10_train_3644.jpg
  En fusión             98.0%  █████████████████████████████
  Espiral barrada        0.8%
  Espiral abierta        0.5%
```

## 📁 Estructura

```
GalaxIA/
├── GalaxIA.ipynb               ← el cuaderno con todos los experimentos, ya ejecutado
├── data/
│   ├── galaxias/               ← train / val / test, una carpeta por clase (ImageFolder)
│   ├── galaxias_extra/         ← reserva para el experimento "¿más capas o más datos?"
│   └── metadata.csv            ← origen de cada imagen (id de Galaxy10)
├── modelos/
│   ├── mejor_modelo.pth        ← ⭐ T2: pesos (state_dict) del mejor modelo
│   ├── mejor_modelo.json       ←     su arquitectura y las clases, para reconstruirlo
│   ├── mejor_desde_cero.pth    ← 🥇 M10: la mejor red entrenada desde cero
│   └── mejor_desde_cero.json
├── resultados/
│   ├── comparativa.csv / .md   ← la tabla de todos los entrenamientos
│   └── figuras/                ← todas las gráficas de este README
└── src/
    ├── preparar_dataset.py     ← descarga Galaxy10 y crea el subconjunto
    └── predecir.py             ← clasifica imágenes nuevas con el modelo guardado
```

## 📚 Créditos y fuentes

- **Galaxy10 DECaLS:** H. Leung y J. Bovy, [astroNN](https://github.com/henrysky/astroNN). Imágenes del [DESI Legacy Imaging Surveys](https://www.legacysurvey.org/) (Dey et al. 2019) y etiquetas de [Galaxy Zoo DECaLS](https://arxiv.org/abs/2102.08414) (Walmsley et al. 2022).
- Versión en Hugging Face: [`mwalmsley/galaxy10_decals`](https://huggingface.co/datasets/mwalmsley/galaxy10_decals).
- **EfficientNet:** M. Tan y Q. V. Le (2019), pesos de ImageNet de `torchvision.models`.
- Las imágenes se incluyen solo con fines educativos; consulta las condiciones de uso de las fuentes originales. El código se publica con licencia [MIT](LICENSE).
