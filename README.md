<div align="center">

# Red densa (MLP) vs red convolucional (CNN) en MNIST: ¿cuántos parámetros necesita cada una y por qué?

### Edición resuelta, extendida y comentada en español de la práctica **PL_03** de ADFM

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DanielV-13/ADFM----PL_03_dense_vs_convolutional.ipynb/blob/main/ADFM_PL_03_dense_vs_convolutional.ipynb)
![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![torchvision](https://img.shields.io/badge/torchvision-MNIST-EE4C2C)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![seaborn](https://img.shields.io/badge/seaborn-4C72B0)
![Idioma](https://img.shields.io/badge/idioma-espa%C3%B1ol-red)

**Análisis de Datos en Física Moderna (ADFM)**, Universidad de Oviedo · 2026

<img width="850" alt="Arquitectura de las dos redes del cuaderno" src="img/03_arquitectura_mlp_cnn.jpg" />

</div>

---

## Tabla de contenidos

1. [Sobre el proyecto](#sobre-el-proyecto)
2. [Marco conceptual](#marco-conceptual)
3. [Datos y diseño experimental](#datos-y-diseño-experimental)
4. [Implementación y correcciones](#implementación-y-correcciones)
5. [Resultados: MLP frente a CNN](#resultados-mlp-frente-a-cnn)
6. [Experimentos](#experimentos)
7. [Conclusiones](#conclusiones)
8. [Cómo ejecutarlo](#cómo-ejecutarlo)
9. [Estructura del repositorio](#estructura-del-repositorio)
10. [Créditos y referencias](#créditos-y-referencias)

---

## Sobre el proyecto

Este repositorio contiene mi resolución de la práctica de laboratorio *PL_03: dense vs convolutional*, creada por el profesor **Pietro Vischia** para la asignatura ADFM. La práctica compara una **red densa** (MLP, *Multilayer Perceptron*) y una **red convolucional** (CNN, *Convolutional Neural Network*) en la clasificación de los dígitos manuscritos de **MNIST**.

**La pregunta que se responde:** ¿cuántos parámetros entrenables necesita cada red para alcanzar una calidad de clasificación dada? Y, sobre todo, **¿por qué?**

### Resultado principal

| Red | Parámetros entrenables | Accuracy en test | Errores (de 10 000) |
| :--- | ---: | :---: | :---: |
| MLP `784 → 128 → 64 → 10` | 109 386 | 97.45 % | 255 |
| **CNN** `Conv(8) → Conv(16) → Linear` | **9 098** | **98.56 %** | **144** |

| Accuracy objetivo | Parámetros mínimos de la MLP | Parámetros mínimos de la CNN | La MLP necesita… |
| :---: | ---: | ---: | :---: |
| 95 % | 25 450 | 2 066 | 12 veces más |
| 97 % | 101 770 | 4 266 | **24 veces más** |
| 98 % | **no lo alcanza** (máx. 97.74 % con 203 530) | 9 098 | — |

> **Con 12 veces menos parámetros, la CNN comete un 44 % menos de errores. La razón es su *inductive bias* (sesgo inductivo): supone localidad y pesos compartidos, y esa suposición coincide con la estructura de las imágenes.**

### Qué añadí sobre el cuaderno original

| Añadido | Descripción |
| :--- | :--- |
| **Metodología y marco conceptual** | Convolución, *feature maps*, *padding*, *stride*, *pooling*, campo receptivo y *inductive bias*, con seis figuras explicativas y una conexión con las *jet images* del LHC |
| **Corrección del template** | Nueve errores, desde etiquetas mal mostradas hasta un *scheduler* que nunca actuaba (ver [Implementación](#implementación-y-correcciones)) |
| **Comparación completa** | Curvas de pérdida y accuracy de ambas redes, matrices de confusión, accuracy por dígito, `torchinfo` y medida rigurosa de tiempos |
| **Interpretabilidad** | Filtros y *feature maps* reales de la CNN entrenada sobre un "7", y pesos de la primera capa de la MLP |
| **Cinco experimentos propios** | Barrido de tamaño, tamaño del kernel, píxeles permutados, eficiencia de datos y qué aprende la MLP, todos con 3 semillas |
| **Reproducibilidad** | Semilla fija y convoluciones deterministas; los resultados se reproducen en el mismo entorno |

---

## Marco conceptual

### La convolución

Un **filtro** (*kernel*) de $k \times k$ pesos se desliza por la imagen. En cada posición se multiplica elemento a elemento por la región que tiene debajo y se suman los productos: el resultado indica **cuánto se parece esa región al patrón del filtro**.

$$S(i, j) = \sum_{m=0}^{k-1} \sum_{n=0}^{k-1} I(i+m,\, j+n)\, K(m, n) + b$$

<div align="center">
<img width="800" alt="La operación de convolución aplicada a un dígito" src="img/01_convolucion_aplicada.jpg" />
</div>

<details>
<summary><b>Fórmulas de la convolución y tamaño de salida</b></summary>

<br>

<div align="center">
<img width="750" alt="Las dos fórmulas de la convolución" src="img/02_formulas_convolucion.jpg" />
</div>

$$W_{\text{salida}} = \frac{W_{\text{entrada}} - k + 2P}{S} + 1$$

Con $k = 3$, *padding* $P = 1$ y *stride* $S = 1$, la imagen conserva su tamaño de 28×28.

</details>

### El *inductive bias* (sesgo inductivo)

El ***inductive bias*** es el conjunto de **suposiciones** que una arquitectura incorpora sobre los datos antes de verlos. No debe confundirse con el sesgo `b` de cada neurona (un parámetro) ni con el sesgo estadístico de un estimador.

| | MLP | CNN |
| :--- | :--- | :--- |
| Qué supone | Casi nada: los 784 píxeles son variables independientes y sin orden | **Localidad**, **pesos compartidos** y **composición jerárquica** |
| Consecuencia | Tiene que aprenderlo todo de los datos | Aprende cada patrón una vez y lo reconoce en cualquier posición |

<div align="center">
<img width="750" alt="Equivarianza e invarianza a traslaciones en una CNN" src="img/04_equivarianza_invarianza.jpg" />
</div>

### Conexión con la física de partículas: *jet images*

En el LHC, la energía depositada en el calorímetro por un *jet* puede representarse como una **imagen** en el plano $(\eta, \phi)$. Las CNN se aplican a estas imágenes para distinguir, por ejemplo, *jets* de quarks top de *jets* de QCD (Cogan et al., 2015; de Oliveira et al., 2016).

<div align="center">
<img width="750" alt="Un dígito de MNIST frente a dos jet images del LHC" src="img/05_mnist_vs_jet_images.jpg" />
</div>

---

## Datos y diseño experimental

**MNIST:** 70 000 imágenes de dígitos manuscritos en escala de grises de 28×28 píxeles (60 000 de entrenamiento y 10 000 de test), 10 clases. Los píxeles se reescalan a $[0, 1]$ con `ToTensor`; no se estandarizan.

| Red | Arquitectura | Parámetros |
| :--- | :--- | ---: |
| **MLP** | `Linear(784→128)` + ReLU → `Linear(128→64)` + ReLU → `Linear(64→10)` | 109 386 |
| **CNN** | `Conv(1→8, 3×3)` + ReLU + MaxPool → `Conv(8→16, 3×3)` + ReLU + MaxPool → `Linear(784→10)` | 9 098 |

**Mismas condiciones para ambas redes:** 5 épocas, lotes de 64, `Adam` con `lr = 0.001`, `ExponentialLR` con γ = 0.9 por época, `CrossEntropyLoss` y semilla 42. El template usaba 3 épocas para la MLP y `lr = 0.01` para la CNN; se igualaron para comparar **solo el efecto de la arquitectura**.

<details>
<summary><b>Las tres piezas del entrenamiento: pérdida, optimizador y scheduler</b></summary>

<br>

<div align="center">
<img width="800" alt="Entropía cruzada, Adam y ExponentialLR" src="img/06_piezas_entrenamiento.jpg" />
</div>

</details>

---

## Implementación y correcciones

### Correcciones al template

| # | Problema | Consecuencia | Corrección |
| :---: | :--- | :--- | :--- |
| 1 | `torch.argmax` sobre etiquetas enteras en la inspección | Todas las imágenes aparecen como "Ground Truth: 0" | `example_targets[i].item()` |
| 2 | Nunca se llama a `scheduler.step()` | La tasa de aprendizaje no decae | `scheduler.step()` una vez por época |
| 3 | La CNN no tiene *scheduler* propio | Usaría el de la MLP, ligado a otro optimizador | `ExponentialLR` propio para la CNN |
| 4 | La CNN sobrescribe la variable `model` | Se pierde la MLP entrenada | `model_dense` y `model_cnn` |
| 5 | Los datos no se envían a `device` | Error al entrenar en GPU | `X.to(device)`, `y.to(device)` |
| 6 | `test_loop` guarda la pérdida como tensor | Falla en GPU | `loss.item()` |
| 7 | `in_channels=1` fijo en la primera `Conv2d` | Fallaría con imágenes RGB | Documentado (sin efecto en MNIST) |
| 8 | El texto dice que `MaxPool2d` promedia | Es el **máximo**, no la media | Documentado |
| 9 | La accuracy de test es una media de medias por lote | El último lote (16 imágenes) pesa 4 veces más | Cifras exactas con la matriz de confusión |

<div align="center">
<img width="420" alt="WHOOPS 1: todas las etiquetas aparecen como 0" src="img/07_whoops1_ground_truth_0.png" />
<img width="420" alt="WHOOPS 1 corregido: etiquetas reales" src="img/08_whoops1_corregido.png" />
</div>

---

## Resultados: MLP frente a CNN

### 1. Curvas de entrenamiento

<div align="center">
<img width="900" alt="Curvas de pérdida y accuracy de la MLP y la CNN" src="img/13_curvas_comparadas.png" />
</div>

| Red | Pérdida train (época 5) | Pérdida test (época 5) | Test − train |
| :--- | :---: | :---: | :---: |
| MLP | 0.0567 | 0.0812 | **+0.0245** (las curvas se cruzan en la época 3) |
| CNN | 0.0512 | 0.0445 | **−0.0067** (no se cruzan) |

Las dos redes se ajustan **casi igual** a los datos de entrenamiento, pero la CNN **generaliza mucho mejor**: la MLP empieza a sobreajustar y la CNN no.

<details>
<summary><b>Curvas de cada red por separado</b></summary>

<br>

<div align="center">
<img width="800" alt="Curvas de la MLP" src="img/09_curvas_mlp.png" />
<img width="800" alt="Curvas de la CNN" src="img/10_curvas_cnn.png" />
</div>

</details>

### 2. Matrices de confusión

<div align="center">
<img width="900" alt="Matrices de confusión de la MLP y la CNN" src="img/14_matrices_confusion.png" />
</div>

| Par de dígitos | Errores MLP | Errores CNN | Qué los distingue |
| :---: | :---: | :---: | :--- |
| 4 ↔ 9 | 24 | **11** | Parte superior abierta o cerrada |
| 2 ↔ 7 | 21 | **10** | Trazo horizontal en la base |
| 3 ↔ 5 | 17 | **11** | Orientación de la curva superior |
| 6 → 4 | 11 | **1** | Bucle cerrado abajo |

La CNN acierta más precisamente donde la diferencia entre dígitos es un **detalle local**, que es lo que sus filtros detectan.

### 3. ¿Qué "ve" la CNN?

Filtros aprendidos y *feature maps* reales de la CNN entrenada sobre un "7":

<div align="center">
<img width="900" alt="Filtros y feature maps de la primera capa" src="img/11_filtros_feature_maps_capa1.png" />
<img width="900" alt="Feature maps de la segunda capa" src="img/12_feature_maps_capa2.png" />
</div>

| Capa | Campo receptivo | Qué detecta |
| :--- | :---: | :--- |
| Conv 1 | 3×3 | Patrones simples: bordes horizontales, verticales y diagonales |
| Conv 2 | 8×8 (10×10 tras el *pooling*) | **Partes** del dígito: la barra, la diagonal, la esquina |
| `Linear` | Imagen completa | La combinación de partes: barra + diagonal + esquina = **7** |

### 4. Parámetros, operaciones y tiempo

| | MLP | CNN |
| :--- | ---: | ---: |
| Parámetros entrenables (`torchinfo`) | 109 386 | **9 098** |
| *Mult-adds* por imagen | 109 386 | 299 498 |
| Tiempo por época (GPU T4, 3 repeticiones) | 8.5 ± 0.4 s | 8.8 ± 0.3 s |
| Cómputo puro por lote | 1.421 ms | 1.742 ms |

**Menos parámetros no significa menos cálculo:** cada filtro se aplica en todas las posiciones, así que la CNN hace 2.7 veces más operaciones. Aun así, el tiempo por época es prácticamente el mismo: el **81–83 %** de cada época es carga de datos, y estas redes son demasiado pequeñas para ocupar la GPU.

---

## Experimentos

Todos los experimentos usan las mismas condiciones de entrenamiento, los datos precargados en la GPU, funciones que construyen redes a partir de parámetros y **3 semillas** por configuración.

### Experimento 1: ¿cuántos parámetros necesita cada red?

8 MLP de 1 600 a 203 530 parámetros y 6 CNN de 1 020 a 50 186 parámetros.

<div align="center">
<img width="900" alt="Accuracy y error frente a parámetros entrenables" src="img/15_exp1_parametros_vs_accuracy.png" />
</div>

* **La ventaja de la CNN crece con la exigencia:** 3 veces menos parámetros para el 90 %, 12 veces menos para el 95 %, 24 veces menos para el 97 %. El 98 % solo lo alcanza la CNN.
* La CNN (4, 8), con **4 266 parámetros**, ya supera a la MLP más grande (203 530): **48 veces menos parámetros**.
* **Caso curioso:** en la CNN más pequeña (1 canal en la primera capa), una de las tres semillas colapsa en un 11.35 % (siempre predice "1"). Su único filtro "muere" tras la ReLU (*dying ReLU*) y, sin redundancia, no llega información al resto de la red.

### Experimento 2: ¿cómo influye el tamaño del kernel?

<div align="center">
<img width="900" alt="Accuracy frente al tamaño del kernel" src="img/16_exp2_tamano_kernel.png" />
</div>

| Kernel | 2×2 | 3×3 | 4×4 | 5×5 | 7×7 | 9×9 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Campo receptivo | 7×7 | 10×10 | 13×13 | 16×16 | 22×22 | 28×28 |
| Accuracy | 97.34 % | 98.45 % | 98.63 % | **98.81 %** | 98.81 % | 98.91 % |

Un 2×2 es **demasiado local** para trazos de MNIST; a partir de 5×5 el resultado se estabiliza. A igualdad de parámetros, agrandar el kernel rinde tanto como añadir canales, pero multiplica el cálculo (el 9×9 hace 8.5 veces más operaciones que el 3×3). **Un *inductive bias* no es mejor por ser más fuerte, sino por coincidir con la escala real de los datos.**

### Experimento 3: ¿qué ocurre si se destruye la estructura espacial?

Se aplica **la misma permutación aleatoria** a los 784 píxeles de todas las imágenes: la información es la misma, pero los vecinos quedan dispersos.

<div align="center">
<img width="750" alt="Imágenes originales y permutadas" src="img/17_exp3_imagenes_permutadas.png" />
<img width="600" alt="Accuracy con datos originales y permutados" src="img/18_exp3_resultados.png" />
</div>

| Red | Datos originales | Píxeles permutados | Diferencia |
| :--- | :---: | :---: | :---: |
| MLP | 97.39 % | 97.40 % | **+0.01** |
| CNN | 98.45 % | 94.12 % | **−4.33** |

La MLP no nota nada: no supone nada sobre la posición de los píxeles. La CNN pierde toda su ventaja y rinde como una MLP de su mismo tamaño. **La ventaja de la CNN viene de la estructura espacial de los datos.**

### Experimento 4: ¿cuántos datos necesita cada red?

Mismo número de actualizaciones (4 690 lotes) con subconjuntos del 1 % al 100 % de los datos.

<div align="center">
<img width="900" alt="Accuracy frente a la cantidad de datos" src="img/19_exp4_eficiencia_datos.png" />
</div>

| Imágenes | 600 | 1 200 | 3 000 | 6 000 | 12 000 | 30 000 | 60 000 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MLP | 87.17 % | 89.73 % | 92.43 % | 94.29 % | 95.98 % | 97.19 % | 97.44 % |
| CNN | 90.93 % | 93.86 % | 96.03 % | 97.36 % | **97.75 %** | 98.40 % | 98.32 % |
| Ventaja CNN | +3.77 | **+4.13** | +3.60 | +3.07 | +1.78 | +1.21 | +0.88 |

La CNN supera a la MLP entrenada con todos los datos usando **solo el 20 %**. Su ventaja es máxima con pocos datos: el *inductive bias* actúa como **conocimiento previo**, algo especialmente valioso en física, donde los datos etiquetados suelen proceder de simulaciones costosas.

### Experimento 5: ¿qué aprende la primera capa de la MLP?

<div align="center">
<img width="900" alt="Pesos de 16 neuronas de la primera capa de la MLP" src="img/20_exp5_pesos_mlp.png" />
<img width="900" alt="Filtros de la CNN dibujados a escala" src="img/21_exp5_filtros_cnn_a_escala.png" />
</div>

* La **MLP** aprende **plantillas globales** ligadas a una posición fija: un mismo trazo en dos posiciones requiere pesos distintos.
* La **CNN** aprende **detectores locales** de 9 píxeles que reutiliza en toda la imagen: 80 parámetros en su primera capa frente a 100 480.
* Los **67 píxeles** que valen 0 en todas las imágenes nunca reciben gradiente: sus pesos conservan el ruido de la inicialización (desviación típica 0.0207, frente a 0.0206 al inicializar y 0.0794 en el resto).

---

## Conclusiones

| Experimento | Respuesta |
| :---: | :--- |
| **1** | Para el 97 %, la MLP necesita **24 veces más parámetros** que la CNN; el 98 % solo lo alcanza la CNN |
| **2** | El tamaño del kernel fija cuánta localidad se supone: 2×2 es demasiado estricto y desde 5×5 se estabiliza |
| **3** | Sin estructura espacial, la CNN pierde 4.3 puntos y la MLP no cambia |
| **4** | La CNN iguala a la MLP con **5 veces menos datos** |
| **5** | La MLP aprende plantillas globales; la CNN, detectores locales reutilizables |

1. **La CNN es más eficiente en parámetros y en datos**, y generaliza mejor sin sobreajustar.
2. **La causa es su *inductive bias*:** al suponer localidad y pesos compartidos, aprende cada patrón una sola vez y lo reconoce en cualquier posición.
3. **Esa ventaja depende de que la suposición sea correcta:** si se destruye la estructura espacial, desaparece.
4. **Menos parámetros no implica menos cálculo:** la CNN hace más operaciones por imagen, aunque con estas redes tan pequeñas el tiempo real es el mismo.

**Limitaciones:** 5 épocas y 3 semillas por configuración; un solo conjunto de datos (MNIST); no se estudiaron la estandarización ni el tamaño de lote.

---

## Cómo ejecutarlo

### Opción 1: Google Colab (recomendada)
1. Haz clic en [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DanielV-13/ADFM----PL_03_dense_vs_convolutional.ipynb/blob/main/ADFM_PL_03_dense_vs_convolutional.ipynb).
2. Selecciona **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU T4**.
3. Ejecuta **Entorno de ejecución → Ejecutar todas**. Tarda unos **25 minutos** en una GPU T4. MNIST se descarga automáticamente con `torchvision`.

> Con la semilla fijada y las convoluciones deterministas, los resultados se reproducen en el mismo entorno. Con otra versión de Colab o de los controladores de la GPU, los resultados de la CNN pueden variar en centésimas; las conclusiones no cambian.
>
> El cuaderno pesa unos 16 MB porque lleva las imágenes embebidas. Si GitHub no lo previsualiza, ábrelo en Colab o en [nbviewer](https://nbviewer.org/github/DanielV-13/ADFM----PL_03_dense_vs_convolutional.ipynb/blob/main/ADFM_PL_03_dense_vs_convolutional.ipynb).

### Opción 2: local
```bash
git clone https://github.com/DanielV-13/ADFM----PL_03_dense_vs_convolutional.ipynb.git
cd ADFM----PL_03_dense_vs_convolutional.ipynb
pip install torch torchvision torchinfo numpy pandas matplotlib seaborn scikit-learn tqdm jupyter
jupyter notebook ADFM_PL_03_dense_vs_convolutional.ipynb
```
Funciona también en CPU, aunque los experimentos de la Parte V tardan bastante más.

---

## Estructura del repositorio

```
ADFM----PL_03_dense_vs_convolutional.ipynb/
├── ADFM_PL_03_dense_vs_convolutional.ipynb   # Cuaderno completo (código, resultados y explicaciones)
├── img/                                      # Figuras explicativas y gráficos de resultados de este README
└── README.md                                 # Este archivo
```

---

## Créditos y referencias

| | |
| :--- | :--- |
| **Cuaderno original** | *PL_03: dense vs convolutional* © **Pietro Vischia** (Universidad de Oviedo e ICTEA) · basado en [vischia/data_science_school_igfae2024](https://github.com/vischia/data_science_school_igfae2024) |
| **Resolución, edición extendida y documentación** | © **Daniel Vaca Velastegui**, 2026 |
| **Asistencia** | **Claude Opus 5.5** (Anthropic) y **Gemini** (Google): explicaciones, revisión y corrección de código, diseño de experimentos, figuras explicativas y revisión de la redacción |
| **Datos** | [MNIST](https://yann.lecun.com/exdb/mnist/) (LeCun, Cortes y Burges), a través de `torchvision.datasets.MNIST` |
| **Jet images** | J. Cogan, M. Kagan, E. Strauss y A. Schwartzman, *Jet-Images: Computer Vision Inspired Techniques for Jet Tagging*, [arXiv:1407.5675](https://arxiv.org/abs/1407.5675) · L. de Oliveira et al., *Jet-Images — Deep Learning Edition*, [arXiv:1511.05190](https://arxiv.org/abs/1511.05190) |
| **Documentación** | [PyTorch](https://pytorch.org/docs/stable/index.html) · [torchinfo](https://github.com/TylerYep/torchinfo) |

---

<div align="center">

**Daniel Vaca Velastegui** · Estudiante de intercambio en la Universidad de Oviedo · ADFM 2026

*"La CNN no es mejor por ser más avanzada, sino porque sus suposiciones coinciden con la estructura de los datos."*

</div>
