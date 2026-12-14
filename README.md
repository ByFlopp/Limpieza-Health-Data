<div align="center">

# Limpieza y procesamiento de datos biométricos de un smartwatch

**Unidades 1, 2 y 3 · Machine Learning · DUOC UC**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat-square&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=flat-square&logo=scipy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)

Preparación de un conjunto de 10.000 registros biométricos con tipos mal inferidos,
categorías inconsistentes, valores faltantes y valores fisiológicamente imposibles,
hasta dejarlo en condiciones de alimentar un modelo, posterior evaluación de modelos
supervisados de regresión y clasificación sobre esos datos y, por último, búsqueda de
grupos de registros mediante reducción de dimensionalidad y agrupamiento.

</div>

---

## Etapas del proyecto

| Etapa | Notebook | Resultado |
|---|---|---|
| EP1 · Exploración y preprocesamiento | [`01_limpieza_health_data.ipynb`](notebooks/01_limpieza_health_data.ipynb) | Dataset limpio, sin nulos ni valores implausibles |
| EP3 · Machine Learning supervisado | [`02_modelamiento_supervisado.ipynb`](notebooks/02_modelamiento_supervisado.ipynb) | Ningún modelo supera a su línea base: el conjunto no contiene señal predictiva ([detalle](#ep3--modelamiento-supervisado)) |
| EP5 · Aprendizaje no supervisado | [`03_aprendizaje_no_supervisado.ipynb`](notebooks/03_aprendizaje_no_supervisado.ipynb) | No existen grupos naturales: los únicos grupos reproducen los niveles de `Activity Level` ([detalle](#ep5--aprendizaje-no-supervisado)) |
| **EFT · Informe técnico final** | [`04_informe_final_EFT.ipynb`](notebooks/04_informe_final_EFT.ipynb) | Las tres etapas integradas en un solo informe, con su correspondencia con la pauta, conclusiones generales y referencias. **Es el documento que se entrega y se lleva a la defensa** |
| Resumen visual | [`proceso_y_decisiones_EV2.html`](reports/proceso_y_decisiones_EV2.html) | Proceso, decisiones clave y resultados de ambas etapas en una sola página |
| Resumen visual EP5 | [`proceso_y_decisiones_EV3.html`](reports/proceso_y_decisiones_EV3.html) | Proceso, decisiones (D15 a D24) y resultados del aprendizaje no supervisado |

---

## Resumen del resultado

<div align="center">

| Indicador | Original | Procesado |
|---|:---:|:---:|
| Registros | 10.000 | 10.000 |
| Variables | 7 | 6 |
| Variables con valores faltantes | 7 (1,0 % – 4,0 %) | 0 |
| Etiquetas en `Activity Level` | 6 | 3 |
| Máximo de `Heart Rate (BPM)` | 296,6 | dentro de rango fisiológico |
| Mínimo de `Sleep Duration (hours)` | −0,19 | dentro de rango fisiológico |
| Filas eliminadas | — | 0 |
| Variables winsorizadas o recortadas | — | 0 |

</div>

Desarrollo completo, con código, gráficos y justificaciones:
**[notebooks/01_limpieza_health_data.ipynb](notebooks/01_limpieza_health_data.ipynb)**

---

## Pipeline

```mermaid
flowchart TD
    A[("CSV original<br/>10.000 × 7")] --> B["1 · Exploración<br/>dtypes · nulos · cardinalidad"]
    B --> C["2 · Selección de características<br/>4 criterios objetivos"]
    C --> D["3a · Normalización de categorías<br/>diccionario de equivalencias"]
    D --> E["3b · Detección de atípicos<br/>regla del IQR (k = 1,5)"]
    E --> F{"¿Valor fuera del rango<br/>fisiológicamente plausible?"}
    F -->|Sí| G["Se asigna NaN"]
    F -->|No| H["Se retiene sin modificar"]
    G --> I["3c · Imputación<br/>mediana · mediana redondeada · moda"]
    H --> I
    I --> J["4 · Análisis de correlación<br/>Pearson y Spearman, umbral 0,8"]
    J --> K["5 · Codificación y escalamiento<br/>OrdinalEncoder · StandardScaler · MinMaxScaler"]
    K --> L[("clean.csv<br/>unidades originales")]
    K --> M[("model.csv<br/>codificado y escalado")]

    style A fill:#e8e8e8,stroke:#888888,color:#000000
    style F fill:#fff3cd,stroke:#d39e00,color:#000000
    style G fill:#f8d7da,stroke:#c44e52,color:#000000
    style H fill:#d4edda,stroke:#55a868,color:#000000
    style L fill:#cfe2ff,stroke:#4c72b0,color:#000000
    style M fill:#cfe2ff,stroke:#4c72b0,color:#000000
```

---

## Conjunto de datos

Cada fila corresponde a una medición registrada por el dispositivo.

| Variable | Tipo | Rol | Decisión |
|---|---|---|:---:|
| `User ID` | Entero | Identificador administrativo | Descartada |
| `Heart Rate (BPM)` | Continua | Indicador fisiológico central (CV 0,26) | Retenida |
| `Blood Oxygen Level (%)` | Continua | Saturación de oxígeno, rango estrecho (CV 0,02) | Retenida |
| `Step Count` | Continua | Actividad física, mayor dispersión del conjunto (CV 0,99) | Retenida |
| `Sleep Duration (hours)` | Continua | Duración del descanso | Retenida |
| `Activity Level` | Categórica ordinal | Único campo de texto del dataset | Retenida |
| `Stress Level` | Ordinal entera (1–10) | Indicador de bienestar | Retenida |

### Problemas de calidad detectados

| Problema | Evidencia cuantificada | Consecuencia si no se trata |
|---|---|---|
| Tipos mal inferidos | `Sleep Duration (hours)` y `Stress Level` se leen como `object`: contienen 247 literales `"ERROR"` y 49 `"Very High"` | Ninguna operación aritmética ni estadístico es calculable sobre esas columnas |
| Categorías inconsistentes | `Activity Level` presenta 6 etiquetas para 3 niveles reales (`Actve`, `Seddentary`, `Highly_Active`) | La moda se calcula sobre categorías fragmentadas y la codificación genera niveles espurios |
| Valores faltantes | Entre 1,0 % y 4,0 % por columna, presentes en las 7 variables | La eliminación por lista (*listwise deletion*) descartaría ~15 % de los registros |
| Valores implausibles | 50 pulsos > 200 bpm (máx. 296,6), 84 pulsos exactamente iguales a 40,0 y 1 duración de sueño negativa | Desplazan media, desviación estándar y, por arrastre, los parámetros del escalador |

---

## Desarrollo

<details open>
<summary><b>1 · Exploración inicial</b></summary>

<br>

Se construye una tabla de diagnóstico por columna con `dtypes`, `notna().sum()`,
`isna().mean()` y `nunique()`, complementada con `describe()` para las numéricas y
`describe(include="str")` para las de texto.

Adicionalmente se listan los valores únicos de cada columna no numérica, separando los
que no son convertibles a número. Es este paso el que revela que las dos columnas
mal tipificadas no son categóricas, sino numéricas contaminadas con literales de error.

**Por qué antes de cualquier transformación:** el diagnóstico define qué tratamiento
corresponde a cada columna. Aplicar una limpieza estándar sin este paso trataría
`Sleep Duration (hours)` como variable de texto.

</details>

<details open>
<summary><b>2 · Selección de características</b></summary>

<br>

La decisión no se toma por intuición. Se evalúan cuatro criterios sobre todas las
columnas en igualdad de condiciones:

| Criterio | Métrica | Regla de descarte |
|---|---|---|
| Rol semántico | Qué representa la variable en el fenómeno estudiado | Se descartan identificadores administrativos |
| Cardinalidad | `nunique() / len(df) · 100` | Cardinalidad cercana al 100 % en una variable no continua indica un identificador |
| Variabilidad | Coeficiente de variación, `std / mean` | Varianza nula o casi nula: no discrimina entre registros |
| Completitud | `isna().mean() · 100` | Sobre 40 % de nulos la imputación deja de ser confiable |

**Conversión previa.** Para que la variabilidad sea calculable, las columnas mal
tipificadas se convierten con `pd.to_numeric(errors="coerce")`, que transforma los
literales no válidos en `NaN`. La conversión no resuelve el problema: lo **reexpresa**
como valor faltante para que el apartado de imputación lo trate con un criterio
explícito, en lugar de eliminarlo silenciosamente.

**Resultado.** Se descarta únicamente `User ID`. Su magnitud numérica no codifica
información biométrica; retenerla induciría al modelo a ajustar relaciones sobre un
número arbitrario. Las seis restantes superan los cuatro criterios: todas presentan
variabilidad no nula y su proporción de nulos (1,0 %–4,0 %) está muy por debajo del
umbral de descarte.

</details>

<details open>
<summary><b>3 · Valores faltantes y atípicos</b></summary>

<br>

El orden de las tres operaciones es deliberado: cada una condiciona los estadísticos de
la siguiente.

```mermaid
flowchart LR
    A["a · Normalizar<br/>categorías"] --> B["b · Detectar atípicos<br/>IQR"]
    B --> C["c · Evaluar<br/>plausibilidad"]
    C --> D["d · Imputar"]
    style A fill:#e7f5ff,stroke:#4c72b0,color:#000000
    style B fill:#e7f5ff,stroke:#4c72b0,color:#000000
    style C fill:#fff3cd,stroke:#d39e00,color:#000000
    style D fill:#d4edda,stroke:#55a868,color:#000000
```

### a · Normalización de categorías

Se unifican las seis etiquetas mediante un diccionario de equivalencias aplicado con
`Series.replace()`:

```
Seddentary     ──┐
Sedentary      ──┴──▶  Sedentary
Actve          ──┐
Active         ──┴──▶  Active
Highly_Active  ──┐
Highly Active  ──┴──▶  Highly Active
```

**Por qué va primero:** `Activity Level` se imputa con la moda. Sobre categorías
fragmentadas, la frecuencia de cada nivel real queda repartida entre sus variantes y la
moda puede recaer en la categoría equivocada.

### b · Detección de atípicos: regla del IQR

Se marca como atípico todo valor fuera del intervalo

```
     Q1 − 1,5·IQR            Q1    mediana    Q3            Q3 + 1,5·IQR
  ───────┊────────────────────┣━━━━━━━┃━━━━━━━┫────────────────────┊───────
  atípico┊       normal       ┊               ┊       normal       ┊atípico

                          IQR = Q3 − Q1
```

**Por qué IQR y no z-score:** el z-score asume normalidad y se calcula sobre media y
desviación estándar, ambas sensibles a los propios valores extremos que se quiere
detectar — un outlier suficientemente grande infla σ y termina enmascarándose a sí mismo.
Los cuartiles son estadísticos de orden: no se ven afectados por la magnitud de los
valores extremos.

Cada variable se grafica con histograma y boxplot superpuestos sobre el mismo eje, con
los límites del IQR y la mediana marcados. El objetivo es distinguir un fallo de sensor
de la cola legítima de una distribución asimétrica, lectura que el boxplot por sí solo
no permite.

### c · Criterio de tratamiento: implausibilidad, no lejanía

La regla del IQR es un criterio **estadístico**, no clínico: marca todo lo que se aleja
del grueso de los datos, incluida la cola legítima de una distribución asimétrica. Por
eso cada caso se contrasta además contra el rango fisiológicamente posible de la
variable.

| Variable | Hallazgo | Decisión | Fundamento |
|---|---|:---:|---|
| `Heart Rate (BPM)` | 50 registros > 200 bpm (máx. 296,6) | `NaN` | Frecuencia cardíaca insostenible en una medición de reposo o actividad normal |
| `Heart Rate (BPM)` | 84 registros con el valor exacto 40,0, que además es el mínimo de la columna | `NaN` | La coincidencia exacta al decimal en 84 mediciones independientes identifica un valor centinela del sensor, no una medición |
| `Sleep Duration (hours)` | 1 registro de −0,19 h | `NaN` | Duración negativa imposible por definición |
| `Blood Oxygen Level (%)` | 30 registros bajo 92,6 % (mín. 90,8 %) | Retener | Corresponde a hipoxemia leve: clínicamente posible |
| `Step Count` | 446 registros sobre el límite superior (máx. 62.487) | Retener | Distribución fuertemente asimétrica a la derecha; el IQR marca la asimetría, no errores de medición |
| `Stress Level` | Sin atípicos | Sin acción | La escala 1–10 acota el rango por construcción |

> El caso de los 84 valores en 40,0 bpm es el inverso al habitual: el IQR **no** lo marca
> como atípico, porque el valor cae dentro del intervalo. Se corrige igualmente, porque
> el criterio de decisión es la plausibilidad de la medición y no su posición en la
> distribución.

No se elimina ninguna fila y no se aplica winsorización ni truncamiento. Recortar los
extremos plausibles suprimiría precisamente los casos que un modelo de detección debería
poder identificar. El notebook incluye una celda de balance que rinde cuenta de cada
atípico detectado: cuántos se corrigieron, cuántos se retuvieron y cuántos registros se
descartaron (cero).

### d · Imputación

Ninguna variable supera el 5 % de nulos, de modo que la eliminación por lista costaría
alrededor del 15 % del dataset sin necesidad.

| Variables | Estrategia | Fundamento |
|---|:---:|---|
| Las 4 continuas | Mediana | Estadístico robusto: no se desplaza por la asimetría de `Step Count` ni por los extremos que se decidió retener, a diferencia de la media |
| `Stress Level` | Mediana redondeada, con `astype(int)` | Escala ordinal entera: el valor imputado debe pertenecer al dominio 1–10 |
| `Activity Level` | Moda | Variable categórica: no admite promedio; se usa la categoría más frecuente, ya unificada en el paso (a) |

La imputación se ejecuta **después** de marcar los valores implausibles, para que las
medianas no se calculen sobre datos contaminados y propaguen el error a los registros
imputados.

Estado resultante: **0 valores faltantes sobre 10.000 registros**, sin pérdida de filas.

</details>

<details open>
<summary><b>4 · Análisis de correlación</b></summary>

<br>

Dos variables fuertemente correlacionadas aportan información duplicada. Se calculan dos
matrices sobre el dataset ya limpio:

- **Pearson**, que mide dependencia lineal, para las variables continuas.
- **Spearman**, que opera sobre rangos y por tanto capta relaciones monótonas no
  lineales. Es el coeficiente adecuado para `Stress Level`, que es ordinal, y para
  `Step Count`, que es asimétrica.

Se extrae el triángulo superior de la matriz, se ordenan los pares por correlación
absoluta y se contrastan contra un umbral de redundancia de **0,8**.

**Resultado:** ningún par lo supera, por lo que no se descarta ninguna variable
adicional. Los coeficientes resultan cercanos a cero tanto en Pearson como en Spearman,
lo que es consistente con el origen simulado del conjunto: cada variable fue generada de
forma independiente. En datos reales cabría esperar dependencias observables, por
ejemplo una relación negativa entre nivel de estrés y duración del sueño.

</details>

<details open>
<summary><b>5 · Codificación y escalamiento</b></summary>

<br>

### Codificación

`Activity Level` es la única variable categórica y sus tres niveles tienen orden natural:
`Sedentary` < `Active` < `Highly Active`. Se aplica `OrdinalEncoder` con el parámetro
`categories` fijado explícitamente, para que la correspondencia respete la jerarquía y no
el orden alfabético por defecto:

```
Sedentary      →  0
Active         →  1
Highly Active  →  2
```

**Por qué ordinal y no One-Hot:** One-Hot es la codificación correcta para variables
nominales, donde no existe relación de orden entre categorías. Aquí descartaría
información real —la jerarquía— y además añadiría dos columnas adicionales sin aportar
nada a cambio. `Stress Level` ya es una escala ordinal numérica, por lo que no requiere
codificación.

### Escalamiento

Los algoritmos basados en distancias o en descenso de gradiente son sensibles a la escala
de las variables. Sin escalar, `Step Count` domina cualquier cálculo:

```
Step Count               0 ────────────────────────────────── 62.487
Blood Oxygen Level (%)                                  90 ─ 100
```

| Variables | Técnica | Salida | Fundamento |
|---|:---:|:---:|---|
| Las 4 continuas | `StandardScaler` (Z-score) | media 0, σ 1 | No comprime el rango en función del mínimo y el máximo observados, por lo que los extremos retenidos en el paso 3 no distorsionan al resto de los valores |
| `Activity Level` y `Stress Level` | `MinMaxScaler` | `[0, 1]` | Escalas acotadas y conocidas por construcción; la transformación preserva el orden y las deja comparables con las continuas |

La elección de Z-score sobre Min-Max para las continuas es consecuencia directa de la
decisión tomada en el paso 3: al haber retenido los extremos plausibles de `Step Count`,
una normalización Min-Max comprimiría el 99 % de los registros en una fracción mínima del
rango `[0, 1]`.

</details>

<details open>
<summary><b>6 · Exportación y verificación</b></summary>

<br>

Se exportan dos versiones, porque responden a usos distintos:

```mermaid
flowchart LR
    A["Dataset limpio<br/>sin nulos, categorías unificadas"] --> B[("clean.csv<br/>unidades originales")]
    A --> C["OrdinalEncoder<br/>StandardScaler · MinMaxScaler"]
    C --> D[("model.csv<br/>listo para modelado")]
    style B fill:#d4edda,stroke:#55a868,color:#000000
    style D fill:#cfe2ff,stroke:#4c72b0,color:#000000
```

La verificación final compara el estado original contra el procesado mediante:

- **Histogramas superpuestos** por variable, con ambas medianas marcadas. Las variables
  cuyos atípicos se retuvieron deben mostrar curvas prácticamente idénticas; las que
  tenían valores implausibles, un recorte visible en la cola.
- **Comparación de nulos** antes y después, por columna.
- **Tabla de estadísticos** (nulos, media, mediana, desviación, mínimo y máximo) con la
  diferencia entre ambos estados.

La comparación se hace contra los datos en unidades originales y no contra la versión
escalada, de modo que las diferencias observadas sean efecto de la limpieza y no del
cambio de escala.

</details>

---

## EP3 · Modelamiento supervisado

Desarrollo completo: **[notebooks/02_modelamiento_supervisado.ipynb](notebooks/02_modelamiento_supervisado.ipynb)**

| Problema | Objetivo | Modelos (más línea base) | Mejor modelo | Resultado |
|---|---|---|---|---|
| Regresión | `Sleep Duration (hours)` | Ridge, KNN, Random Forest | Ridge (`alpha = 1000`) | R² CV = −0,004 · RMSE prueba = 1,52 h, igual a predecir la media |
| Clasificación | Estrés alto (`Stress Level` ≥ 7) | Regresión logística, KNN, árbol de decisión, Random Forest | Árbol de decisión (`max_depth = 3`) con SMOTE | ROC AUC CV = 0,498, igual al azar |

**Decisiones principales**

- **Pipeline sin fuga de datos.** En la EP1 la imputación y el escalado se ajustaron sobre
  los 10.000 registros. Aquí se ajustan solo con el entrenamiento, dentro de un `Pipeline`
  que se reentrena en cada pliegue. Los registros con la variable objetivo faltante se
  excluyen en vez de imputarse.
- **Validación:** partición 80/20 (estratificada en clasificación) y `GridSearchCV` con 5
  pliegues para todos los modelos. Métricas: MSE, RMSE, MAE, MAPE, R² y R² ajustado en
  regresión; matriz de confusión, *accuracy*, *precision*, *recall*, F1, *balanced accuracy*
  y ROC AUC en clasificación.
- **Desbalance (60/40):** se compararon sin balanceo, `class_weight`, SMOTE y submuestreo.
  Se eligió SMOTE, aplicado dentro del pipeline de `imbalanced-learn`, porque funciona con
  los cuatro algoritmos sin descartar datos.
- **Verificación de resultados:** un control positivo (objetivo sintético con señal, R² ≈ 0,58
  con el mismo pipeline) demuestra que el procedimiento funciona, y una prueba de
  permutación (p = 1,00 en regresión y p = 0,59 en clasificación) demuestra que los modelos
  no se distinguen de uno entrenado con etiquetas al azar.

**Conclusión:** con este conjunto no es posible predecir el sueño ni el estrés a partir de
las demás mediciones, y no se recomienda desplegar ningún modelo. La causa es el origen
simulado de los datos, ya identificado en la EP1: cada variable se generó de forma
independiente.

---

## EP5 · Aprendizaje no supervisado

Desarrollo completo: **[notebooks/03_aprendizaje_no_supervisado.ipynb](notebooks/03_aprendizaje_no_supervisado.ipynb)**

| Etapa | Técnica | Resultado |
|---|---|---|
| Selección de características | Rol y cardinalidad, `VarianceThreshold` (umbral 0,01) y Spearman (umbral 0,8) | Se descarta `User ID`; se conservan las seis variables biométricas |
| Reducción lineal | PCA con análisis paralelo de Horn | Las seis componentes explican ≈ 16,7 % cada una; ninguna supera la referencia sin estructura |
| Reducción no lineal | t-SNE (perplejidades 5, 30 y 100) | Tres islas, que coinciden exactamente con los tres niveles de `Activity Level` |
| Agrupamiento | K-Means, jerárquico aglomerativo y DBSCAN | Silhouette de 0,129, 0,081 y 0,087: "sin estructura sustancial" en la escala de Kaufman y Rousseeuw |

**Decisiones principales**

- **Preprocesamiento para distancias.** Z-score para las seis variables (en la EP1 las
  ordinales iban con Min-Max y habrían pesado entre 6 y 10 veces menos en la distancia) y
  transformación de Yeo-Johnson para la asimetría de `Step Count`.
- **Regla común de selección:** mayor Silhouette, con un grupo mínimo del 5 % de los registros
  y, en DBSCAN, un ruido máximo del 10 %. Sin la restricción de tamaño, el enlace `average`
  habría ganado con un "grupo" de 2 registros extremos.
- **Verificación de resultados**, con la misma lógica de la EP3: una referencia con las columnas
  permutadas (10 réplicas sin relaciones entre variables) obtiene los mismos índices que los
  datos reales, y un control positivo (`make_blobs`, 4 grupos) recupera `k = 4` con
  Silhouette 0,52 y ARI 0,997.

**Conclusión:** el conjunto no contiene grupos naturales. Los grupos de DBSCAN reproducen los
niveles de `Activity Level` (ARI 0,88) y los dos de K-Means separan la actividad declarada
baja de la alta, sin diferencias en pulso, pasos, sueño ni estrés. No se recomienda usar
ninguna segmentación con estos datos: la causa es, otra vez, el origen simulado del conjunto.

---

## Estructura del proyecto

```
Limpieza-Health-Data/
│
├── data/
│   ├── raw/
│   │   └── unclean_smartwatch_health_data.csv   entrada, nunca se modifica
│   └── processed/
│       ├── smartwatch_health_data_clean.csv     limpio, unidades originales
│       └── smartwatch_health_data_model.csv     codificado y escalado
│
├── notebooks/
│   ├── 01_limpieza_health_data.ipynb            EP1: limpieza y preprocesamiento
│   ├── 02_modelamiento_supervisado.ipynb        EP3: regresión y clasificación
│   ├── 03_aprendizaje_no_supervisado.ipynb      EP5: reducción de dimensionalidad y agrupamiento
│   └── 04_informe_final_EFT.ipynb               EFT: informe técnico final que integra las tres etapas
│
├── reports/
│   ├── proceso_y_decisiones_EV2.html            resumen visual de la EP1 y la EP3
│   └── proceso_y_decisiones_EV3.html            resumen visual de la EP5
│
├── docs/                                        material de la asignatura y rúbrica
├── requirements.txt                             versiones con que se ejecutaron los notebooks
└── README.md
```

| Archivo | Contenido |
|---|---|
| [`unclean_smartwatch_health_data.csv`](data/raw/unclean_smartwatch_health_data.csv) | 10.000 × 7 con los cuatro problemas de calidad descritos |
| [`smartwatch_health_data_clean.csv`](data/processed/smartwatch_health_data_clean.csv) | 10.000 × 6 sin nulos, en bpm, pasos y horas. Base del análisis descriptivo y de la verificación |
| [`smartwatch_health_data_model.csv`](data/processed/smartwatch_health_data_model.csv) | El mismo contenido codificado y escalado, listo para la etapa de modelado |
| [`01_limpieza_health_data.ipynb`](notebooks/01_limpieza_health_data.ipynb) | Código, gráficos y justificación de cada decisión |
| [`02_modelamiento_supervisado.ipynb`](notebooks/02_modelamiento_supervisado.ipynb) | Modelos de regresión y clasificación, validación cruzada, prueba de permutación y selección |
| [`03_aprendizaje_no_supervisado.ipynb`](notebooks/03_aprendizaje_no_supervisado.ipynb) | Selección de características, PCA y t-SNE, K-Means, jerárquico y DBSCAN, índices de validación interna, referencia por permutación y control positivo |
| [`04_informe_final_EFT.ipynb`](notebooks/04_informe_final_EFT.ipynb) | Informe final de la EFT: portada, introducción, correspondencia con la pauta, declaración de uso de IA, las tres etapas como partes 1 a 3, conclusiones generales y referencias |
| [`proceso_y_decisiones_EV2.html`](reports/proceso_y_decisiones_EV2.html) | Resumen visual de ambas etapas: proceso, decisiones con su fundamento y resultados. Se abre directamente en el navegador, sin conexión |
| [`proceso_y_decisiones_EV3.html`](reports/proceso_y_decisiones_EV3.html) | Resumen visual de la EP5: selección de características, reducción de dimensionalidad, agrupamiento, validación y registro de decisiones D15 a D24. Se abre directamente en el navegador |

---

## Ejecución

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_limpieza_health_data.ipynb
jupyter notebook notebooks/02_modelamiento_supervisado.ipynb
jupyter notebook notebooks/03_aprendizaje_no_supervisado.ipynb
jupyter notebook notebooks/04_informe_final_EFT.ipynb
```

Las celdas deben ejecutarse en orden: cada apartado opera sobre el DataFrame producido
por el anterior. Las rutas son relativas a `notebooks/`, de modo que los notebooks deben
abrirse desde ese directorio. Los notebooks 02 y 03 parten del CSV original y no dependen de
los archivos generados por el 01. Si cualquiera de los notebooks se abre fuera del repositorio
(por ejemplo, en Google Colab), descarga ese CSV desde GitHub. La ejecución completa del 02 toma entre 2 y 7 minutos
según el equipo, por la búsqueda de hiperparámetros de los Random Forest, y la del 03 unos
4 minutos, por el t-SNE, los árboles jerárquicos y las réplicas por permutación. La primera celda de
código imprime las versiones de las librerías, que deben coincidir con `requirements.txt`
para reproducir exactamente los resultados.

El informe final `04_informe_final_EFT.ipynb` reúne el contenido de los otros tres notebooks en
un solo documento, por lo que su ejecución completa suma la de los tres (entre 4 y 12 minutos según el equipo). Si se abre
fuera del repositorio (por ejemplo, descargado desde AVA), también descarga el CSV desde GitHub.

---

## Alcance y limitación

El procedimiento de limpieza es íntegramente aplicable a datos reales. La ausencia casi
total de correlación entre las variables, en cambio, es un artefacto del carácter
simulado del conjunto —cada columna fue generada de forma independiente— y limita el
alcance interpretativo del análisis, aunque no la validez del tratamiento aplicado. La
misma causa explica los resultados de la EP3 (ninguna variable predice a otra) y de la EP5
(las variables no se combinan en grupos).

---

<div align="center">

**Integrantes**

Vincent Farenden Cerón · Rodrigo Ignacio Martínez Becker · Diego Ignacio Peña y Lillo Luhrs

**Machine Learning_001D** — Prof. Francisco Javier Jerez Salazar

</div>
