# Práctica 5 de Visión por Computador

<br><br>

## Componentes del grupo:

- Iván Luján Moreno ([@Darknight99V](https://github.com/Darknight99V))
- Carla Gómez García ([@carlagomez22](https://github.com/carlagomez22))

<br><br>

## Introducción

La práctica consta de la creación de dos escenarios de aplicación que provoquen algún tipo de reacción en base a la información extraída del rostro. El primer prototipo debe incluir un modelo entrenado para la extracción biométrica, mientras que el segundo es de temática libre. 

Las ideas propuestas son, respectivamente:

- **Filtro cómico que predice la edad de la persona.** Según la edad predecida por el modelo, se le coloca alguna imagen PNG sobre el rostro de forma cómica. Por ejemplo, a personas mayores de 50 años, se le coloca en el rostro un monóculo y bigote, así como una barba blanquecina.

- **Juego de mantener la bola en juego.** Se detecta la posición de los ojos y dependiendo de donde estén, se mueve una barra que permite mantener una pelota en juego.

<br><br>

## Filtro 1: Predicción de la edad

### Selección del dataset

Para el entrenamiento del modelo se ha usado el siguiente dataset [UTKFace](https://susanqq.github.io/UTKFace/) debido a su viabilidad técnica al poseer un número moderado de imágenes, aproximadamente 20.000, y tener anotado la edad exacta de la persona en la imagen, además de tener una sola persona por imagen. En primer lugar, se intentó obtener el dataset con las caras alineadas y recortadas ("Aligned&Cropped Faces"). Sin embargo, tras descubrir que el enlace no funcionaba, se pasó a descargar el dataset de ["In-the-wild Faces"](https://drive.google.com/drive/folders/1HROmgviy4jUUUaCdvvrQ8PcqtNg2jn3G). Este conjunto de datos tiene las etiquetas en los nombres de los archivos, con el siguiente formato: `[age]_[gender]_[race]_[date&time].jpg` Para este caso, solo interesa la edad.

La distribución de población del dataset se puede apreciar en la siguiente imagen.

![Distribución de población dataset de entrenamiento](https://github.com/Darknight99V/VC/blob/88915e6cd510a30fcb7250f63dba7fd3603a4cac/P5/poblation_distribution.png)

<br><br>

### Selección de modelo y entrenamiento

La selección del modelo a entrenar se basó en dos factores fundamentales: el número de imágenes con que contaba el dataset y el hecho de que, al no disponer de GPU, el entrenamiento se realizaría en Google Colab. Por otro lado, también se debía considerar que el modelo sería utilizado para realizar predicciones en tiempo real, utilizando CPU, por lo que debía ser ligero. Además, como se utilizaría *Torch* para el entrenamiento, se consideró oportuno que el modelo estuviera incluido en la librería de *Torchvision* que se suele utilizar conjuntamente a *Torch*. Entonces, teniendo en cuenta estos factores se consultó a la IA sobre qué modelos de los incluidos en dicha librería se ajustaría mejor a la situación descrita. 

Finalmente, el modelo seleccionado fue *MobileNetV3-Small* que ha sido preentrenado en ImageNet y tiene alrededor de 2,5 M de parámetros. No se hizo un entrenamiento desde cero, sino que se utilizó la técnica de *transfer learning*. Esta técnica se aplicó sustituyendo el clasificador original por una nueva cabeza de regresión que está formada por una capa lineal de 256 neuronas, una activación Hardswish, una capa Dropout con probabilidad del 30% y una capa lineal final con una única salida, que se trata de la edad estimada.

```Python
def build_model():
    m = mobilenet_v3_small(
        weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1
    )
    in_f = m.classifier[0].in_features

    m.classifier = nn.Sequential(
        nn.Linear(in_f, 256),
        nn.Hardswish(),
        nn.Dropout(0.3),
        nn.Linear(256, 1)
    )
    return m
```

Esto que se muestra a continuación es un diagrama de la arquitectura del modelo *MobileNetv3Small* y se incluye además los cambios antes mencionados para llevar a cabo el *Transfer Learning*.

![Arquitectura](https://github.com/Darknight99V/VC/blob/b11fbf0a31f753972ad35a9f446111da69787046/P5/diagrama_transfer_learning.png)

Antes de comenzar con el entrenamiento, se tuvo que realizar una preparación del dataset, que consistió en dos fases principales:

1. Detección, selección y alineamiento de caras
2. División del dataset
<br><br>

#### Detección, selección y alineamiento de caras

En esta fase se recorren las imágenes originales y se detectan los rostros utilizando MTCNN, de manera que si hay varios rostros en la imagen, se selecciona el principal. Por otro lado, también se asegura que no se incluyan muestras que puedan perjudicar al entrenamiento. Esto se hace descartando aquellas muestras cuyo nivel de confianza, proveniente de la detección facial con MTCNN, no superen el 0.9. 

Adicionalmente, se hace una adaptación de tamaño de las imágenes para que cumplan con el tamaño por defecto que acepta MobileNetV3-Small, que es 224x224. Finalmente, se alinean las caras utilizando los *landmarks* que proporciona MTCNN de acuerdo con una plantilla fija con los 5 landmarks que se obtiene de ArcFace. 
<br><br>

#### División del dataset

Para realizar esta división se hace uso de la siguiente función:

```Python
def step_split(args):
    from sklearn.model_selection import train_test_split
    meta = pd.read_csv(f"{OUT_DIR}/meta.csv")
    df = meta[meta.status == "ok"].drop_duplicates("file").reset_index(drop=True)
    bins = np.minimum(df["age"].values // 10, 8)
    idx = np.arange(len(df))
    tr_idx, rest = train_test_split(idx, test_size=1 - SPLIT[0], stratify=bins, random_state=SEED)
    va_idx, te_idx = train_test_split(rest, test_size=SPLIT[2] / (SPLIT[1] + SPLIT[2]),
                                      stratify=bins[rest], random_state=SEED)
    for name, ix in [("train", tr_idx), ("val", va_idx), ("test", te_idx)]:
        d = f"{OUT_DIR}/{name}"
        os.makedirs(d, exist_ok=True)
        sub = df.iloc[ix].copy()
        for fn in sub["file"]:
            shutil.copy2(f"{OUT_DIR}/all/{fn}", f"{d}/{fn}")
        sub["age_norm"] = (sub["age"] / 100.0).round(4)
        sub = sub[["file", "age", "age_norm", "gender", "race"]]
        sub.to_csv(f"{OUT_DIR}/labels_{name}.csv", index=False)
        print(f"{name:5s} n={len(sub):5d}  edad media={sub.age.mean():.1f}  mediana={sub.age.median():.0f}")
    print(f"Total válidas: {len(df)}  ->  {len(tr_idx)}/{len(va_idx)}/{len(te_idx)} "
          f"({len(tr_idx)/len(df):.0%}/{len(va_idx)/len(df):.0%}/{len(te_idx)/len(df):.0%})")

```

Esta función además de dividir las imágenes en los directorios de **test/**, **train/** y **val/**, realiza una estratificación de las imágenes, de manera que los grupos de edad que hay en el dataset se repartan de manera más o menos uniforme en los tres directorios nombrados. A su vez, esta función también crea tres archivos CSV que contienen las etiquetas de las imágenes de cada uno de los subconjuntos **test/**, **train/** y **val/**.

El split del dataset quedó así:

```
train n=15554  edad media=33.4  mediana=30
val   n= 3333  edad media=33.3  mediana=30
test  n= 3334  edad media=33.3  mediana=30
Total válidas: 22221  ->  15554/3333/3334 (70%/15%/15%) 
```

#### Entrenamiento y resultados

Antes de comenzar con el entrenamiento, se carga el dataset ya preparado y se definen las transformaciones que se van a hacer a cada subconjunto, que son las siguientes:

```python
train_tfm = transforms.Compose([
    transforms.Resize((IMG_SIZE + 16, IMG_SIZE + 16)),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(8),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
    transforms.ToTensor(), norm,
])
eval_tfm = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(), norm])
```

Después se definen los loaders:

```python
train_loader = DataLoader(AgeDataset("train", train_tfm), shuffle=True,  drop_last=True, **kw)
val_loader   = DataLoader(AgeDataset("val",   eval_tfm),  shuffle=False, **kw)
test_loader  = DataLoader(AgeDataset("test",  eval_tfm),  shuffle=False, **kw)
```

Los parámetros utilizados en el entrenamiento fueron los siguientes:

| Parámetro | Valor |
| :--- | :--- |
| **Épocas** | 25 |
| **Optimizador** | `AdamW` 
| **Weight decay** | `0.0001` |
| **Tamaño de imagen** | 224x224 |
| **Función de pérdida** | `SmoothL1Loss` |

Las 25 épocas que se ha entrenado el modelo se ha dividido en 2 fases. En las 3 primeras épocas, el *backbone*, es decir las capas convolucionales originales del modelo, permanecían congeladas mientras se entrenaba el nuevo clasificador. El ***learning rate*** en esta fase era de 0.001.

Luego, en las épocas restantes, se descongelan las capas originales y se entrena toda la red. Para esta fase se utiliza un ***learning rate*** diferencial de 0.0003 y el de la cabeza permanece igual.

La métrica principal que se utiliza para evaluar al modelo es MAE (error medio absoluto). Después de cada época se aplica sobre el conjunto de validación. Al final, en modelo se evalúa sobre el conjunto de test.
<br><br>

Estos fueron los resultados del entrenamiento:

![Result](https://github.com/Darknight99V/VC/blob/1b677a9a5d24ec92a09b6bed0e629896b57ff70a/P5/gráficas_entrenamiento.png)

En la gráfica de la izquierda se puede apreciar la evolución del MAE, que en las últimas épocas se estabiliza alrededor de 5,2 años. Esto quiere decir que al predecir la edad de una persona, el error se va a encontrar entorno a 5 años, aproximadamente. Además, por esta misma evolución, el modelo no va a poder mejorar más.

En cuanto a la gráfica de la derecha, en ella se puede visualizar el comportamiento del modelo al estimar las edades. La línea central roja representa la predicción perfecta, donde la edad real y la predicha coinciden. Como se puede observar, la correlación es positiva, lo que indica que el modelo ha aprendido correctamente a distinguir características que permiten distinguir entre edades. Por otro lado, se puede apreciar que el modelo detecta peor las edades de los individuos que superan los 50 años, esto se puede deber a que la mayoría de muestras se encuentran entre los 20 y los 40 años, por lo que el modelo tiende hacia esas edades.


<br><br>

### Pipeline del filtro

El flujo que sigue el filtro es el siguiente:

```text
┌──────────────────────┐
│    Frame del vídeo   │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  Detección de caras  │
│       (MTCNN)        │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│    Recorte de caras  │
│      detectadas      │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│   Predicción de edad │
│     (MobileNetV3)    │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│ Clasificación por    │
│   rango de edad      │
└──────────┬───────────┘
           │
       ┌───┴───┐
       ▼       ▼
┌───────────┐ ┌───────────────┐
│ Mostrar   │ │ Aplicar filtro│
│ resultado │ │ según la edad │
└─────┬─────┘ └───────┬───────┘
      │               │
      └───────┬───────┘
              ▼
┌──────────────────────┐
│   Mostrar frame      │
│     procesado        │
└──────────────────────┘
```

<br><br>

### Resultados 

Los resultados se pueden observar en estos GIF: [GIF 1](https://github.com/Darknight99V/VC/blob/38d24250ee17ffa803f583d8778afd54d0934504/P5/gifs/edad1.gif) y [GIF 2](https://github.com/Darknight99V/VC/blob/38d24250ee17ffa803f583d8778afd54d0934504/P5/gifs/edad2.gif). También se puede observar en formato vídeo en los siguientes enlaces: [Vídeo 1](https://github.com/Darknight99V/VC/tree/a8f47bbccd7f9e091b2868512736626c971be753/P5/videos) y [Vídeo 2](https://github.com/Darknight99V/VC/blob/a8f47bbccd7f9e091b2868512736626c971be753/P5/videos/edad-2.mov).

<br><br>

## Filtro 2: Juego de la pelota

### Lógica del juego

Para el segundo "filtro" o aplicación, se empezó montando la lógica que debe tener el juego. Para ello, se detallaron una serie de objetos: *Ball*, *VisibleWall*, *Paddle* e *InvisibleWall*. Cada uno de estos cumple la siguiente función:

- *Ball*: Representación y lógica de movimiento de la pelota.
- *VisibleWall*: Delimitación del entorno de juego.
- *Paddle*: "Raqueta" que usa el jugador para mantener la pelota en juego.
- *InvisibleWall*: Límite situado debajo del *Paddle* para detectar que se ha perdido el juego, reseteando la posición de la pelota y el marcador.

Adicionalmente, se creó un 5º objeto que sirve de "orquestador" llamado *Game*, encargado de crear los objetos, actualizar el estado del juego y dibujarlo. A la hora de usarlo, hay que llamar a las siguientes funciones: *update(paddle_center_x)* y *draw(frame)*. Asimismo, en caso de querer modificar el juego, se pueden cambiar los parámetros con los que se construye *Game*. En la siguiente lista se pueden observar los valores que admite la función:

- screen_width
- screen_height
- wall_thickness
- ball_radius
- ball_gravity
- ball_max_fall_speed
- ball_max_rise_speed
- ball_initial_vx
- ball_initial_vy
- ball_max_horizontal_speed
- paddle_width
- paddle_height
- paddle_min_width
- paddle_shrink_per_level
- paddle_speed_multiplier
- points_per_level
- substeps

<br><br>

### Detección de ojos

Se usó como referencia el ejemplo dado en clase de [detectores de OpenCV](https://github.com/otsedom/otsedom.github.io/blob/main/VC/P5/VC_P5_detectores.ipynb). En primer lugar, se probó un primer acercamiento en el que sólo se usaba el detector MTCNN por su robustez. Tras hacer la implementación correspondiente, se notó un rendimiento de FPS bajo debido a la ausencia de GPU en el equipo. Es por ello que se probó a usar otro modelo DNN que detecta las caras y añadiendo Haar para la detección de ojos.

Tras esto, se pudo observar un mejor rendimiento en el juego pero una menor robustez, siendo que si se tiene gafas, luz muy brillante o se parpadea, se pierden los *landmarks* de los ojos. Por ello, se optó por la versión final que se puede encontrar en el cuaderno, en el que el usuario puede pulsar la tecla "d" (o "D") para cambiar el modelo que está detectando los *landmarks*. Esto se puede hacer en mitad de ejecución de la partida. 

<br><br>

### Resultados

A continuación, se puede observar un GIF de grabación de pantalla del juego con el modelo MTCNN clicando [aquí](https://github.com/Darknight99V/VC/blob/38d24250ee17ffa803f583d8778afd54d0934504/P5/gifs/pelota2.gif). En el [vídeo](https://github.com/Darknight99V/VC/blob/a8f47bbccd7f9e091b2868512736626c971be753/P5/videos/pelota-1.mov) se puede observar mejor la pérdida de *FPS*.

Por otro lado, se puede observar un GIF de grabación de pantalla del juego con el modelo DNN + Haar clicando [aquí](https://github.com/Darknight99V/VC/blob/38d24250ee17ffa803f583d8778afd54d0934504/P5/gifs/pelota1.gif). En el [vídeo](https://github.com/Darknight99V/VC/blob/a8f47bbccd7f9e091b2868512736626c971be753/P5/videos/pelota-2.mov) se puede observar mejor la pérdida de *landmarks* momentáneamente. 

<br><br>

## Comparación del modelo entrenado con Deepface Analyze

#### Dataset para comparación

Se eligió un dataset distinto del usado para el entrenamiento de nuestro modelo para una comparativa justa, que se puede encontrar [aquí](https://www.kaggle.com/datasets/trainingdatapro/age-detection-human-faces-18-60-years). Este dataset se eligió por sus pocas imágenes y que posee un rango de edad estimada, siendo así un candidato más que idóneo para la comparación debido a que el propósito del primer "filtro" es detectar un rango de edad. 

Por ello, se procedió a asegurarse que los datos están limpios y a estudiar su distribución. Además, se redimensionaron las imágenes a 224x224 porque son las dimensiones que recibe el modelo que se ha entrenado. 

```python
base_dir = "age_detection/"
ruta_salida = "age_comparation/"
extensiones_validas = {".jpg", ".jpeg", ".png"}
clases_validas = ["18-20", "21-30", "31-40", "41-50", "51-60"]

rutas, etiquetas = cargar_dataset(
    base_dir=base_dir,
    ruta_salida=ruta_salida,
    clases_validas=clases_validas,
    extensiones=extensiones_validas,
    img_size=224
)
```

![Distribución Dataset](https://github.com/Darknight99V/VC/blob/1b677a9a5d24ec92a09b6bed0e629896b57ff70a/P5/distribucion_dataset.png)

### Comparación y resultados

Tras esto, se procede con la comparativa. Se extraen los siguientes datos:

- Latencia total
- Latencia media
- Matriz de confusión normalizada
- Accuracy
- Fallos totales

Se considera un fallo que haya detectado una edad que no esté en los rangos establecidos. 

Los resultados obtenidos se pueden observar en las siguientes imágenes.

![Matriz de confusión 1](https://github.com/Darknight99V/VC/blob/1b677a9a5d24ec92a09b6bed0e629896b57ff70a/P5/cm_DeepFace.png)

![Métricas DeepFace](https://github.com/Darknight99V/VC/blob/88915e6cd510a30fcb7250f63dba7fd3603a4cac/P5/metrics_deepface.png)

![Matriz de confusión 2](https://github.com/Darknight99V/VC/blob/1b677a9a5d24ec92a09b6bed0e629896b57ff70a/P5/cm_Mi_Modelo.png)

![Métricas modelo propio](https://github.com/Darknight99V/VC/blob/88915e6cd510a30fcb7250f63dba7fd3603a4cac/P5/metrics_my_model.png)

Se puede apreciar que DeepFace desempeña un mejor rendimiento cuando se trata de identificar a adultos de entre 21 y 40 años, sobresaliendo concretamente el rango de 21-30 años. Sin embargo, para edades superiores, empieza a perder mucha precisión, dejando de acertar a partir de 50 años. Su precisión global es mayor que el modelo entrenado por nosotros, por un 13.34%. Asimismo, no detecta a nadie fuera de los rangos establecidos por el conjunto de datos. 

Por otro lado, el modelo entrenado por nosotros presenta un menor tiempo de ejecución, siendo aproximadamente 2.3 veces de media más rápido. Se puede observar en la matriz de confusión que el modelo predice, sobretodo en jóvenes de entre 18 y 30 años, edades fuera de los rangos establecidos. Esto se debe a que el modelo tiende a predecir edades menores a los 18 años cuando se pone a prueba. A pesar de tener una menor precisión, el modelo no muestra una concentración tan grande de predicciones de entre 21-40 años, si no que se encuentra más repartida a lo largo de los distintos rangos. 

<br><br>

## Uso de IA

Para la realización de la siguiente práctica, se apoyó en la IA para la creación de la lógica del segundo "filtro" y la selección y entrenamiento del modelo de predicción de edad.

## Especificaciones hardware

Para la ejecución del primer filtro se ha usado un procesador AMD Ryzen 7 7735U with Radeon Graphics (2.70 GHz). Para el segundo "filtro" se ha usado un AMD Ryzen 7 7730U with Radeon Graphics (2.00 GHz). Ambos en Windows.

Por otro lado, para el entrenamiento del modelo de predicción de edad, se ha usado una T4 de un Google Colab. 

