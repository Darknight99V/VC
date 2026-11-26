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

## Filtro 1

<br><br>

### Selección y limpieza del dataset

Para el entrenamiento del modelo se ha usado el siguiente dataset [UTKFace](https://susanqq.github.io/UTKFace/) debido a su viabilidad técnica al poseer un número moderado de imágenes, aproximadamente 20.000, y tener anotado la edad exacta de la persona en la imagen, además de tener una sola persona por imagen. En primer lugar, se intentó obtener el dataset con las caras alineadas y recortadas ("Aligned&Cropped Faces"). Sin embargo, tras descubrir que el enlace no funcionaba, se pasó a descargar el dataset de ["In-the-wild Faces"](https://drive.google.com/drive/folders/1HROmgviy4jUUUaCdvvrQ8PcqtNg2jn3G). Este conjunto de datos tiene las etiquetas en los nombres de los archivos, con el siguiente formato: *[age]_[gender]_[race]_[date&time].jpg*. Para este caso, solo interesa la edad.

<br><br>

### Selección de modelo y entrenamiento

<br><br>

### Pipeline del filtro

<br><br>

### Resultados 

<br><br>

## Filtro 2

<br><br>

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

A continuación, se puede observar un GIF de grabación de pantalla del juego con el modelo MTCNN. Nótese los saltos entre *frames*.

Por otro lado, se puede observar un GIF de grabación de pantalla del juego con el modelo DNN + Haar. Nótese la pérdida de *landarmks* momentáneamente. 

## Uso de IA

Para la realización de la siguiente práctica, se apoyó en la IA para la creación de la lógica del segundo "filtro" y la selección y entrenamiento del modelo de predicción de edad.

## Especificaciones hardware

Para la ejecución del primer filtro se ha usado un procesador AMD Ryzen 7 7735U with Radeon Graphics (2.70 GHz). Para el segundo "filtro" se ha usado un AMD Ryzen 7 7730U with Radeon Graphics (2.00 GHz). Ambos en Windows.

Por otro lado, para el entrenamiento del modelo de predicción de edad, se ha usado una T4 de un Google Colab. 

