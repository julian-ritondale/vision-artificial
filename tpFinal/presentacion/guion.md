# Guion: Digitalización de tableros de ajedrez

Presentación de `slides.html` (15 slides). El mismo texto está en las notas del orador: tecla `N`.

- **Duración planificada:** 10:30 · 1508 palabras (≈ 11.6 min a 130 palabras por minuto).
- **Reparto:** P1 ≈ 3:25 · P2 ≈ 4:00 · P3 ≈ 3:05.
- **Integrantes:** Santino Colombo, Ignacio Correa y Julián Ritondale. Las notas usan P1, P2 y P3; asignen quién es quién.
- **Cambios de orador:** P1 → P2 al final de la slide 4 (Entrada) · P2 → P3 al final de la slide 9 (Piezas) · P3 → P1 al final de la slide 13 (Limitaciones).

## Controles de `slides.html`

| Tecla | Acción |
|---|---|
| → · espacio · clic | Siguiente slide |
| ← · clic en el borde izquierdo | Slide anterior |
| `F` | Pantalla completa |
| `N` | Mostrar u ocultar las notas |
| Inicio / Fin | Primera / última slide |

Las fuentes se cargan desde Google Fonts; sin conexión se usan Arial y Courier New.

## Resumen

| # | Slide | Quién | Tiempo | Palabras |
|---|---|---|---|---|
| 1 | Digitalización de tableros de ajedrez con visión artificial | P1 | 0:30 | 88 |
| 2 | Cargar una posición a mano | P1 | 0:40 | 109 |
| 3 | Cinco pasos de la foto al análisis | P1 | 0:45 | 94 |
| 4 | La foto y configuración adicional | P1 | 0:35 | 98 |
| 5 | Esquinas: dataset y entrenamiento | P2 | 0:45 | 133 |
| 6 | Encontrar el tablero con 8 keypoints | P2 | 0:50 | 99 |
| 7 | El mAP no alcanza | P2 | 0:50 | 143 |
| 8 | Piezas: dataset y entrenamiento | P2 | 0:45 | 119 |
| 9 | Detectar las piezas con YOLOv8n | P2 | 0:50 | 107 |
| 10 | De la foto a una grilla de 8×8 | P3 | 0:50 | 129 |
| 11 | De la grilla al FEN | P3 | 0:40 | 115 |
| 12 | Una foto real, de punta a punta | P3 | 0:45 | 84 |
| 13 | Limitaciones | P3 | 0:50 | 103 |
| 14 | Mejoras | P1 | 0:40 | 80 |
| 15 | ¡Gracias! | P1 | 0:15 | 7 |

---

## 1. Digitalización de tableros de ajedrez con visión artificial

**P1 · 0:30**

Hola, somos Santino Colombo, Ignacio Correa y Julián Ritondale. Les vamos a mostrar nuestro trabajo: una aplicación que digitaliza tableros de ajedrez con visión artificial. A la derecha está el recorrido completo: arriba la foto original; en el medio, la misma foto con el tablero y las piezas detectadas; y abajo, la posición ya cargada en Lichess, donde el motor marca con una flecha la mejor jugada. Yo arranco con el problema y el pipeline; [P2] cuenta los dos modelos y [P3] la parte geométrica y los resultados.

## 2. Cargar una posición a mano

**P1 · 0:40**

¿Por qué esto? Cuando jugás en un club o en un torneo sobre un tablero físico y querés analizar una posición, tenés que pasarla a la computadora a mano, casilla por casilla. Es lento y es muy fácil equivocarse: una pieza en la casilla de al lado y el análisis ya no sirve. Lo mismo pasa al estudiar con un libro o al revisar una partida con un profesor. Nuestro objetivo es reemplazar ese paso por una foto: la app devuelve la posición en FEN, la notación estándar de una posición en una línea de texto, y con un clic la abrís en el tablero de análisis de Lichess.

## 3. Cinco pasos de la foto al análisis

**P1 · 0:45**

Así queda el pipeline, en cinco pasos. Uno: un modelo YOLOv8 de pose encuentra ocho puntos clave del tablero. Dos: otro YOLOv8 detecta las piezas, doce clases, seis tipos por dos colores; corre sobre la foto completa, en paralelo con las esquinas. Tres: la homografía usa las esquinas para enderezar el tablero a 800 por 800 y ubicar cada pieza en su casilla. Cuatro: con esa grilla armamos el FEN y lo validamos con python-chess. Y cinco: generamos el link de análisis de Lichess, donde un motor evalúa la posición. Vamos paso por paso.

## 4. La foto y configuración adicional

**P1 · 0:35**

La interfaz está hecha con Gradio. El usuario sube una foto y la app muestra, en tres paneles, la foto, las esquinas encontradas y la posición detectada. Como la foto no dice de qué lado juegan las blancas, le pedimos que indique hacia dónde avanzan en la imagen. Si el modelo no encuentra bien las esquinas, se pueden marcar a mano con cuatro clics. Y como hay datos que una foto no muestra, el turno, los enroques y la captura al paso también se cargan acá. Con esto le paso a [P2], que va a contar los modelos.

## 5. Esquinas: dataset y entrenamiento

**P2 · 0:45**

Gracias. Antes del modelo, los datos. Para las esquinas usamos un dataset de Roboflow con 339 imágenes, un tablero por imagen. Lo dividimos en 253 imágenes de entrenamiento, 57 de validación y 29 de test. Entrenamos 100 épocas a 640 por 640, con batch 16, partiendo de pesos preentrenados. Un detalle importante: desactivamos el flip horizontal, porque al espejar la imagen los puntos intercambian lugares y el modelo aprendería un orden inconsistente. A la izquierda, las pérdidas: la de pose, que mide qué tan lejos quedan los keypoints, arranca en 9 y cae por debajo de 1 en unas 20 épocas; después las tres se estabilizan. A la derecha, el mAP de keypoints en validación: oscila al principio, llega a 1 alrededor de la época 20 y se mantiene estable hasta el final.

## 6. Encontrar el tablero con 8 keypoints

**P2 · 0:50**

El modelo encuentra el tablero a partir de 8 puntos: las 4 esquinas exteriores de la grilla y 4 interiores, una casilla hacia adentro. Lo planteamos como estimación de pose con YOLOv8n-pose: por cada tablero, el modelo devuelve las coordenadas de esos 8 puntos, siempre en el mismo orden. En test, el mAP de los keypoints da 0.995, el error medio por esquina es de unos 15 píxeles y el 95% de las esquinas cae dentro del 5% del tamaño del tablero. Abajo se ven los mejores casos de test: en verde la etiqueta y en rojo la predicción.

## 7. El mAP no alcanza

**P2 · 0:50**

Pero el mAP no alcanza. Solo el 58% de las esquinas cae dentro del 2% del tamaño del tablero, y unos pocos píxeles de error en una esquina tuercen toda la grilla: una pieza cerca del borde termina en la casilla vecina. A la derecha se ve: con las esquinas reales el tablero enderezado queda recto; con las predichas queda torcido y corrido. Por eso agregamos dos pasos. Primero, usamos los 8 puntos juntos: ajustamos una homografía con las 8 correspondencias, que promedia el error de cada punto, y recalculamos las 4 esquinas. Segundo, enderezamos el tablero y buscamos los bordes reales de las casillas con Sobel: picos de gradiente cerca de cada una de las 9 líneas esperadas, ajustados con una recta robusta. Lo repetimos tres veces y, si la corrección mueve una esquina más del 10% de la diagonal, la descartamos.

## 8. Piezas: dataset y entrenamiento

**P2 · 0:45**

Para las piezas usamos otro dataset de Roboflow: 693 imágenes con 7.083 cajas etiquetadas en 12 clases, seis piezas por dos colores. La división es 606 imágenes de entrenamiento, 58 de validación y 29 de test. El dataset está desbalanceado: hay unas 1.600 cajas de peones de cada color, contra 200 a 500 de cada una de las otras piezas, y las damas son las menos representadas. Entrenamos 50 épocas a 416 píxeles con batch 16. La pérdida de clasificación es la que más baja, de 4.2 a menos de 0.5. En validación, el mAP50 llega a 0.98 alrededor de la época 15, mientras que el mAP50-95, que exige cajas más ajustadas, sigue subiendo despacio hasta cerca de 0.82.

## 9. Detectar las piezas con YOLOv8n

**P2 · 0:50**

El detector es YOLOv8n, la versión más chica, y corre sobre la foto completa; en la app nos quedamos con las detecciones de confianza mayor a 0.25. En test logra una precisión de 0.966, un recall de 0.986 y un mAP50 de 0.979. El mAP50-95, que exige cajas más ajustadas, baja a 0.825. En la matriz de confusión casi todo está en la diagonal: los errores que quedan son confusiones entre rey y dama, y detecciones sobre el fondo. La clase más débil es la torre blanca, con un mAP50-95 de 0.745. Con eso le paso a [P3], que va a contar cómo juntamos las dos cosas.

## 10. De la foto a una grilla de 8×8

**P3 · 0:50**

Gracias. Ya tenemos esquinas y piezas; falta unirlas. Con las cuatro esquinas calculamos una homografía que lleva el tablero a una vista desde arriba de 800 por 800 píxeles, donde cada casilla mide 100. La caja de una pieza no sirve tal cual: la pieza es alta y, como ven a la derecha, en la vista cenital se estira sobre las casillas de atrás. Por eso usamos como ancla la base: el centro horizontal de la caja, a la altura del borde inferior menos un 10% del alto. Proyectamos ese punto y, dividiendo por 100, obtenemos fila y columna. Si dos piezas caen en la misma casilla, gana la de mayor confianza. Y según hacia dónde avanzan las blancas, rotamos las esquinas para que la fila 8 quede arriba.

## 11. De la grilla al FEN

**P3 · 0:40**

Con la grilla armamos el FEN. Se recorre fila por fila, de la 8 a la 1, como acá a la izquierda: cada casilla ocupada es una letra, mayúscula si la pieza es blanca, y las vacías seguidas se cuentan con un número. Por ejemplo, la fila 8 queda "r2k1r2". Después agregamos turno, enroques y captura al paso, pero filtrados: un enroque solo se conserva si el rey y la torre están en sus casillas iniciales, y la captura al paso solo si hay un peón que pudo haber avanzado dos. Por último, python-chess valida la posición, por ejemplo que haya un rey por bando, y el FEN completo va en el link de Lichess.

## 12. Una foto real, de punta a punta

**P3 · 0:45**

Este es el resultado sobre una de nuestras fotos. A la izquierda, la entrada; en el medio, la salida de la app, con el contorno del tablero, la grilla proyectada y las piezas detectadas; y a la derecha, la misma posición abierta en Lichess, donde el motor sugiere capturar la dama con el caballo. Se detectaron 27 piezas y cada una quedó en una casilla distinta. La posición es válida y, de los cuatro enroques que marcamos, la app descartó sola los tres imposibles.

## 13. Limitaciones

**P3 · 0:50**

También hay que mostrar dónde falla. Con un tablero de madera, distinto a los del dataset, la grilla queda corrida fuera del tablero y el modelo no detecta ninguna pieza. Con una foto desde otro ángulo, la grilla queda torcida y se pierden el rey y la torre blancos. Y como el FEN es todo o nada, un solo error ya da una posición incorrecta. Además, la orientación la tiene que indicar el usuario, y los dos datasets son chicos y de una sola fuente: casi todo es el mismo tablero de vinilo verde. Con esto le paso a [P1] para las mejoras.

## 14. Mejoras

**P1 · 0:40**

¿Qué mejoraríamos? Primero, integrar un motor de ajedrez dentro de la app, para analizar la posición sin salir de ella. Segundo, llevarla a la web o al celular, para sacar la foto durante la partida. Tercero, datasets más grandes: unir datasets de distintos tableros y piezas, para que el modelo no dependa de un solo tipo de tablero, que es justamente la limitación que vimos con el de madera. Y cuarto, más aumentos de perspectiva y fotos desde más ángulos.

## 15. ¡Gracias!

**P1 · 0:15**

Eso es todo. ¡Muchas gracias! ¿Tienen preguntas?
