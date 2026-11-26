# Plan: slides del TP Final (foto de tablero → FEN)

## Contexto
Necesitan una presentación de ~10 min sobre `tpFinal/` (app Gradio: foto de tablero → esquinas con YOLOv8n-pose → piezas con YOLOv8n → homografía → FEN → link a Lichess). Requisitos: HTML que use las imágenes de `tpFinal/samples/`, estética de tablero de ajedrez con alto contraste y tipografía grande y simple, guion dividido en Persona 1/2/3, y secciones de portada, problema, pipeline, una slide por paso, y limitaciones y mejoras.

Datos relevados: no hay capturas ni GIF de la app en el repo. Las únicas imágenes de los modelos son los PNG embebidos en los notebooks, porque `runs/` y `artifacts/` vivían en Colab. `sample5.jpg` es WebP aunque diga `.jpg`, pero los navegadores lo muestran igual.

## Entregables (carpeta nueva `tpFinal/presentacion/`)
1. `slides.html`: un solo archivo, sin frameworks. Navega con ←/→, barra espaciadora y clic. Atajos: `F` pantalla completa, `N` muestra las notas del orador. Contador de slides y relación 16:9 escalada a la ventana. Referencia las muestras con rutas relativas `../samples/sampleN.jpg` y las imágenes extraídas con `img/...`.
2. `img/`: PNG sacados de los outputs de los notebooks con un script de Python de solo lectura sobre los `.ipynb` (decodifica base64 → archivo). Nombres:
   - esquinas: `corners_gt.png` (c12), `corners_curves.png` (c21), `corners_best.png` / `corners_worst.png` (c31), `corners_rectify.png` (c33)
   - piezas: `pieces_classes.png` (c15), `pieces_curves.png` (c23), `pieces_confusion.png` (c30), `pieces_best.png` / `pieces_worst.png` (c33)
3. `img/demo.gif` (o `demo.png`) de la app funcionando: levanto la app en local **sin `share=True`** (`python -c "import main; main.demo.launch(share=False)"`, sin tocar `main.py`). Con Playwright subo `sample3.jpg`, elijo "Right" y aprieto Analyze, tomando capturas en cada paso. Con Pillow armo un GIF de 3-4 cuadros: subida → esquinas → resultado + FEN.
4. `guion.md`: guion completo dividido por persona, con tiempo por slide, texto hablado y transiciones entre personas. El mismo texto va como notas del orador en cada slide.

## Estilo visual
- Paleta de tablero: crema `#F0D9B5` y marrón `#B58863` solo en bordes y franjas decorativas (patrón de casillas con CSS `conic-gradient`). Los fondos de contenido son lisos: casi negro `#1B1B1B` con texto blanco, o crema con texto `#111`. El contraste supera AA.
- Fuente del sistema sans (`system-ui, Segoe UI, Arial`). Títulos de ~56px, cuerpo ≥ 28px, máximo unas 5 viñetas por slide. Las métricas van en "tiles" grandes.
- Íconos de piezas Unicode (♔♞) como acentos.

## Estructura (13 slides, ~10 min)
| # | Slide | Contenido | Quién | Tiempo |
|---|---|---|---|---|
| 1 | Portada | "De la foto al FEN": digitalización de tableros con visión artificial · Visión Artificial · "2C 2026" (fecha elegida por el equipo) · los 3 integrantes · demo.gif | P1 | 0:30 |
| 2 | Problema / caso de uso | Pasar a mano una posición física a un análisis digital es lento y propenso a errores (clubes, torneos, estudio). Objetivo: foto → FEN → análisis en Lichess | P1 | 0:50 |
| 3 | Pipeline | Diagrama de 6 cajas: Foto → Esquinas (YOLOv8n-pose) → Refinamiento → Piezas (YOLOv8n) → Homografía + casillas → FEN + validación → Lichess | P1 | 0:50 |
| 4 | Input y UI | Gradio, subir foto (sample1/3/5), guía de orientación "Direction white moves", esquinas manuales como alternativa, turno/enroque/al paso | P1 | 0:40 |
| 5 | Modelo de esquinas | Dataset Roboflow (339 imgs, 8 keypoints), YOLOv8n-pose, 100 épocas, 640, fliplr=0. Tiles: mAP50-95 0.995 · error medio 15 px · PCK@5% 0.95. Imágenes: corners_gt + corners_best | P2 | 1:10 |
| 6 | Refinamiento de esquinas | "El mAP no alcanza": homografía con 8 puntos + ajuste a las líneas reales (Sobel, perfiles, polyfit robusto, 3 iteraciones, límite del 10%). Imagen: corners_rectify | P2 | 0:50 |
| 7 | Modelo de piezas | Roboflow chess-pieces (606/58/29, 12 clases), YOLOv8n, 50 épocas, 416. Tiles: P 0.966 · R 0.986 · mAP50 0.979 · mAP50-95 0.825. Clase más débil: white-rook. Imágenes: pieces_confusion + pieces_best | P2 | 1:10 |
| 8 | Homografía y casillas | Vista cenital de 800×800, casillas de 100px, anclaje en la base de la pieza (y2 − 10% de la altura), si hay conflicto gana la mayor confianza, rotación según la orientación | P3 | 0:50 |
| 9 | FEN + validación | Filas → FEN, enroque y captura al paso filtrados, `python-chess` `is_valid()`, link a Lichess analysis | P3 | 0:40 |
| 10 | Resultado / demo | sample3 de entrada → captura de salida con la grilla y el FEN | P3 | 0:40 |
| 11 | Limitaciones | Otros modelos de tablero y piezas (ver sample4: madera), perspectivas distintas a las del dataset, un error arruina el FEN, la orientación es manual, datasets chicos y de origen único | P3 | 0:50 |
| 12 | Mejoras | Las del equipo: motor (Stockfish) integrado, deploy web/móvil para fotografiar durante la partida, más datos y aumentos de perspectiva. **Propuestas nuestras:** inferir piezas a 416 para igualar el entrenamiento (hoy 640 con letterbox), detectar la orientación automáticamente (coordenadas impresas o posición de los reyes), `cornerSubPix`, seguimiento temporal en video para validar jugadas legales, evaluación de punta a punta (precisión de FEN) | P3 (o P1 cierra) | 1:00 |
| 13 | Gracias / preguntas | Integrantes + link al repo | P1 | 0:15 |

Total ≈ 10:15. Reparto: P1 ≈ 3:05, P2 ≈ 3:10, P3 ≈ 4:00. Para equilibrar, P1 puede presentar "Mejoras".

## Verificación
- Abro `slides.html` con Playwright (`file://`). Navego todas las slides y saco capturas a 1920×1080 y a 1280×720 para revisar que no haya texto cortado, que las imágenes carguen (incluida sample5 WebP) y que se lea bien.
- Reviso que el guion leído a ~130 palabras/min dé unos 10 min.
- No se modifica ningún archivo existente del TP. Solo se agrega `tpFinal/presentacion/`.
