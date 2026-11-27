"""Carga y preparación de datos (rol A).

- GLEAM: imágenes SLO.jpg y etiquetas a binario (0 sin glaucoma, 1 cualquier estadio), partición oficial.
- GAMMA: recorte centrado en el disco óptico con la escala de GLEAM, 224x224.
- Particiones de validación cruzada estratificada (folds.csv, semilla fija).
- Normalizaciones: ninguna, grises, canal verde, igualación de histograma.
- Aumentos solo en entrenamiento: rotaciones, volteos, brillo y contraste.
"""
