"""Pérdidas de adaptación de dominio (rol C).

- Ld: regularización de la salida en el objetivo.
- Llr: pérdida de bajo rango (norma nuclear de Z + norma L1 de E).
- Ponderación de la fuente.
- Deep CORAL.
- Capa de inversión de gradiente y discriminador de dominio (DANN).
- Rampa de los pesos de adaptación: 2 / (1 + exp(-10 p)) - 1.
"""
