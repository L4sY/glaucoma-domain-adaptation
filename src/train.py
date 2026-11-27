"""Bucle de entrenamiento común a todos los métodos (rol B).

Los métodos están en src/methods/ y se registran en METHODS.
SGD con momento 0,9, muestreo equilibrado por lote, precisión mixta.
Hiperparámetros fijos en DEFAULT_CFG; solo se ajustan con la validación de GLEAM.
Cada ejecución guarda su checkpoint y una fila en results.csv (en Drive).
"""
