"""Bucle de entrenamiento común a todos los métodos (rol B, GDA integrado por C).

method: source | oracle | gda_a | gda_b | gda_c | coral | dann
SGD con momento 0,9, muestreo equilibrado por lote, precisión mixta.
Hiperparámetros fijos; solo se ajustan con la validación de GLEAM.
Cada ejecución guarda su checkpoint y una fila en results.csv (en Drive).
"""
