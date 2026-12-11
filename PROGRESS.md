# Progreso del proyecto

Lista de características de código, quién las hace y en qué estado están. El procedimiento para trabajar en una está en `WORKFLOW.md`, sección 5. Las tareas que no son código (memoria, exposición, correo a los tutores) se siguen en la *Checklist proyecto APIC* de Google Drive.

**Cómo se actualiza:** cada persona edita **solo las filas de sus características**: `En curso` al empezar y `Hecho` al terminar, cada vez con su commit. La columna *Rama* solo se rellena si la característica se hace en una rama aparte.

**Estados:** `Pendiente` · `En curso` · `Hecho` · `Bloqueada`

**Fechas clave:** 2/12 datos y modelo base listos · 8/12 resultados congelados · 12/12 entrega.

**Reparto (6/12):** A = Paula (cotas con normalización de imagen F16, Grad-CAM y memoria) · B = Marcos (datos, modelo, entrenamiento en dos fases, cotas, CORAL y DANN) · C = Iván (GDA, ablación y análisis del cambio de dominio)

## Características

### Semana 1 (hasta el 2/12): datos, modelo base y preparación

| ID | Característica | Rol | Límite | Depende de | Rama | Estado | Notas |
|---|---|---|---|---|---|---|---|
| F01 | Estructura del repositorio, README y flujo de trabajo | — | 27/11 | — | `main` | Hecho | |
| F02 | Carpeta `APIC/` en Drive con `data/` y `results/`, y datos originales descargados | B | 28/11 | — | — | Hecho | Zips subidos a `APIC/data/` el 7/12 (gleam 32 MB, gamma 9 MB) |
| F03 | GLEAM: carga de `SLO.jpg`, etiquetas a binario y partición oficial | B | 30/11 | F02 | | Hecho | `src/prep.py`: 720/240/240, 600 + 600 |
| F04 | GAMMA: recorte centrado en el disco con la escala de GLEAM, 224×224 | B | 30/11 | F02 | | Hecho | Detección automática; 14 de 200 corregidas a mano (`MANUAL_CENTERS`); `crop_check.png` y `crop_sheet.jpg` |
| F05 | `folds.csv`: 5 particiones estratificadas de GAMMA | B | 30/11 | F04 | | Hecho | 5 folds de 20, estratificados por grado, 10 sanas por fold |
| F06 | `get_gleam_loaders` y `get_gamma_loaders` con las 4 normalizaciones y aumentos | B | 2/12 | F03, F04, F05 | | Hecho | Probado con los datos reales; `show_normalizations` para la figura |
| F07 | `build_model` y `freeze_bn` | B | 1/12 | — | | Hecho | Probado con pesos aleatorios; en Colab descarga IMAGENET1K_V2 sin problemas |
| F08 | Fase 1: `train_source` y `train.run` con el método `source`, con guardado en Drive | B | 1/12 | F07 | | Hecho | La prueba corta funcionó (`B_01`). Configuración final: 40 épocas y lr 0,01, elegida con la validación de GLEAM (`A_02`); `DEFAULT_CFG` actualizado |
| F09 | `predict` y `binary_metrics` | B | 1/12 | — | | Hecho | Incluye ya `bootstrap_ci` y `recovered_fraction` (F25) |
| F10 | Cota inferior sin normalizar en los 5 folds | B | 2/12 | F06, F08, F09 | | Hecho | |
| F11 | Pérdidas de `losses.py` | C | 2/12 | — | | Hecho | Ecuaciones de Madadi et al. (2024); decisiones propias marcadas en los docstrings |
| F12 | Pruebas de las pérdidas con tensores aleatorios | C | 2/12 | F11 | | Hecho | `python -m pytest tests -q` |
| F13 | `extract_features`, `domain_distance`, `plot_tsne` y `channel_histograms` | C | 2/12 | F07 | | Hecho | `src/domain.py` y `tests/test_domain.py`. Añade `extract_embeddings` (salida de F, para F26) y `domain_loaders` (GLEAM test y las 200 de GAMMA, sin aumentos) |
| F27 | Fase 2: `set_phase2` (cabeza congelada, variantes `G` y `layer4`) y carga del checkpoint de la fase 1 en `train.run` | B | — | F07, F08 | | Hecho | Prueba corta en Colab el 7/12; usada en F21 y F22 |

### Semana 2 (3/12 a 8/12): referencias y adaptación

| ID | Característica | Rol | Límite | Depende de | Rama | Estado | Notas |
|---|---|---|---|---|---|---|---|
| F14 | Experimento 0: distancia entre dominios con cada normalización | C | 3/12 | F06, F13 | | Hecho | Ejecutado el 10/12 en local (RTX 4060). Dominios casi separables con cualquier normalización (dA ≈ 2); `gray` es la que más acerca (MMD 0,15 frente a 0,29 sin normalizar). `APIC/results/domain_gap.csv` y `figuras/dominio/` |
| F15 | Cota superior: método `oracle` en los 5 folds | B | 3/12 | F10 | | Hecho | |
| F16 | Cota inferior con grises, canal verde e histograma | A | 3/12 | F10 | | Hecho | Repetido el 8/12 con la fase 1 nueva. AUC GAMMA: gris 0,87, verde 0,86, histograma 0,89 |
| F17 | Elegir la normalización para GDA según F14 | todos | 4/12 | F14 | — | Hecho | `none` para todos los métodos (comparación homogénea con CORAL, DANN y GDA). En F14 `gray` acerca más los dominios (MMD 0,15 frente a 0,29), pero DANN con `gray` no mejora: −0,004 (G) y +0,014 (layer4), menos que la variación entre folds. `gray` se presenta como análisis extra; no se eligió con AUC de GAMMA |
| F18 | Método `gda_a` (Lc + Ld) | C | 4/12 | F11, F27 | | Hecho | Código de Paula. Prueba corta en Colab (T4) el 10/12: ~6 s / 20 iteraciones |
| F19 | Métodos `gda_b` (+ Llr) y `gda_c` (+ ponderación) | C | 5/12 | F18 | | Hecho | Código de Paula. Prueba corta: ~24 s / 20 iteraciones (Llr); con Llr ≈ 0,6 el umbral 0,1 deja Lw siempre activa |
| F20 | Ablación de GDA (a, b, c) en los 5 folds | C | 6/12 | F17, F19 | | Hecho | Con `norm=none`. 1.ª versión (`ld_weight`=1, G y layer4, 10/12): colapso de GAMMA en p≈0,5 (Ld ≈95 % de la pérdida con la cabeza congelada); AUC G 0,51/0,71/0,73, layer4 0,59/0,62/0,77 (a/b/c, 100 predicciones juntas). Guardada en `results_gda_ld1.csv` y `predictions_gda_ld1/`. 2.ª versión, relanzada el 10/12 solo con G y `ld_weight`=0,01 (elegido por la escala de las pérdidas, sin mirar AUC; decisión posterior a ver el colapso): AUC 0,85/0,82/0,83; gda_a ≈ cota inferior (0,85) y gda_b/c con sens 1,0 y espec 0,08 (domina Llr). Ninguna supera a no adaptar. Detalle en `resumen_gda_ld1_vs_ld001.csv` |
| F21 | Método `coral` en los 5 folds | B | 5/12 | F11, F27 | | Hecho | Ejecutado el 9/12 desde B_01 (Paula). AUC GAMMA 0,86 (G) y 0,85 (layer4) |
| F22 | Método `dann` en los 5 folds | B | 6/12 | F11, F27 | | Hecho | Ejecutado el 9/12 desde B_01 (Paula: folds 0 de layer4 y todos los de G; Marcos: folds 1–4 de layer4). AUC GAMMA 0,90 (G) y 0,89 (layer4) |
| F23 | Repetir las ejecuciones fallidas | todos | 7/12 | — | — | Pendiente | |
| F24 | **Resultados congelados** | todos | 8/12 | F15–F23 | — | Pendiente | A partir de aquí no se lanza nada más |

### Evaluación (9/12)

| ID | Característica | Rol | Límite | Depende de | Rama | Estado | Notas |
|---|---|---|---|---|---|---|---|
| F25 | `bootstrap_ci` y `recovered_fraction`; tablas finales | B | 9/12 | F24 | | Pendiente | Tablas de cotas, normalización, CORAL y DANN en la memoria (cap. 7); falta GDA|
| F26 | t-SNE antes y después de adaptar, con su distancia | C | 9/12 | F24 | | Hecho | Fold 0, salida de F. MMD: sin adaptar 0,153; DANN layer4 0,010; gda_c G (0,01) 0,326 (GAMMA aplastado en una curva por Llr). `figuras/dominio/tsne_antes_despues.png` y `domain_gap_adaptacion.csv` |

### Extras (solo si sobra tiempo)

| ID | Característica | Rol | Límite | Depende de | Rama | Estado | Notas |
|---|---|---|---|---|---|---|---|
| X1 | Tarea de 3 clases | — | — | F24 | | Pendiente | |
| X2 | AdaBN, TENT o FDA | — | — | F24 | | Pendiente | |
| X3 | Grad-CAM | A | — | F24 | | Hecho | `src/gradcam.py` y `A_03_gradcam.ipynb`; figuras en `APIC/results/figuras`|
| X4 | Segmentación de disco y copa | — | — | F24 | | Pendiente | |

## Hecho cuando

Criterio para dar cada característica por terminada.

- **F02:** los tres ven `APIC/` en `/content/drive/MyDrive/APIC` desde Colab (acceso directo en *Mi unidad*).
- **F03:** 720/240/240 imágenes en train/val/test; recuento de clases impreso y coherente (600 normales y 600 con glaucoma en total).
- **F04:** recortes de todas las imágenes de GAMMA guardados; una figura con 8 recortes de GAMMA junto a 8 de GLEAM muestra la papila centrada y a escala parecida.
- **F05:** `folds.csv` con una fila por imagen etiquetada de GAMMA y su fold; cada fold tiene una proporción de clases parecida.
- **F06:** un lote de cada loader tiene la forma y el tipo del contrato; una figura muestra la misma imagen con las 4 normalizaciones.
- **F07:** solo `layer4`, G/F y la cabeza tienen `requires_grad=True`; `model(x)` con `x` de `[2, 3, 224, 224]` da `[2, 2]`.
- **F08:** un entrenamiento corto termina, guarda el checkpoint en Drive y añade una fila a `results.csv`.
- **F27:** con pesos aleatorios, tras `set_phase2` la cabeza no tiene `requires_grad`; con `G` solo G y F lo tienen, y con `layer4` también `layer4`; un paso de entrenamiento no cambia los pesos de la cabeza.
- **F09:** con etiquetas y probabilidades inventadas, las métricas coinciden con las de `sklearn`.
- **F10:** 5 filas en `results.csv` con `method=source`, `norm=none`.
- **F11:** todas las funciones del contrato existen y devuelven un escalar con gradiente.
- **F12:** CORAL da 0 con dos lotes iguales; `ramp(0)=0` y `ramp(1)≈1`; `low_rank_loss` es menor para features parecidas que para aleatorias.
- **F13:** con features de dos gaussianas separadas, `domain_acc` sale cerca de 1 y la distancia A cerca de 2; con la misma gaussiana, cerca de 0,5 y 0.
- **F14:** tabla con `domain_acc`, distancia A y MMD para cada normalización, y un t-SNE por normalización.
- **F15, F16, F20, F21, F22:** 5 filas en `results.csv` por cada combinación de método y normalización (y de `train_from` en los métodos de adaptación).
- **F18, F19:** un entrenamiento corto en un fold termina y el registro muestra cada pérdida por separado.
- **F25:** tabla final con AUC, sensibilidad y especificidad, sus intervalos y la fracción recuperada de cada método.
- **F26:** figura de t-SNE de la cota inferior junto a la del mejor método, con la distancia A de cada uno.
