# Guía del proyecto: idea, estado y cómo seguir

*Última actualización: 6/12/2026.* Este documento resume en un solo sitio **qué vamos a hacer, por qué, qué hay ya hecho y por dónde seguir**. Complementa a `WORKFLOW.md` (reglas, responsables y contratos) y a `PROGRESS.md` (estado de cada característica). Si algo de aquí contradice a `WORKFLOW.md`, manda `WORKFLOW.md`.

---

## 1. La idea en una página

- **Problema.** Un clasificador de glaucoma entrenado con un tipo de imagen pierde rendimiento al aplicarlo a otro tipo de imagen (cambio de dominio).
- **Dominio fuente: GLEAM.** Imágenes SLO de campo ultra-amplio (Optos), con colores sintéticos, recortadas en la papila. Tienen etiquetas.
- **Dominio objetivo: GAMMA.** Retinografías en color convencionales del polo posterior. Sus etiquetas **solo se usan para evaluar** (salvo en el oráculo).
- **Tarea principal.** Binaria: sin glaucoma (0) frente a glaucoma (1).
- **Objetivo.** Medir cuánto rendimiento se pierde al pasar de GLEAM a GAMMA y cuánto se recupera con normalización de imagen y con adaptación a nivel de características (GDA como método principal; Deep CORAL y DANN como objetivo secundario).

**Principio que no se negocia:** las etiquetas de GAMMA nunca se usan para entrenar ni para elegir nada (hiperparámetros, épocas, normalización, variante). Solo para medir en el test de cada fold.

---

## 2. Entrenamiento en dos fases (cambio C5)

Es el único cambio de planteamiento respecto a la especificación entregada. Todo lo demás (métodos, objetivos, cotas y evaluación) se mantiene.

```
FASE 1 (una vez por normalización, solo GLEAM, pérdida Lc)
  imagen -> ResNet-50 hasta layer3 (fija, ImageNet) -> layer4 -> G -> F -> cabeza -> normal / glaucoma
                                                       [se entrenan: layer4, G, F y cabeza]

FASE 2 (por método y fold, GLEAM + GAMMA sin etiqueta, pérdidas del método)
  imagen -> ResNet-50 hasta layer3 (fija) -> layer4 -> G -> F -> cabeza CONGELADA -> normal / glaucoma
                                             [variante "layer4": se entrenan layer4, G y F]
                                                       [variante "G": se entrenan solo G y F]
```

- **Qué son G y F.** Dos capas pequeñas de GDA entre la ResNet-50 y la cabeza: G (2048 -> 512) extrae características generales, comunes a los dos dominios; F (512 -> 256) las refina. Cada una es lineal + ReLU + dropout 0,5, sin BatchNorm.
- **Por qué se congela la cabeza.** Es lo único que se aprendió con etiquetas de glaucoma, y en GAMMA no hay etiquetas con las que moverla de forma fiable. En la fase 2 la red solo aprende a sacar de las imágenes de GAMMA características que esa cabeza ya sabe interpretar: "acostumbrar al clasificador a las nuevas imágenes y a buscar patrones generales".
- **Las pérdidas de GDA siguen teniendo sentido.** Lc y Lw ya no cambian la cabeza, pero obligan al extractor a mantener separables las clases de GLEAM. Llr acerca las características de GAMMA a las de GLEAM y Ld frena la sobreconfianza en GAMMA.
- **Dos variantes de "hasta qué capa".** `train_from="G"` (más estable con pocas imágenes) y `train_from="layer4"` (más capacidad para absorber la diferencia de color y textura). **Se ejecutan las dos y la memoria concluye cuál rinde mejor**, como resultado; no se elige una con etiquetas de GAMMA para el resto.
- **En el código:** `models.set_phase2(model, train_from)` (ya hecho y probado).

---

## 3. Los datos reales

Descargados por Marcos el 6/12. **No van en Git**: se suben a Drive (`APIC/data/`).

### GLEAM (Kaggle, `zhangyiyinge/gleam-dataset`)
```
GLEAM/
├── all_samples/0001 ... 1200/   SLO.jpg (450x450, centrada en la papila), Thickness.jpg, VF.jpg
├── all_samples_label.csv        ID,Label  (0 normal, 1 temprano, 2 intermedio, 3 avanzado)
└── split/
    ├── trainset/ + trainsetlabel.csv   720
    ├── valset/   + valsetlabel.csv     240
    ├── testset/  + testsetlabel.csv    240
    └── *mis/                           variante con modalidades ausentes: NO se usa
```
- Solo usamos `SLO.jpg`. Etiqueta binaria: `Label > 0`. Reparto: 600 normales y 200 por estadio.
- Cuidado al leer los CSV: `testsetlabel.csv` lleva BOM (abrir con `encoding="utf-8-sig"`) y unos IDs llevan ceros (`0961`) y otros no (`1`). Normalizar con `int(ID)`.

### GAMMA (Hugging Face, `ctmedtech/GAMMA`)
```
GAMMA/
├── data/train/0001.jpg ... 0100.jpg    100 retinografías CON etiqueta
├── data/val/0101.jpg ... 0200.jpg      100 retinografías SIN etiqueta
├── grading/Glaucoma_grading/training/glaucoma_grading_training_GT.xlsx
│                                        columnas: data, non, early, mid_advanced (one-hot)
├── grading/.../multi-modality_images/   las mismas imágenes + volúmenes OCT (pesados, NO se usan)
├── fovea_localization_training_GT.xlsx  coordenadas de la fóvea (solo de las 100 etiquetadas)
└── mask_DC/train/                       VACÍA: no hay máscaras de disco y copa
```
- Etiquetadas: 50 normales, 26 tempranas, 24 progresivas. Binaria: `non == 0`.
- Tamaños variables (por ejemplo 1956x1934 y 2992x2000), fondo negro alrededor del círculo.

### Dos diferencias con la especificación (para la memoria)
*Cómo reflejarlas en la memoria: ver [`MEMORIA.md`](MEMORIA.md), secciones 3.2, 3.4 y 5.3.*

1. **Solo hay 200 retinografías públicas, no unas 300:** 100 etiquetadas y 100 sin etiqueta. En cada fold, la adaptación usa unas 180 imágenes sin etiqueta (las 100 sin etiqueta + 80 etiquetadas de los otros folds, sin mirar su etiqueta).
2. **No hay máscaras de disco y copa** (cambio **C6**). El recorte de la papila se hará con **detección automática del disco óptico** (la zona más brillante del fondo de ojo), con el lado del recorte ajustado para que el disco ocupe la misma proporción que en GLEAM, y con una figura de comprobación (8 recortes de GAMMA junto a 8 de GLEAM).

### Preparación y qué subir a Drive (hecho el 6/12)
Los datos se preparan **una vez, en local**, con `src/prep.py` (no necesita PyTorch):
```
python -m src.prep <carpeta GLEAM> <carpeta GAMMA> data
```
Genera en `data/` (ignorada por Git) las carpetas `gleam/` y `gamma/` con las imágenes, `index.csv` y `folds.csv`, las figuras de comprobación `crop_check.png` y `crop_sheet.jpg`, y en `data/para_drive/` los dos zip que se suben a `APIC/data/`:
- `gleam.zip` (32 MB): las 1200 SLO y `gleam/index.csv` (id, grado, etiqueta binaria, partición oficial).
- `gamma.zip` (9 MB): los 200 recortes del disco (450×450), `gamma/index.csv` y `gamma/folds.csv`.

**Recorte de GAMMA (C6).** La detección automática combina brillo local y densidad de vasos. En 14 de las 200 imágenes caía en una arcada vascular o en el halo del borde; su centro se corrigió a mano (`MANUAL_CENTERS` en `prep.py`, columna `manual` en `index.csv`). El lado del recorte es 5 veces el diámetro estimado del disco (0,11 del campo), para que el disco ocupe una proporción parecida a la de GLEAM.

**Folds.** 5 folds de 20 imágenes, estratificados por grado (10 sanas y 10 con glaucoma en cada uno), semilla 42.

---

## 4. Experimentos (como en la especificación)

| Experimento | Qué se entrena | Para qué |
|---|---|---|
| 0. Análisis del cambio de dominio | Nada (features del modelo) | t-SNE, distancia A, MMD e histogramas R/G/B, antes y después de adaptar |
| 1. Cota inferior (`source`) | Fase 1 | Rendimiento en GAMMA sin adaptar |
| 2. Cota superior (`oracle`) | Con etiquetas de GAMMA, validación cruzada | Rendimiento máximo esperable |
| 3. Normalización de imagen | Fase 1 con cada normalización | Grises, canal verde, igualación de histograma |
| 4. GDA (principal), ablación | Fase 2, dos variantes | (a) Lc + Ld, (b) + Llr, (c) + ponderación de la fuente |
| 5. Deep CORAL y DANN (secundario) | Fase 2, dos variantes | Alternativas de adaptación |

**Evaluación:** validación cruzada estratificada de 5 folds sobre las 100 etiquetadas de GAMMA (`folds.csv`, semilla 42). En el fold k, test = fold k; objetivo sin etiqueta = los otros 4 folds (sin etiqueta) + las 100 sin etiqueta. Métricas: AUC, exactitud, sensibilidad, especificidad, matriz de confusión, IC 95 % por bootstrap y **fracción recuperada** entre las cotas. Todo a `results.csv` en Drive.

---

## 5. Mapa del código

**Reparto de roles (6/12):** **A (cotas con normalización de imagen, Grad-CAM y memoria) = Paula** · **B (datos, modelo base, entrenamiento en dos fases, cotas, CORAL y DANN) = Marcos** · **C (GDA, ablación y análisis del cambio de dominio) = Iván**. `losses.py` y sus pruebas los escribió Marcos, pero su responsable a partir de ahora es el rol C.

| Fichero | Rol | Estado | Qué contiene |
|---|---|---|---|
| `src/models.py` | B | Hecho | `build_model` (ResNet-50 + G/F + cabeza), `embed` (salida de F), `freeze_bn`, `set_phase2`, `trainable_parameters` |
| `src/losses.py` | C | Hecho | `ramp`, `ld_loss`, `low_rank_loss` (Llr por ALM), `source_weights`, `weighted_ce`, `coral_loss`, `GradReverse`, `DomainDiscriminator`, `domain_loss` |
| `src/evaluate.py` | B | Hecho | `predict`, `binary_metrics`, `bootstrap_ci`, `recovered_fraction` |
| `src/utils.py` | todos | Hecho | Rutas de Drive, `set_seed`, `append_result` |
| `tests/` | — | Hecho | 31 pruebas con datos sintéticos (`python -m pytest tests -q`) |
| `src/prep.py` | B | Hecho | Preparación en local: GLEAM, recorte automático de GAMMA, `folds.csv`, figuras de comprobación |
| `src/data.py` | B | Hecho | Loaders de GLEAM y GAMMA con las 4 normalizaciones y aumentos |
| `src/train.py` | B | Hecho (falta probar en Colab) | `train_source` (fase 1), `run` (cotas y fase 2), `run_all` (lanza lo que falte), guardado en Drive |
| `src/methods/source.py`, `coral.py`, `dann.py` | B | Hecho | Un `step()` por método (y `setup()` en DANN para el discriminador) |
| `src/methods/gda.py` | C | Hecho | `setup()` (discriminador de la ponderación) y `step()` de `gda_a`, `gda_b` y `gda_c` |
| `src/domain.py` | C | Hecho | Features (2048 y salida de F), loaders sin aumentos, distancia A, MMD, t-SNE, histogramas |
| `notebooks/` | cada uno | Solo plantilla | Notebooks que llaman a funciones de `src/` (sin lógica dentro) |

Las firmas exactas de cada función están en `WORKFLOW.md`, sección 4. **No se cambian sin acordarlo.**

### Qué comprueba cada prueba (`tests/`)

Todas usan datos sintéticos y pesos sin preentrenar (`pretrained=False`), así que no necesitan los datos reales, internet ni GPU. Se ejecutan desde la raíz del repositorio con `python -m pytest tests -q` y deben dar `31 passed`. Las pruebas 1 a 11 están en `tests/test_basico.py`, las 12 a 21 en `tests/test_datos_y_train.py`, las 22 a 27 en `tests/test_gda.py` y las 28 a 31 en `tests/test_domain.py`. En Colab con GPU, las 18-21 fallan porque crean el modelo en CPU y `_fit` manda los lotes a la GPU; se ejecutan con `CUDA_VISIBLE_DEVICES="" python -m pytest tests -q`.

| # | Prueba | Característica | Qué comprueba | Por qué importa |
|---|---|---|---|---|
| 1 | `test_modelo_congelado_y_formas` | F07 | En la fase 1 solo `layer4`, G, F y la cabeza tienen gradiente; una imagen `[2, 3, 224, 224]` da logits `[2, 2]` y features `[2, 2048]` | Que se congela justo lo que dice la regla 3 y que las formas cumplen el contrato |
| 2 | `test_freeze_bn_no_actualiza_estadisticas` | F07 | Tras `model.train()` + `freeze_bn`, pasar un lote no cambia la media acumulada de una BatchNorm de `layer3` | Si cambiara, las estadísticas de ImageNet se mezclarían con las de GLEAM y GAMMA |
| 3 | `test_metricas_coinciden_con_sklearn` | F09 | AUC, sensibilidad y especificidad de `binary_metrics` coinciden con las calculadas a mano y con `sklearn`; `recovered_fraction(0,75; 0,6; 0,9)` da 0,5 | Que las métricas de la memoria están bien calculadas |
| 4 | `test_rampa` | F12 | `ramp(0) = 0` y `ramp(1) ≈ 1` | Las pérdidas de adaptación empiezan apagadas y acaban con peso completo |
| 5 | `test_coral_y_ld` | F12 | CORAL entre dos lotes iguales da 0; Ld con todas las salidas en 0,5 da 0 | Comprueba los mínimos teóricos de las dos pérdidas |
| 6 | `test_bajo_rango` | F12 | Llr es menor entre features parecidas que entre features aleatorias; la solución del ALM cumple X_t = X_s·Z + E | Que Llr mide de verdad la discrepancia entre dominios y que el solver converge |
| 7 | `test_escalares_con_gradiente` | F11 | Llr, CORAL y la pérdida del discriminador devuelven un escalar con gradiente | Sin gradiente no podrían entrenar la red |
| 8 | `test_inversion_de_gradiente_y_pesos` | F11 | `grad_reverse(x, 0,5)` multiplica el gradiente por −0,5; los pesos de la fuente tienen media 1 y no tienen gradiente | La base de DANN y de la ponderación Lw de GDA |
| 9 | `test_fase2_congela_la_cabeza` | F27 | Tras `set_phase2`, con `"G"` solo entrenan G y F; con `"layer4"`, también `layer4` | Que el cambio C5 congela lo que debe en cada variante |
| 10 | `test_fase2_un_paso_no_mueve_la_cabeza` | F27 | Un paso real de entrenamiento en la fase 2 cambia `layer4` y sus BatchNorm, pero la cabeza queda idéntica | Comprueba C5 en la práctica, no solo con `requires_grad` |
| 11 | `test_fase2_con_G_congela_bn_de_layer4` | F27 | Con `"G"`, tras `train()` + `freeze_bn`, las BatchNorm de `layer4` quedan en `eval()` | Una capa congelada no debe adaptar sus estadísticas a la mezcla de dominios |

| 12 | `test_folds_estratificados_y_sin_repetir` | F05 | 5 folds de 20, 10 sanas por fold, cada imagen en uno solo y la misma partición al repetir | Regla 2: todos los métodos usan las mismas particiones |
| 13 | `test_detecta_el_disco_en_una_retinografia_sintetica` | F04 | En una retinografía dibujada, con halo en el borde, `detect_disc` encuentra el disco | La pieza central de C6 |
| 14 | `test_recorte_centrado_con_relleno` | F04 | El recorte tiene el lado pedido aunque el disco esté en el borde (se rellena de negro) | Los discos pegados al borde no rompen el recorte |
| 15 | `test_normalizaciones_dan_tensor_del_contrato` | F06 | Con las 4 normalizaciones, en train y en test, sale un tensor float `[3, 224, 224]` | Contrato de `data.py` |
| 16 | `test_ajuste_de_histograma_no_toca_el_fondo_negro` | F06 | El ajuste de histograma cambia el campo y deja negro el fondo | Si no, el fondo de GAMMA se llenaría de ruido de colores |
| 17 | `test_particion_de_gamma_sin_fugas` | F05, F06 | En cada fold, test (20) no aparece en `target` (180) ni en `labeled` (80) | Regla 1: las etiquetas de test nunca se usan al adaptar |
| 18-21 | `test_fase2_entrena_extractor_y_no_la_cabeza` | F21, F22, F27 | CORAL y DANN, con `G` y con `layer4`: cambian G/F (y el discriminador), no la cabeza ni `layer3`; `layer4` solo con `"layer4"` | C5 funcionando dentro del bucle real de entrenamiento |
| 22-27 | `test_gda_entrena_extractor_y_no_la_cabeza` | F18, F19 | `gda_a`, `gda_b` y `gda_c`, con `G` y con `layer4`: cambian G/F, no la cabeza; `layer4` solo con `"layer4"`; el discriminador solo cambia en `gda_c`; cada pérdida se registra por separado | GDA respeta C5 y su ablación activa solo las pérdidas de cada variante |
| 28 | `test_distancia_con_dominios_separados` | F13 | Con dos gaussianas separadas, `domain_acc` > 0,95, distancia A > 1,8 y MMD claramente positivo | Que las medidas detectan un cambio de dominio cuando lo hay |
| 29 | `test_distancia_con_el_mismo_dominio` | F13 | Con la misma gaussiana, `domain_acc` cerca de 0,5, distancia A cerca de 0 y MMD cerca de 0 | Que no se inventan distancia donde no la hay (por eso se equilibran los dominios) |
| 30 | `test_extraccion_de_features_y_de_la_salida_de_F` | F13 | `extract_features` da `[N, 2048]` y `extract_embeddings` `[N, 256]`, con lotes `(x, y)` o solo `x`, y el modelo vuelve al modo en que estaba | Contrato de `domain.py` y que no deja el modelo en `eval()` a mitad de un entrenamiento |
| 31 | `test_figuras_se_guardan` | F13 | `plot_tsne` y `channel_histograms` terminan y guardan la figura, con fondo negro en la imagen | Las figuras del experimento 0 y de F26 |

Al añadir una función nueva, añadid su prueba aquí y una fila a esta tabla.

---

## 6. Cómo seguir

Orden recomendado; cada paso desbloquea los siguientes. Los IDs son los de `PROGRESS.md`.

1. ✅ **Preparación de datos (F03, F04, F05), Marcos.** Hecho en local con `src/prep.py` (sección 3).
2. **Datos a Drive (F02), Marcos.** Subir `data/para_drive/gleam.zip` y `gamma.zip` a `APIC/data/` y compartir la carpeta `APIC/`.
3. ✅ **Loaders (F06), Marcos.** `src/data.py`, probados con los datos reales.
4. **Fase 1, cotas y alternativas en Colab (F08, F10, F15, F21, F22, F27), Marcos.** El código está hecho y probado en CPU; falta ejecutarlo en Colab con `notebooks/B_01_fases_y_cotas.ipynb` (primero la prueba corta).
5. **GDA (F18, F19), Iván.** Escribir `step()` en `src/methods/gda.py` siguiendo `coral.py` y `dann.py`: un solo lote con GLEAM y GAMMA concatenados, pérdidas sobre `model.embed(...)` (salida de F), y si hace falta el discriminador para Lw, crearlo en `setup()`. `train.run` ya hace la fase 2 (carga la fase 1, `set_phase2`, optimizador, `freeze_bn`).
6. **Experimento 0 (F13, F14), Iván (C)**, y elección de normalización con distancia A y MMD (F17), nunca con etiquetas de GAMMA.
7. **GDA y su ablación (F18 a F20), Iván (C); CORAL y DANN (F21, F22), Marcos (B)**, con las dos variantes de `train_from`.
8. **Cotas con normalización de imagen (F16), Paula (A)**, en cuanto estén F06 y F10: grises, canal verde e igualación de histograma.
9. **Memoria, Paula (A)** con apoyo de todos: aplicar los puntos de [`MEMORIA.md`](MEMORIA.md) y redactar resultados según vayan saliendo. **Grad-CAM (X3), Paula (A)** si da tiempo.

**Cómo probar sin datos:** todas las funciones de modelo, pérdidas y métricas tienen pruebas con tensores aleatorios. Al añadir una función nueva, añadid su prueba en `tests/`.

---

## 7. Cambios respecto a la especificación (para la memoria)

La lista de cambios (C1 a C6) y todo lo que hay que cambiar o añadir en cada sección de la memoria está en [`MEMORIA.md`](MEMORIA.md). Se mantiene solo allí para que no se desactualice.

---

## 8. Decisiones abiertas

- Nuevas fechas en `PROGRESS.md` (las actuales ya han pasado).
- Tarea de 3 clases y segmentación de disco y copa: solo si sobra tiempo.
