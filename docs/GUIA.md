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
1. **Solo hay 200 retinografías públicas, no unas 300:** 100 etiquetadas y 100 sin etiqueta. En cada fold, la adaptación usa unas 180 imágenes sin etiqueta (las 100 sin etiqueta + 80 etiquetadas de los otros folds, sin mirar su etiqueta).
2. **No hay máscaras de disco y copa** (cambio **C6**). El recorte de la papila se hará con **detección automática del disco óptico** (la zona más brillante del fondo de ojo), con el lado del recorte ajustado para que el disco ocupe la misma proporción que en GLEAM, y con una figura de comprobación (8 recortes de GAMMA junto a 8 de GLEAM).

### Qué subir a Drive
Solo lo necesario, para que copiar a Colab sea rápido:
- `APIC/data/gleam.zip`: `all_samples/*/SLO.jpg`, `all_samples_label.csv` y los tres CSV de `split/` (train, val, test).
- `APIC/data/gamma.zip`: `data/train`, `data/val` y `glaucoma_grading_training_GT.xlsx`.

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

**Reparto de roles:** **A (datos y normalización) = Paula** · **B (modelo base, entrenamiento, cotas, CORAL y DANN) = Marcos** · **C (GDA, ablación y análisis del cambio de dominio) = Iván**. `losses.py` y sus pruebas los escribió Marcos, pero su responsable a partir de ahora es el rol C.

| Fichero | Rol | Estado | Qué contiene |
|---|---|---|---|
| `src/models.py` | B | Hecho | `build_model` (ResNet-50 + G/F + cabeza), `freeze_bn`, `set_phase2`, `trainable_parameters` |
| `src/losses.py` | C | Hecho | `ramp`, `ld_loss`, `low_rank_loss` (Llr por ALM), `source_weights`, `weighted_ce`, `coral_loss`, `GradReverse`, `DomainDiscriminator`, `domain_loss` |
| `src/evaluate.py` | B | Hecho | `predict`, `binary_metrics`, `bootstrap_ci`, `recovered_fraction` |
| `src/utils.py` | todos | Hecho | Rutas de Drive, `set_seed`, `append_result` |
| `tests/test_basico.py` | — | Hecho | 11 pruebas con tensores aleatorios (`python -m pytest tests -q`) |
| `src/data.py` | A | Pendiente | Carga de GLEAM y GAMMA, recorte de la papila, `folds.csv`, normalizaciones, loaders |
| `src/train.py` | B | Pendiente | `train_source` (fase 1) y `run` (bucle común, guardado en Drive) |
| `src/methods/*.py` | B y C | Pendiente | Un `step()` por método: `source`, `gda` (a, b, c), `coral`, `dann` |
| `src/domain.py` | C | Pendiente | Features, distancia A, MMD, t-SNE, histogramas |
| `notebooks/` | cada uno | Solo plantilla | Notebooks que llaman a funciones de `src/` (sin lógica dentro) |

Las firmas exactas de cada función están en `WORKFLOW.md`, sección 4. **No se cambian sin acordarlo.**

### Qué comprueba cada prueba (`tests/test_basico.py`)

Todas usan tensores aleatorios y pesos sin preentrenar (`pretrained=False`), así que no necesitan datos, internet ni GPU. Se ejecutan desde la raíz del repositorio con `python -m pytest tests -q` y deben dar `11 passed`.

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

Al añadir una función nueva, añadid su prueba aquí y una fila a esta tabla.

---

## 6. Cómo seguir

Orden recomendado; cada paso desbloquea los siguientes. Los IDs son los de `PROGRESS.md`.

1. **Datos a Drive (F02), Marcos (ya tiene los datos descargados).** Crear los dos zip ligeros de la sección 3 y subirlos a `APIC/data/`.
2. **Preparación de datos (F03, F04, F05), Paula (A).** GLEAM con la partición oficial; recorte automático de GAMMA con su figura de comprobación; `folds.csv` estratificado sobre las 100 etiquetadas.
3. **Loaders (F06), Paula (A).** `get_gleam_loaders` y `get_gamma_loaders` con las 4 normalizaciones, según el contrato.
4. **Fase 1 y cota inferior (F08, F10), Marcos (B).** `train_source`, `run("source", ...)` y guardado en Drive. Se puede escribir antes de tener los loaders, probándolo con tensores aleatorios.
5. **Fase 2 en `run` (F27), Marcos (B).** Cargar el checkpoint de la fase 1, llamar a `set_phase2(model, cfg["train_from"])`, crear el optimizador con `trainable_parameters` y llamar a `freeze_bn` tras cada `model.train()`.
6. **Experimento 0 (F13, F14), Iván (C)**, y elección de normalización con distancia A y MMD (F17), nunca con etiquetas de GAMMA.
7. **GDA y su ablación (F18 a F20), Iván (C); CORAL y DANN (F21, F22), Marcos (B)**, con las dos variantes de `train_from`.

**Cómo probar sin datos:** todas las funciones de modelo, pérdidas y métricas tienen pruebas con tensores aleatorios. Al añadir una función nueva, añadid su prueba en `tests/`.

---

## 7. Cambios respecto a la especificación (para la memoria)

| Cambio | Qué cambia | Secciones afectadas |
|---|---|---|
| C1 | Fecha de entrega | Ya registrado |
| C2 | GDA no tiene código público: se reimplementa | Ya registrado |
| C3 | Backbone congelado hasta `layer3` | Ya registrado |
| C4 | Google Colab en lugar de las GPU de los portátiles | Ya registrado |
| **C5** | Entrenamiento en dos fases; en la fase 2 la cabeza se congela y solo se reentrena el extractor (G y F, o también `layer4`); se comparan las dos variantes | 5.1, 5.2 y figura 5.1, 5.4.4, 5.7 |
| **C6** | GAMMA público sin máscaras de disco y copa: recorte con detección automática del disco | 3.2, 3.4, 5.3 |

Además hay que corregir un dato en 3.2 y 3.4: GAMMA tiene 100 imágenes etiquetadas y **100** sin etiqueta (no ~200).

---

## 8. Decisiones abiertas

- Nuevas fechas en `PROGRESS.md` (las actuales ya han pasado).
- Tarea de 3 clases y segmentación de disco y copa: solo si sobra tiempo.
