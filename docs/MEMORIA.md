# Cambios pendientes en la memoria

*Última actualización: 6/12/2026.* Lista de lo que hay que cambiar o añadir en la memoria (Overleaf) respecto a la especificación entregada el 18/11 (`latex_biomed.pdf`), ordenada por sección. Incluye los puntos de la sección «Cambios para el LaTeX» de la *Checklist proyecto APIC* (Drive, 3/12) y los decididos después (C5, C6). Este fichero es ahora la referencia: si algo cambia, se actualiza aquí. No es texto para copiar: son los **puntos que deben quedar claros**. La explicación de la idea está en [`GUIA.md`](GUIA.md); este documento solo dice qué tiene que reflejar la memoria.

**Instrucciones para la IA que redacte la memoria.** Antes de escribir o revisar cualquier sección, lee este documento y aplica todos los puntos de esa sección. Redacta en español, con el estilo de la especificación. No cambies nada más del planteamiento: lo que no aparece aquí se mantiene como en la especificación. Las referencias bibliográficas nuevas están al final.

**Cómo mantenerlo.** Al terminar un punto, marca la casilla (`[x]`). Si sale algo nuevo que deba ir en la memoria, añádelo en su sección.

---

## Resumen de los cambios

Solo se marcan como cambio (Cn) las **modificaciones de algo que ya estaba en la especificación**. Los añadidos nuevos y los cambios de formato no se marcan.

| Id | Tipo | Qué cambia | Secciones afectadas |
|---|---|---|---|
| C1 | Modificación | Fecha de entrega: 12/12/2026, no 17/12 | Calendario, diagrama de Gantt |
| C2 | Modificación | GDA no tiene código público: se reimplementa a partir del artículo | 2.5, 5.4.4, Tabla 5.1, Tabla 6.1 |
| C3 | Modificación | Backbone congelado hasta `layer3`, BatchNorm congeladas en eval | 5.2 (punto 3), Tabla 6.1 |
| C4 | Modificación | Google Colab en lugar de las GPU de los portátiles | 5.8, Tabla 5.1, Tabla 6.1 |
| C5 | Modificación | Entrenamiento en dos fases: en la fase 2 se congela la cabeza y solo se reentrena el extractor (G y F, o también `layer4`); se comparan las dos variantes | 5.1, 5.2 y figura 5.1, 5.4.4, 5.5, 5.7 |
| C6 | Modificación | La copia pública de GAMMA no tiene máscaras de disco y copa (recorte con detección automática) y tiene 100 + 100 imágenes, no ~300 | 3.2, 3.4, 5.3, 5.7 |
| — | Añadido | Experimento previo de análisis del cambio de dominio (pedido por los tutores) | Nueva subsección antes de 5.4.1, 5.5 |
| — | Añadido | Explicación de BatchNorm y de por qué se congela | 5.2 |
| — | Formato | Limpiar restos de la plantilla; tablas con booktabs; marcado de cambios | Todo el documento |

---

## Formato y marcado de cambios (todo el documento)

- [ ] **Limpiar restos de la plantilla** en Overleaf: `01_Introducción.tex`, `ejemplos.tex`, `biblio.bib` y las imágenes `TC/PET/MRI.jpg`, si no se usan.
- [x] **Tablas con booktabs** (todas, también las que ya existen: 5.1, 6.1 y el resto): sin líneas verticales y solo tres horizontales (`\toprule`, `\midrule`, `\bottomrule`), en lugar de `\hline` y de las barras `|` en la definición de columnas.
- [x] **Apartado «Cambios respecto a la especificación»** (al final de la introducción o como anexo): tabla booktabs con cinco columnas: identificador (C1…C6), apartado afectado, qué decía la especificación, qué dice ahora y motivo. Lleva `\label{tab:cambios}`.
- [x] **En el texto**, cada frase modificada lleva su identificador como superíndice enlazado a esa tabla y, en la copia de revisión, va resaltada en amarillo. El resaltado se apaga con un interruptor para la versión final. Preámbulo (`hyperref` debe cargarse el último):
  ```latex
  \usepackage{xcolor,soul,booktabs}
  \usepackage{hyperref}
  \newif\ifresaltar \resaltartrue % \resaltarfalse para la versión final
  \newcommand{\cambio}[2]{\ifresaltar\sethlcolor{yellow!50}\hl{#2}\else#2\fi\textsuperscript{\hyperref[tab:cambios]{#1}}}
  ```
  Uso: `\cambio{C3}{texto modificado}`. Limitación de `soul`: dentro de `\hl` no pueden ir `\cite`, `\ref` ni ecuaciones; se dejan fuera del segundo argumento.

## Calendario (C1)
- [ ] La entrega final es el **12/12/2026**, no el 17/12. La memoria final y la exposición tienen que caber antes del 12/12 (calendario y diagrama de Gantt). El reparto día a día está pendiente de que el grupo cierre el nuevo plan.

## 2. Estado del arte (C2)
- [ ] 2.5: quitar «con código público» al hablar de GDA. El repositorio de los autores (github.com/DM2LL/GDA) solo contiene los datasets ACRIMA y RIM-ONE, no código.

---

## 3. Datos

### 3.2 GAMMA
- [x] **Corregir el número de imágenes:** 200 retinografías en total, 100 etiquetadas (50 sin glaucoma, 26 temprano, 24 intermedio/avanzado) y 100 sin etiqueta. La especificación dice "unas 200" sin etiqueta.
- [x] **Información auxiliar:** la copia pública no incluye máscaras de disco y copa (la carpeta está vacía). Solo hay coordenadas de la fóvea de las 100 etiquetadas. (C6)

### 3.4 Limitaciones de los datos
- [x] Añadir que, sin máscaras, el recorte de la papila en GAMMA depende de una detección automática que puede fallar en algunas imágenes (C6).
- [x] Reforzar el punto del tamaño: 100 etiquetadas en total, unas 20 por fold, lo que da intervalos de confianza anchos.

---

## 5. Desarrollo

### 5.1 Formulación del problema (C5)
- [x] Explicar que el entrenamiento se hace en **dos fases** sobre un mismo modelo:
  - **Fase 1:** solo GLEAM con Lc. Se entrenan `layer4`, G, F y la cabeza.
  - **Fase 2:** GLEAM + GAMMA sin etiqueta con las pérdidas del método (GDA, CORAL o DANN). **La cabeza de clasificación se congela** y solo se reentrena el extractor.
- [x] Motivo: la cabeza es lo único aprendido con etiquetas de glaucoma, y en GAMMA no hay etiquetas para moverla de forma fiable. La fase 2 enseña al extractor a sacar de las imágenes de GAMMA características que la cabeza ya sabe interpretar ("acostumbrar el modelo a las nuevas imágenes y a buscar patrones generales").
- [x] Las pérdidas siguen teniendo sentido con la cabeza congelada: Lc y Lw obligan al extractor a mantener separables las clases de GLEAM; Llr acerca las características de GAMMA a las de GLEAM; Ld penaliza que la salida en GAMMA se aleje de 0,5 (frena la sobreconfianza).
- [x] **Dos variantes** de qué se reentrena en la fase 2: solo G y F (`train_from="G"`, más estable con pocas imágenes) o también `layer4` (`train_from="layer4"`, más capacidad para absorber la diferencia de color y textura). Se ejecutan las dos y la memoria concluye cuál rinde mejor. No se elige con etiquetas de GAMMA.
- [ ] **Pérdida de bajo rango (decisión propia):** el artículo no explica cómo se propaga el gradiente. Se usa optimización alterna: primero se resuelve Z con la red fija (ALM); después, con Z fija, el error E = Xt − Xs·Z sí depende de la red y su gradiente acerca las características objetivo al subespacio de las fuente. Las características se normalizan a norma 1.
- [ ] **Ponderación de la fuente:** indicar cómo se calculan los pesos: un discriminador de dominio estima la probabilidad de que cada imagen de GLEAM sea de GLEAM, y el peso es 1 − esa probabilidad (normalizado a media 1). Las imágenes de GLEAM más parecidas a GAMMA pesan más.

### 5.2 Arquitectura del sistema (C3 y C5)
- [x] **Punto 3, backbone (C3):** ResNet-50 preentrenada en ImageNet (pesos `IMAGENET1K_V2`) con los bloques hasta `layer3` congelados; en la fase 1 se entrenan `layer4`, G, F y la cabeza. Las capas congeladas se mantienen en modo eval para que la BatchNorm no mezcle estadísticas de los dos dominios. Justificación: los pesos de ImageNet no contienen conocimiento de retina ni de glaucoma, así que el diagnóstico se aprende solo con GLEAM; congelar las primeras capas (bordes y texturas genéricas) reduce el sobreajuste con 720 imágenes de entrenamiento y la memoria de GPU. Indicar que el trabajo original ajusta todas las capas.
- [x] Describir los bloques G (2048 → 512) y F (512 → 256): cada uno lineal + ReLU + dropout 0,5, sin BatchNorm. La cabeza es una capa lineal.
- [x] **Figura 5.1:** rehacerla con las dos fases: qué se entrena y qué está congelado en cada una, y las dos variantes de la fase 2.
- [x] **BatchNorm (nuevo, no está en la especificación).** Puntos que deben quedar claros:
  - Qué es: tras cada convolución de la ResNet-50, normaliza cada canal restando una media y dividiendo por una desviación de referencia, y luego reescala con dos parámetros aprendidos (γ y β). Incluir la fórmula.
  - Para qué sirve: durante el entrenamiento original con ImageNet mantiene los valores de todas las capas en una escala comparable, lo que acelera y estabiliza el aprendizaje. Una vez entrenada la red, queda como una normalización fija de la que dependen las capas siguientes, así que no se puede quitar.
  - No elimina información: es un desplazamiento y un cambio de escala igual para todas las imágenes, así que conserva las diferencias entre ojos sanos y con glaucoma.
  - En este trabajo, las BN de las partes congeladas se mantienen en modo evaluación: **se aplican a todas las imágenes (GLEAM y GAMMA), pero sus estadísticas no se actualizan.**
  - Qué BN se ajustan en cada fase: hasta `layer3`, estadísticas de ImageNet, fijas en las dos fases. `layer4` se ajusta con GLEAM en la fase 1. En la fase 2 se reutiliza sin cambios en la variante "G" y se reajusta con GLEAM + GAMMA en la variante "layer4". G, F y la cabeza no tienen BN.
  - Por qué se congelan: (1) que la cabeza congelada reciba características coherentes con las de la fase 1; (2) que cualquier mejora en GAMMA se pueda atribuir al método y no a un cambio involuntario de las estadísticas, para que la comparación entre métodos sea justa; (3) evitar el ruido de estadísticas recalculadas con lotes pequeños (solo 100 imágenes de GAMMA sin etiqueta).
  - El ahorro de coste viene de congelar las capas (no se calculan ni guardan sus gradientes), no de la normalización.
  - Solo si se hace el experimento extra: AdaBN hace lo contrario a propósito (recalcula las estadísticas con GAMMA, sin entrenar nada) y sirve como adaptación de coste casi nulo con la que comparar.

### 5.3 Preparación de los datos (C6)
- [x] Punto 2 (GAMMA): sustituir "a partir de las máscaras disponibles" por **detección automática del disco óptico**, que combina dos pistas: brillo local (el disco es más brillante que su entorno) y densidad de vasos (los vasos grandes salen del disco). Recorte cuadrado centrado en el disco, de lado 5 veces el diámetro estimado del disco (0,11 del diámetro del campo), para que el disco ocupe una proporción parecida a la de GLEAM.
- [x] Indicar que se revisaron los 200 recortes y que en 14 (7 %) la detección fallaba (caía en una arcada vascular o en el halo brillante del borde); en esas se corrigió el centro a mano.
- [x] Folds: 5 de 20 imágenes, estratificados por grado (sano, temprano, avanzado), con 10 sanas en cada uno.
- [x] Añadir la comprobación visual: una figura con 8 recortes de GAMMA junto a 8 de GLEAM.

### 5.4 (nueva subsección antes de 5.4.1): análisis del cambio de dominio (añadido)
- [ ] Lo pidieron los tutores. Antes de entrenar, cuantificar cuánto se diferencian GLEAM y GAMMA:
  - (a) t-SNE de las características de 2048 dimensiones de la ResNet-50, coloreado por dominio y con distinto marcador por clase;
  - (b) precisión de un clasificador de dominio (GLEAM frente a GAMMA) sobre esas características y la distancia A derivada de su error ε: dA = 2(1 − 2ε);
  - (c) MMD entre las características de ambos dominios;
  - (d) histogramas por canal (R, G, B).
- [ ] Las mismas medidas se repiten tras cada normalización y tras cada método de adaptación, para comprobar si los dominios se acercan. Mencionarlo también en 5.5.

### 5.4.4 GDA (C2 y C5)
- [ ] Sustituir «partiendo de su código público» por «reimplementado a partir del artículo, ya que los autores no publican el código» (C2).
- [ ] Indicar que GDA se aplica en la fase 2 (C5), con la cabeza congelada, y que la ablación (a), (b), (c) se repite con las dos variantes de qué se reentrena.

### 5.5 Protocolo de evaluación
- [x] En cada fold, la adaptación usa unas 180 imágenes de GAMMA sin etiqueta: las 100 sin etiqueta + las 80 etiquetadas de los otros folds, sin mirar su etiqueta.
- [x] El umbral de decisión se fija en 0,5 y no se ajusta con GAMMA (sensibilidad, especificidad, exactitud y matriz de confusión se calculan con ese umbral).
- [x] Bootstrap: 1000 remuestreos con reemplazo, intervalo con los percentiles 2,5 y 97,5. Se juntan las predicciones de los 5 folds antes de calcularlo, porque con unas 20 imágenes por fold el intervalo sería demasiado ancho.
- [x] Fracción recuperada: (AUC del método − AUC cota inferior) / (AUC cota superior − AUC cota inferior). 0 = como no adaptar; 1 = como el oráculo. Puede ser negativa o mayor que 1.
- [x] Las etiquetas de GAMMA nunca se usan para entrenar ni para elegir nada (hiperparámetros, épocas, normalización, variante); solo para medir en el test de cada fold.

### 5.7 Riesgos y planes de contingencia (Tabla 5.1)
- [ ] Riesgo de GDA (C2): pasa a ser «La reimplementación de GDA no reproduce el comportamiento descrito o no converge con nuestros datos»; la medida se mantiene.
- [x] Riesgo de hardware (C4): «Memoria limitada de las GPU (6–8 GB)» pasa a ser «Límites de uso de Colab (desconexiones y cuota de GPU)», con la medida: guardar en Drive los puntos de control y los resultados tras cada ejecución y repartir las ejecuciones entre las cuentas de los tres.
- [x] Añadir: **fallo de la detección automática del disco** en algunas imágenes de GAMMA → revisión con la figura de comprobación y corrección manual del centro en las que fallen.
- [x] Añadir: **la fase 2 empeora la clasificación en GLEAM** (el extractor se aleja de lo que espera la cabeza congelada) → se vigila el AUC en la validación de GLEAM y se compara con la variante que reentrena menos capas.

### 5.8 Herramientas (C4)
- [x] Sustituir el punto «Hardware» por la GPU que asigne Colab (comprobar el modelo con `nvidia-smi`) y añadir Google Colab a las herramientas.

## 6. Tabla 6.1
- [x] Fila «Red» (C3): ResNet-50 `IMAGENET1K_V2` congelada hasta `layer3`.
- [ ] Quitar «y código público» (C2).
- [x] Fila «Herramientas» (C4): añadir Google Colab.

---

## Referencias nuevas

- Ioffe, S. y Szegedy, C. (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*. ICML, 448–456.
- Solo si se hace AdaBN: Li, Y., Wang, N., Shi, J., Liu, J. y Hou, X. (2016). *Revisiting Batch Normalization For Practical Domain Adaptation*. arXiv:1603.04779.
