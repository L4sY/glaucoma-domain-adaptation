# Flujo de trabajo del equipo

Este documento explica cómo trabajamos los tres sin pisarnos y cómo debe trabajar cualquier asistente de IA que nos ayude a programar. **Si usas una IA para implementar algo, pásale este fichero entero (o pídele que lo lea) antes de empezar.** La sección 7 son instrucciones escritas para ella.

Documentos relacionados:
- `README.md`: instalación, conexión con Colab y estructura.
- `PROGRESS.md`: lista de características, quién las hace y en qué estado están.

---

## 1. Idea general

- Cada cosa que se programa es una **característica** con un identificador (`F01`, `F02`...) en `PROGRESS.md`.
- **Cada característica se hace en su propia rama**, nunca directamente en `main`.
- Cuando está terminada y probada, se abre un **Pull Request** en GitHub, otra persona lo revisa y se fusiona en `main`.
- **Cada fichero de `src/` tiene un responsable** (sección 3). Así dos personas no editan el mismo fichero a la vez.
- Los módulos se comunican mediante **funciones con una firma acordada** (sección 4). Mientras se respete la firma, cada uno puede trabajar en su parte sin esperar a los demás.

## 2. Ramas y commits

**`main`** contiene siempre código que funciona. No se hacen commits directamente en `main`.

**Ramas de característica**: `feat/F<número>-<descripcion-corta>`, en minúsculas y con guiones.
Ejemplos: `feat/F05-recorte-gamma`, `feat/F11-perdidas-gda`.
Para arreglar algo ya fusionado: `fix/F<número>-<descripcion>`.

**Mensajes de commit**: empiezan por el identificador entre corchetes y dicen qué cambia, en presente.
```
[F05] Recorta GAMMA centrado en el disco con la escala de GLEAM
[F05] Añade comprobación visual de los recortes
```
Commits pequeños: uno por cada cambio que tenga sentido por sí solo.

## 3. Responsables de cada fichero

| Fichero | Responsable | Contenido |
|---|---|---|
| `src/data.py` | A | Carga, recortes, particiones, normalizaciones, aumentos |
| `src/models.py` | B | ResNet-50 congelada hasta `layer3`, subredes G y F |
| `src/train.py` | B | Bucle de entrenamiento común y registro de métodos |
| `src/evaluate.py` | B | Métricas, *bootstrap*, fracción recuperada |
| `src/methods/source.py` | B | Cota inferior y oráculo (solo entropía cruzada) |
| `src/methods/coral.py` | B | Deep CORAL |
| `src/methods/dann.py` | B | DANN |
| `src/methods/gda.py` | C | GDA y sus variantes de ablación |
| `src/losses.py` | C | Pérdidas de adaptación |
| `src/domain.py` | C | Distancia entre dominios y t-SNE |
| `src/utils.py` | todos | Semillas, rutas, guardado de resultados (avisad antes de tocarlo) |
| `notebooks/<rol>_*.ipynb` | quien lo crea | Cada uno solo edita los suyos |

**Si necesitas cambiar un fichero de otra persona**, avisa por el grupo y acordad quién lo cambia. Si solo necesitas una función nueva de ese módulo, pídesela a su responsable o déjala en tu rama dentro de tu propio fichero hasta que se mueva.

Los notebooks se nombran con el rol delante: `A_00_prep.ipynb`, `C_01_domain_gap.ipynb`, `B_02_baselines.ipynb`, `C_03_gda.ipynb`.

## 4. Contratos entre módulos

Son las funciones que unos módulos llaman de otros. **No se cambia el nombre, los argumentos ni lo que devuelven sin acordarlo los tres.** Si un contrato cambia, se actualiza aquí en la misma Pull Request.

### `data.py` (A)
```python
NORMS = ("none", "gray", "green", "hist")

def get_gleam_loaders(norm: str, batch_size: int = 32) -> dict:
    """{'train', 'val', 'test'} -> DataLoader que dan (x, y).
    x: tensor float [B, 3, 224, 224] normalizado con media/desviación de ImageNet.
    y: tensor long [B], 0 = sin glaucoma, 1 = glaucoma. 'train' usa muestreo equilibrado y aumentos."""

def get_gamma_loaders(norm: str, fold: int, batch_size: int = 32) -> dict:
    """fold en 0..4, según folds.csv.
    'target':  imágenes sin etiqueta para adaptar (las ~200 sin etiqueta + las etiquetadas de los otros folds); da solo x.
    'test':    las etiquetadas del fold; da (x, y).
    'labeled': las etiquetadas de los otros folds; da (x, y). Solo para el oráculo."""
```

### `models.py` (B)
```python
def build_model(num_classes: int = 2, gf: bool = False) -> nn.Module:
    """ResNet-50 ImageNet (IMAGENET1K_V2) congelada hasta layer3.
    gf=True añade las subredes G y F de GDA.
    model.features(x) -> [B, 2048]; model.classify(f) -> logits [B, num_classes]; model(x) -> logits."""

def freeze_bn(model: nn.Module) -> None:
    """Pone en eval() las BatchNorm de las capas congeladas. Se llama después de cada model.train()."""
```

### `methods/*.py` (B y C)
Cada método expone una sola función, que `train.py` llama en cada iteración:
```python
def step(model, batch_src, batch_tgt, p: float, cfg: dict) -> tuple[torch.Tensor, dict]:
    """batch_src = (x_s, y_s) de GLEAM; batch_tgt = x_t de GAMMA sin etiqueta (None en source/oracle).
    p = fracción del entrenamiento completada, en [0, 1].
    Devuelve (pérdida_total, {'nombre_pérdida': valor_float, ...}) para el registro."""
```
`train.py` los registra en un diccionario: `METHODS = {"source": ..., "oracle": ..., "coral": ..., "dann": ..., "gda_a": ..., "gda_b": ..., "gda_c": ...}`.

### `losses.py` (C)
```python
def ramp(p: float) -> float                      # 2 / (1 + exp(-10 p)) - 1
def ld_loss(probs_t) -> Tensor                   # regularización de la salida en el objetivo
def low_rank_loss(f_s, f_t, lam: float) -> Tensor  # ||Z||_* + lam ||E||_1 con X_t = X_s Z + E
def source_weights(f_s, discriminator) -> Tensor # pesos por muestra fuente
def coral_loss(f_s, f_t) -> Tensor
class GradReverse                                # inversión de gradiente para DANN
```

### `train.py` (B)
```python
DEFAULT_CFG = {...}   # hiperparámetros fijos para todos los métodos

def run(method: str, norm: str, fold: int, cfg: dict | None = None) -> dict:
    """Entrena, evalúa en el test de GAMMA del fold, guarda el checkpoint en Drive,
    añade una fila a results.csv y devuelve las métricas."""
```

### `evaluate.py` (B)
```python
def predict(model, loader) -> tuple[np.ndarray, np.ndarray]          # (y_true, y_prob de glaucoma)
def binary_metrics(y_true, y_prob, thr: float = 0.5) -> dict          # auc, acc, sens, spec, cm
def bootstrap_ci(y_true, y_prob, metric: str = "auc", n: int = 1000) -> tuple[float, float]
def recovered_fraction(auc: float, auc_lower: float, auc_upper: float) -> float
```

### `domain.py` (C)
```python
def extract_features(model, loader) -> np.ndarray                     # [N, 2048]
def domain_distance(f_s, f_t) -> dict                                 # {'domain_acc', 'a_distance', 'mmd'}
def plot_tsne(f_s, f_t, y_s=None, y_t=None, path=None) -> None
def channel_histograms(loader_s, loader_t, path=None) -> None
```

### `results.csv` (en Drive, `APIC/results/`)
Una fila por ejecución, con estas columnas en este orden:
`fecha, autor, method, norm, fold, auc, acc, sens, spec, auc_ci_lo, auc_ci_hi, seed, commit, notas`
`commit` es el hash corto del código usado (`git rev-parse --short HEAD`), para saber qué versión dio cada resultado.

## 5. Pasos para implementar una característica

1. **Elegir la característica** en `PROGRESS.md`. Tiene que ser tuya y tener sus dependencias en estado *Hecho*.
2. **Partir de `main` actualizado:**
   ```
   git checkout main
   git pull
   git checkout -b feat/F05-recorte-gamma
   ```
3. **Marcarla como empezada:** en `PROGRESS.md`, cambia su estado a `En curso` y pon el nombre de la rama. Haz commit (`[F05] Empieza la característica`) y `git push -u origin feat/F05-recorte-gamma`. Así los demás ven que está cogida.
4. **Implementar** solo lo que pide la característica, en los ficheros de los que eres responsable, respetando los contratos de la sección 4.
5. **Probar** en Colab con el criterio de "Hecho cuando" de `PROGRESS.md`. Borra las salidas de los notebooks antes de hacer commit.
6. **Traer lo último de `main`** por si alguien ha fusionado algo mientras tanto:
   ```
   git fetch
   git merge origin/main
   ```
   Si hay conflictos, resuélvelos (en `PROGRESS.md`, conserva las filas de todos) y vuelve a probar.
7. **Marcarla como en revisión** en `PROGRESS.md`, commit y `git push`.
8. **Abrir la Pull Request** en GitHub hacia `main`. Título: `[F05] Recorte de GAMMA`. En la descripción: qué hace, cómo se ha probado y si cambia algún contrato. Asigna a uno de los otros dos como revisor.
9. **Revisión:** el revisor lo lee, comprueba que respeta los contratos y las reglas de la sección 6, y lo aprueba o pide cambios. No hace falta que sea larga.
10. **Fusionar** con *Squash and merge*, borrar la rama en GitHub y, en `main`, marcar la característica como `Hecho` en `PROGRESS.md`.
11. Avisar por el grupo de que está en `main`, sobre todo si otra característica dependía de ella.

**Si una característica se bloquea** (falta algo de otra persona, no funciona y no sabes por qué), ponla como `Bloqueada` en `PROGRESS.md`, explica el motivo en *Notas* y avisa.

## 6. Reglas del proyecto que no se pueden romper

Vienen del documento de especificación y de las decisiones del grupo. Cualquier código que las rompa se rechaza en la revisión.

1. **Las etiquetas de GAMMA nunca se usan para entrenar ni para elegir nada** (hiperparámetros, épocas, normalización), salvo en el oráculo. Solo sirven para evaluar en el test de cada fold.
2. **Todos los experimentos usan las mismas particiones** (`folds.csv`), el mismo preprocesado y la semilla `42` (`utils.set_seed`).
3. **Backbone:** ResNet-50 de ImageNet (`IMAGENET1K_V2`) congelada hasta `layer3`, con las BatchNorm congeladas en `eval()`. Se entrenan `layer4`, G/F y la cabeza.
4. **Imágenes de 224×224**, normalizadas con la media y la desviación de ImageNet. Precisión mixta en entrenamiento.
5. **Hiperparámetros fijos para todos los métodos**, definidos en `train.DEFAULT_CFG`. Solo se ajustan con la validación de GLEAM.
6. **En los métodos de adaptación se entrena un número fijo de iteraciones**: no hay etiquetas objetivo con las que decidir cuándo parar.
7. **Nada de datos, checkpoints, resultados ni tokens en Git.** Los datos están en Drive (`APIC/data`) y los resultados en `APIC/results`.
8. **Cada ejecución guarda su checkpoint y su fila de `results.csv` en Drive al terminar**, porque Colab puede desconectarse.

## 7. Instrucciones para el asistente de IA

Si eres un asistente de IA y te han pasado este fichero, sigue estas instrucciones al ayudar con este repositorio.

**Antes de escribir código:**
1. Lee `README.md`, este fichero y `PROGRESS.md`.
2. Pregunta a la persona **qué característica (`Fxx`) va a implementar y qué rol tiene (A, B o C)**, si no te lo ha dicho.
3. Comprueba en `PROGRESS.md` que la característica es de ese rol y que sus dependencias están en `Hecho`. Si no es así, díselo antes de seguir.
4. Comprueba que está en la rama correcta (`git branch --show-current`). Si está en `main`, dale los comandos del paso 2 de la sección 5 y no escribas código hasta que haya creado la rama.

**Mientras implementas:**
5. Modifica **solo los ficheros de los que es responsable su rol** (sección 3). Si la tarea necesita cambiar otro fichero, para, explica qué cambio haría falta y en qué fichero, y deja que la persona lo acuerde con el responsable.
6. **Respeta los contratos de la sección 4** al pie de la letra: nombres, argumentos, tipos y valores devueltos. Si crees que un contrato tiene que cambiar, propónlo y explica por qué, pero no lo cambies por tu cuenta.
7. **Cumple las reglas de la sección 6.** Si una petición de la persona las rompe (por ejemplo, usar etiquetas de GAMMA para elegir la normalización), avísale de que va contra el diseño del proyecto antes de hacerlo.
8. Escribe el código pensando en que se ejecuta en **Google Colab** con GPU: rutas de `utils.py`, nada que dependa del sistema de ficheros del portátil, y nada que tarde horas sin guardar puntos de control.
9. Pon *docstrings* y comentarios en **español**. Funciones pequeñas, sin lógica dentro de los notebooks: los notebooks solo importan de `src/` y llaman a funciones.
10. No añadas dependencias nuevas sin decirlo. Si hacen falta, van en `requirements.txt`.
11. No inventes resultados ni números. Si algo hay que comprobarlo ejecutando, di cómo comprobarlo.

**Al terminar:**
12. Propón **cómo probar** la característica en Colab, según su "Hecho cuando" en `PROGRESS.md`.
13. Propón los **mensajes de commit** con el formato `[Fxx] ...` (sección 2), uno por cada cambio con sentido propio.
14. Actualiza **solo la fila de esa característica** en `PROGRESS.md` (estado, rama, notas). No toques las filas de otras personas.
15. Da a la persona los comandos de los pasos 6 a 8 de la sección 5 y un borrador de título y descripción para la Pull Request.
16. **No hagas push a `main` ni fusiones Pull Requests.** Eso lo hacen las personas en GitHub.

## 8. Configuración de GitHub (lo hace el dueño del repositorio, una vez)

1. **Settings → Collaborators → Add people**: añadir a los otros dos con permiso de escritura.
2. **Settings → Branches → Add branch ruleset** (o *Add rule*) sobre `main`:
   - *Require a pull request before merging*, con 1 aprobación.
   - *Block force pushes*.
   Así nadie puede subir directamente a `main` por error.
3. **Settings → General → Pull Requests**: dejar activado *Allow squash merging* y activar *Automatically delete head branches*.
