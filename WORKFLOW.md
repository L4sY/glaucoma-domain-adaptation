# Flujo de trabajo del equipo

Este documento explica cómo trabajamos los tres sin pisarnos y cómo debe trabajar cualquier asistente de IA que nos ayude a programar. **Si usas una IA para implementar algo, pásale este fichero entero (o pídele que lo lea) antes de empezar.** La sección 7 son instrucciones escritas para ella.

Documentos relacionados:
- `README.md`: instalación, conexión con Colab y estructura.
- `PROGRESS.md`: lista de características, quién las hace y en qué estado están.

---

## 1. Idea general

Trabajamos todos sobre `main`, sin Pull Requests ni revisiones obligatorias, para no frenar las pruebas. Lo que evita que nos pisemos es esto:

- **Cada fichero de `src/` tiene un responsable** (sección 3). Si dos personas no editan el mismo fichero, Git casi nunca da conflictos.
- **Los módulos se comunican mediante funciones con una firma acordada** (sección 4). Mientras se respete la firma, cada uno puede cambiar su código sin esperar a los demás.
- **Probar no necesita commits.** Las pruebas se hacen en los notebooks, en Colab. A Git solo sube el código de `src/` cuando funciona.
- Cada cosa que se programa es una **característica** con un identificador (`F01`, `F02`...) en `PROGRESS.md`, donde se marca su estado.

## 2. Commits y ramas

**Todo va a `main`.** Reglas:

1. **`git pull` siempre antes de empezar a trabajar.**
2. **Solo se suben a `main` cambios que funcionan.** Si algo está a medias, se queda en local sin commit, o en una rama (punto 5).
3. **Commits pequeños y frecuentes**, con el identificador de la característica delante y en presente:
   ```
   [F04] Recorta GAMMA centrado en el disco con la escala de GLEAM
   [F04] Añade comprobación visual de los recortes
   ```
4. **Si el push falla** porque otro ha subido antes: `git pull` (Git mezcla los cambios solo si no habéis tocado el mismo fichero) y otra vez `git push`. Si aparece un conflicto, ver sección 5.
5. **Ramas solo para cambios gordos o arriesgados**, que pueden dejar `main` sin funcionar durante horas. Por ejemplo, integrar GDA en el bucle de entrenamiento o cambiar un contrato. Se crea con `git checkout -b feat/F18-gda-a`, se trabaja en ella y, cuando funciona, se fusiona:
   ```
   git checkout main
   git pull
   git merge feat/F18-gda-a
   git push
   git branch -d feat/F18-gda-a
   ```

## 3. Responsables de cada fichero

| Fichero | Responsable | Contenido |
|---|---|---|
| `src/prep.py` | B | Preparación en local (una vez): GLEAM, recorte del disco de GAMMA, `folds.csv` |
| `src/data.py` | B | Loaders, normalizaciones de imagen y aumentos |
| `src/models.py` | B | ResNet-50 congelada hasta `layer3`, subredes G y F, congelación de la fase 2 |
| `src/train.py` | B | Fase 1 (`train_source`), bucle común de la fase 2 y registro de métodos |
| `src/evaluate.py` | B | Métricas, *bootstrap*, fracción recuperada |
| `src/methods/source.py` | B | Cota inferior y oráculo (solo entropía cruzada) |
| `src/methods/coral.py` | B | Deep CORAL |
| `src/methods/dann.py` | B | DANN |
| `src/gradcam.py` | A | Grad-CAM (extra X3), si da tiempo |
| `src/methods/gda.py` | C | GDA y sus variantes de ablación |
| `src/losses.py` | C | Pérdidas de adaptación |
| `src/domain.py` | C | Distancia entre dominios y t-SNE |
| `src/utils.py` | todos | Semillas, rutas, guardado de resultados (avisad antes de tocarlo) |
| `notebooks/<rol>_*.ipynb` | quien lo crea | Cada uno solo edita los suyos |

**Si necesitas cambiar un fichero de otra persona**, avisa por el grupo y acordad quién lo cambia. Si solo necesitas una función nueva de ese módulo, pídesela a su responsable o déjala en tu rama dentro de tu propio fichero hasta que se mueva.

Los notebooks se nombran con el rol delante: `B_00_prep.ipynb`, `A_01_normalizacion.ipynb`, `C_01_domain_gap.ipynb`, `B_02_baselines.ipynb`, `C_03_gda.ipynb`.

## 4. Contratos entre módulos

Son las funciones que unos módulos llaman de otros. **No se cambia el nombre, los argumentos ni lo que devuelven sin acordarlo los tres.** Si un contrato cambia, se actualiza aquí en el mismo commit y se avisa por el grupo.

### `data.py` (B)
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
    model.features(x) -> [B, 2048]; model.embed(f) -> salida de F [B, 256];
    model.classify(f) = model.head(model.embed(f)) -> logits [B, num_classes]; model(x) -> logits.
    Las pérdidas de alineación (CORAL, DANN, Llr) se aplican sobre model.embed(...)."""

def freeze_bn(model: nn.Module) -> None:
    """Pone en eval() las BatchNorm de las capas congeladas. Se llama después de cada model.train()."""

TRAIN_FROM = ("G", "layer4")   # variantes de la fase 2: desde qué capa se reentrena el extractor

def set_phase2(model: nn.Module, train_from: str = "G") -> None:
    """Prepara el modelo de la fase 1 para adaptar: congela la cabeza de clasificación y todo lo que
    hay antes de train_from. train_from='G': se entrenan G y F. train_from='layer4': layer4, G y F."""
```

### `methods/*.py` (B y C)
Cada método expone una sola función, que `train.py` llama en cada iteración:
```python
def step(model, batch_src, batch_tgt, p: float, cfg: dict) -> tuple[torch.Tensor, dict]:
    """batch_src = (x_s, y_s) de GLEAM; batch_tgt = x_t de GAMMA sin etiqueta (None en source/oracle).
    p = fracción del entrenamiento completada, en [0, 1].
    Devuelve (pérdida_total, {'nombre_pérdida': valor_float, ...}) para el registro."""
```
Si el método necesita módulos con parámetros propios (el discriminador de DANN o el de Lw en GDA), expone además `setup(model, cfg) -> dict[str, nn.Module]`. `train.py` los pasa a la GPU, los añade al optimizador (con `lr_mult_discriminator`) y se los da a `step` en `cfg["modules"]`. El método recibe también `cfg["method"]` (por ejemplo `"gda_b"`), para que un mismo fichero sirva para las tres variantes de GDA. GLEAM y GAMMA se pasan por la red **en un solo lote concatenado** en todos los métodos (ver `coral.py`).

`train.py` los registra en un diccionario: `METHODS = {"source": ..., "oracle": ..., "coral": ..., "dann": ..., "gda_a": ..., "gda_b": ..., "gda_c": ...}`. Los métodos de adaptación (`coral`, `dann`, `gda_*`) se ejecutan en la fase 2, sobre el modelo de la fase 1 con la cabeza congelada, y con las dos variantes de `cfg["train_from"]`. Con la cabeza congelada, Lc y Lw siguen actuando: obligan al extractor a mantener separables las clases de GLEAM.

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

def train_source(norm: str, cfg: dict | None = None) -> Path:
    """Fase 1: entrena en GLEAM solo con Lc (selección con su validación), guarda el checkpoint en
    Drive y devuelve su ruta. Se ejecuta una vez por normalización; su modelo es la cota inferior."""

def run(method: str, norm: str, fold: int, cfg: dict | None = None) -> dict:
    """source: evalúa el modelo de la fase 1. oracle: como en la especificación.
    Métodos de adaptación: carga el modelo de la fase 1, llama a set_phase2(model, cfg["train_from"])
    y entrena. Evalúa en el test de GAMMA del fold, guarda el checkpoint en Drive,
    añade una fila a results.csv y devuelve las métricas."""

def run_all(methods, norms, folds=range(5), train_froms=("G", "layer4"), cfg=None) -> None:
    """Lanza las combinaciones que falten en results.csv (si Colab se corta, se vuelve a ejecutar)."""

def load_run_model(method, norm, fold, train_from=None) -> nn.Module:
    """Modelo ya entrenado de una ejecución, para t-SNE (F26) o Grad-CAM (X3)."""
```
Checkpoints en `APIC/results/checkpoints/`: `source_<norm>.pt` (fase 1, modelo completo) y `<método>[_<train_from>]_<norm>_fold<k>.pt` (fase 2: solo las capas entrenadas). Las probabilidades del test de cada ejecución van a `APIC/results/predictions/`, para el bootstrap con los 5 folds juntos (F25). En la columna `notas` de `results.csv`, los métodos de adaptación guardan `gleam_val_auc`: el AUC en la validación de GLEAM tras adaptar (riesgo de la sección 5.7).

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
`fecha, autor, method, train_from, norm, fold, auc, acc, sens, spec, auc_ci_lo, auc_ci_hi, seed, commit, notas`
`train_from` es `G` o `layer4` en los métodos de adaptación y queda vacío en `source` y `oracle`.
`commit` es el hash corto del código usado (`git rev-parse --short HEAD`), para saber qué versión dio cada resultado.

## 5. Pasos para implementar una característica

1. **Elegir la característica** en `PROGRESS.md`. Tiene que ser de tu rol y tener sus dependencias en estado *Hecho*.
2. **Actualizar:** `git pull`.
3. **Marcarla como empezada:** en `PROGRESS.md`, cambia su estado a `En curso`. Commit (`[F04] Empieza la característica`) y push. Así los demás ven que está cogida.
4. **Implementar** solo lo que pide la característica, en los ficheros de los que eres responsable, respetando los contratos de la sección 4.
5. **Probar** en Colab con el criterio de "Hecho cuando" de `PROGRESS.md`. Mientras pruebas, puedes subir lo que ya funcione con commits pequeños.
6. **Terminar:** marca la característica como `Hecho` en `PROGRESS.md`, borra las salidas de los notebooks, commit y push.
7. **Avisar por el grupo** si otra característica dependía de ella.

**Si hay un conflicto al hacer `git pull`:** VS Code marca el fichero en *Control de código fuente*. Ábrelo, elige qué conservar en cada bloque marcado (en `PROGRESS.md`, conserva las filas de todos), guarda, haz commit y push. Si el conflicto está en un fichero que no es tuyo, no lo resuelvas a ciegas: avisa a su responsable.

**Si una característica se bloquea** (falta algo de otra persona, no funciona y no sabes por qué), ponla como `Bloqueada` en `PROGRESS.md`, explica el motivo en *Notas* y avisa.

## 6. Reglas del proyecto que no se pueden romper

Vienen del documento de especificación y de las decisiones del grupo. Si veis código que las rompe, avisad a su responsable para que lo corrija.

1. **Las etiquetas de GAMMA nunca se usan para entrenar ni para elegir nada** (hiperparámetros, épocas, normalización), salvo en el oráculo. Solo sirven para evaluar en el test de cada fold.
2. **Todos los experimentos usan las mismas particiones** (`folds.csv`), el mismo preprocesado y la semilla `42` (`utils.set_seed`).
3. **Backbone y dos fases:** ResNet-50 de ImageNet (`IMAGENET1K_V2`) congelada hasta `layer3`, con las BatchNorm congeladas en `eval()`. **Fase 1:** con GLEAM se entrenan `layer4`, G/F y la cabeza. **Fase 2 (adaptación):** la cabeza de clasificación se congela y solo se reentrena el extractor de características con GLEAM y GAMMA sin etiqueta: G y F (`train_from="G"`) o `layer4`, G y F (`train_from="layer4"`). Las dos variantes se ejecutan y se comparan en la memoria; no se elige una con etiquetas de GAMMA.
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
4. Recuérdale que haga `git pull` antes de empezar. Si el cambio es grande o puede dejar `main` sin funcionar durante un rato (sección 2, punto 5), propón trabajar en una rama.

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
13. Propón los **mensajes de commit** con el formato `[Fxx] ...` (sección 2), uno por cada cambio con sentido propio, y recuerda que solo se sube a `main` lo que funciona.
14. Actualiza **solo la fila de esa característica** en `PROGRESS.md`. No toques las filas de otras personas.
15. Dale los comandos para subirlo: `git pull`, commit y `git push`.
16. **No uses `git push --force`, `git reset --hard` sobre commits ya subidos ni nada que reescriba el historial de `main`.**

## 8. Configuración de GitHub (lo hace el dueño del repositorio, una vez)

1. **Settings → Collaborators → Add people**: añadir a los otros dos con permiso de escritura.
2. **Settings → Rules → Rulesets → New ruleset → New branch ruleset**:
   - *Ruleset name*: `proteger-main`; *Enforcement status*: **Active**.
   - *Target branches*: **Add target → Include default branch**.
   - Marcar **Restrict deletions** y **Block force pushes**. **No** marcar *Require a pull request before merging*.
   - **Create**.
   Así se puede subir directamente a `main`, pero nadie puede borrarla ni reescribir su historial por error.
