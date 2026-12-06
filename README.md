# Adaptación de dominio para la detección de glaucoma

Proyecto de la asignatura **Análisis y Procesado de Imágenes Clínicas (APIC)**, Grado en Ingeniería Biomédica, Universidad de Alicante, curso 2026-2027.

Autores: Marcos Muñoz Gámez, Iván Galiano Soro y Paula Artés Rodríguez.

Se entrena un clasificador de glaucoma (sin glaucoma frente a glaucoma) con imágenes SLO de **GLEAM** (dominio fuente) y se adapta a retinografías en color de **GAMMA** (dominio objetivo) sin usar las etiquetas de GAMMA en el entrenamiento. El método principal es **GDA** (Madadi et al., 2024), comparado con normalización de imagen, Deep CORAL y DANN.

El entrenamiento tiene **dos fases**. En la fase 1 el modelo aprende a clasificar solo con GLEAM. En la fase 2 se congela la cabeza de clasificación y solo se reentrena el extractor de características (G y F, o también `layer4`) con imágenes de GLEAM y de GAMMA sin etiqueta, para que aprenda patrones generales comunes a los dos tipos de imagen que el clasificador ya sabe interpretar.

---

## Estructura del repositorio

```
glaucoma-domain-adaptation/
├── src/                  Código compartido (lo importan los notebooks)
│   ├── prep.py           B · Preparación de los datos en local (una vez): recorte del disco, folds
│   ├── data.py           B · Carga de GLEAM y GAMMA, recortes, particiones, normalizaciones
│   ├── models.py         B · ResNet-50 (congelada hasta layer3) y subredes G/F
│   ├── train.py          B · Bucle de entrenamiento común y registro de métodos
│   ├── evaluate.py       B · Métricas, bootstrap, fracción recuperada
│   ├── losses.py         C · Pérdidas de adaptación
│   ├── domain.py         C · Distancia entre dominios y t-SNE
│   ├── utils.py          todos · Semillas, rutas, guardado de resultados
│   └── methods/          Un fichero por método: source, coral, dann (B) y gda (C)
├── notebooks/            Cada uno los suyos (A_*, B_*, C_*); solo llaman a funciones de src/
│   └── 00_setup_colab.ipynb   Plantilla de la primera celda
├── docs/
│   ├── GUIA.md           Idea del proyecto, datos reales, estado y siguientes pasos
│   └── MEMORIA.md        Qué cambiar o añadir en la memoria, por sección
├── WORKFLOW.md           Cómo trabajamos: ramas, contratos, reglas e instrucciones para la IA
├── PROGRESS.md           Características, responsables y estado
├── AGENTS.md             Indicación para asistentes de IA (a qué documento ir según la tarea)
├── requirements.txt      Dependencias que no trae Colab
└── README.md
```

### ¿Qué buscas? Mira aquí

Cada dato está en un solo documento; los demás lo enlazan.

| Busco... | Documento |
|---|---|
| Entender la idea, las dos fases y los datos reales | [`docs/GUIA.md`](docs/GUIA.md) |
| Qué ficheros me tocan, los contratos entre módulos y las reglas | [`WORKFLOW.md`](WORKFLOW.md) |
| Qué tarea hacer y en qué estado está cada una | [`PROGRESS.md`](PROGRESS.md) |
| Qué cambiar o añadir en la memoria | [`docs/MEMORIA.md`](docs/MEMORIA.md) |
| Qué comprueba cada prueba | [`docs/GUIA.md`](docs/GUIA.md), sección 5 |
| Instalar, clonar y conectar Colab | Este README, secciones 1 a 5 |

**Los datos, los checkpoints y los resultados no van en Git**, van en la carpeta compartida de Google Drive `APIC/`:

```
APIC/
├── data/       gleam.zip y gamma.zip ya preprocesados, folds.csv
└── results/    results.csv y checkpoints
```

---

## 1. Qué hay que instalar (una vez)

1. **Git**: https://git-scm.com (en Windows, dejad las opciones por defecto).
2. **Visual Studio Code**: https://code.visualstudio.com
3. **Extensiones de VS Code** (pestaña Extensiones, `Ctrl+Shift+X`):
   - **Python** (Microsoft)
   - **Jupyter** (Microsoft)
   - **Colab** (Google): conecta los notebooks de VS Code a una GPU de Colab.
4. Configurad vuestro nombre para los commits (terminal de VS Code, `` Ctrl+` ``):
   ```
   git config --global user.name "Nombre Apellido"
   git config --global user.email "vuestro@email"
   git config --global pull.rebase false
   ```
   La última línea evita que `git pull` se niegue a mezclar cuando otro ha subido cambios a la vez que vosotros.

## 2. Clonar el repositorio (una vez)

1. En VS Code: `Ctrl+Shift+P` → **Git: Clone**.
2. Pegad `https://github.com/L4sY/glaucoma-domain-adaptation.git`.
3. Elegid una carpeta del portátil y pulsad **Abrir** al terminar.
4. Si pide iniciar sesión en GitHub, aceptad (VS Code guarda la sesión).

## 3. Por qué Colab clona el repositorio

El runtime de Colab es una máquina remota: **no ve los ficheros de vuestro portátil**. Por eso, cada sesión clona el repositorio dentro de Colab y hace `git pull` para traer los cambios. El repositorio es público, así que para clonarlo no hace falta token. Los commits y los push se hacen siempre desde VS Code en el portátil, nunca desde Colab.

> Si en algún momento el repositorio pasa a ser privado, hará falta un *fine-grained token* de GitHub con permiso **Contents: Read** solo sobre este repositorio, y la celda de configuración lo pedirá con `getpass`. Nunca lo escribáis en un notebook ni en un fichero.

## 4. Acceso a la carpeta de Drive (una vez)

La carpeta `APIC/` la comparte una persona. Los demás: en Google Drive, botón derecho sobre `APIC` → **Organizar** → **Añadir acceso directo** → **Mi unidad**. Así aparece en `/content/drive/MyDrive/APIC` igual para los tres.

## 5. Conectar un notebook a Colab (cada sesión)

1. Abrid un notebook de `notebooks/`.
2. Pulsad **Select Kernel** (arriba a la derecha) → **Colab** → **New Colab Server**.
3. Iniciad sesión con Google y elegid **GPU** (T4 en el plan gratuito).
4. Montad Drive: `Ctrl+Shift+P` → **Colab: Mount Google Drive to Server...** (también está en el botón *Colab* del notebook). Añade una celda; ejecutadla y autorizad.
5. Ejecutad la celda de configuración de `00_setup_colab.ipynb` (copiadla al principio de cada notebook). Clona o actualiza el repositorio en `/content/glaucoma-domain-adaptation`, instala las dependencias, copia los datos de Drive, fija las semillas y comprueba la GPU.

> También podéis trabajar desde Colab en el navegador: abrid el notebook desde GitHub (*Archivo → Abrir cuaderno → GitHub*) y ejecutad la misma celda. En ese caso Drive se monta con `drive.mount('/content/drive')`.

## 6. Cómo trabajamos

**Leed `docs/GUIA.md` (la idea, los datos reales y por dónde seguir) y `WORKFLOW.md` antes de programar nada.** Resumen de `WORKFLOW.md`:

- Todos subimos a `main`: `git pull` antes de empezar y solo se sube código que funciona. Las pruebas se hacen en los notebooks, sin commits. Ramas solo para cambios grandes o arriesgados.
- Cada fichero de `src/` tiene un responsable, y los módulos se comunican con funciones de firma fija (los contratos de `WORKFLOW.md`).
- Si usáis una IA para programar, pasadle `WORKFLOW.md` (o pedidle que lo lea). Muchos asistentes leen `AGENTS.md` automáticamente.
- En Colab, para traer el código nuevo: `!git -C /content/glaucoma-domain-adaptation pull`. Con `%autoreload 2` no hace falta reiniciar.
- Al terminar cada ejecución, el checkpoint y la fila de resultados se guardan en Drive (`APIC/results/`), porque Colab puede desconectarse.

## Reparto

| Rol | Responsable | Ficheros principales |
|---|---|---|
| A: cotas con normalización de imagen (F16), Grad-CAM y memoria | Paula Artés | notebooks `A_*`, `gradcam.py` (extra), memoria siguiendo `docs/MEMORIA.md` |
| B: datos, modelo base, dos fases, cotas, CORAL y DANN | Marcos Muñoz | `data.py`, `models.py`, `train.py`, `evaluate.py`, `methods/source.py`, `methods/coral.py`, `methods/dann.py` |
| C: GDA, ablación y evaluación | Iván Galiano | `losses.py`, `domain.py`, `methods/gda.py` |
