# Adaptación de dominio para la detección de glaucoma

Proyecto de la asignatura **Análisis y Procesado de Imágenes Clínicas (APIC)**, Grado en Ingeniería Biomédica, Universidad de Alicante, curso 2026-2027.

Autores: Marcos Muñoz Gámez, Iván Galiano Soro y Paula Artés Rodríguez.

Se entrena un clasificador de glaucoma (sin glaucoma frente a glaucoma) con imágenes SLO de **GLEAM** (dominio fuente) y se adapta a retinografías en color de **GAMMA** (dominio objetivo) sin usar las etiquetas de GAMMA en el entrenamiento. El método principal es **GDA** (Madadi et al., 2024), comparado con normalización de imagen, Deep CORAL y DANN.

---

## Estructura del repositorio

```
glaucoma-domain-adaptation/
├── src/                  Código compartido (lo importan los notebooks)
│   ├── data.py           Carga de GLEAM y GAMMA, recortes, particiones, normalizaciones
│   ├── models.py         ResNet-50 (congelada hasta layer3) y cabezas G/F
│   ├── losses.py         Pérdidas: Ld, Llr, ponderación, CORAL, inversión de gradiente
│   ├── train.py          Bucle de entrenamiento para todos los métodos
│   ├── evaluate.py       Métricas, bootstrap, t-SNE, distancia entre dominios
│   └── utils.py          Semillas, rutas, guardado de resultados
├── notebooks/            Un notebook por tarea; solo llaman a funciones de src/
│   └── 00_setup_colab.ipynb   Plantilla de la primera celda (copiadla en cada notebook)
├── requirements.txt      Dependencias que no trae Colab
└── README.md
```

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
   ```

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

## 6. Flujo de trabajo diario

1. **Antes de empezar**: en VS Code, *Control de código fuente* (`Ctrl+Shift+G`) → **Sync** (o `git pull`).
2. Editad el código en los `.py` de `src/` en VS Code.
3. Guardad, haced **commit** con un mensaje claro y **Sync** para subirlo.
4. En el notebook conectado a Colab, actualizad el código del runtime:
   ```python
   !cd /content/glaucoma-domain-adaptation && git pull
   ```
   Con `%autoreload 2` (incluido en la celda de configuración) el notebook usa el código nuevo sin reiniciar.
5. Al terminar cada ejecución, **guardad el checkpoint y la fila de resultados en Drive** (`APIC/results/`). Las sesiones de Colab se cortan por inactividad y por tiempo máximo.

## 7. Normas para no pisarnos

- **La lógica va en `src/`; los notebooks solo llaman a funciones.** Git fusiona bien los `.py` y muy mal los `.ipynb`.
- **Cada uno tiene sus notebooks.** Nunca editéis dos personas el mismo notebook.
- **Borrad las salidas de los notebooks antes de hacer commit** (*Clear All Outputs*).
- **Commits pequeños y frecuentes**, y `pull` antes de empezar. Si vais a tocar un `.py` que lleva otra persona, avisad.
- **Nada de datos, checkpoints ni tokens en Git.** El `.gitignore` ya los excluye.
- **Mismas particiones, mismo preprocesado y semillas fijas para todos los experimentos** (`folds.csv` en Drive), para que la comparación sea justa.

## Reparto

| Rol | Responsable | Ficheros principales |
|---|---|---|
| A: datos y normalización | _por decidir_ | `data.py`, `notebooks/00_prep` |
| B: modelo base, cotas y alternativas | _por decidir_ | `models.py`, `train.py`, `notebooks/02_baselines` |
| C: GDA, ablación y evaluación | _por decidir_ | `losses.py`, `evaluate.py`, `notebooks/01_domain_gap`, `notebooks/03_gda` |
