# Multi-Agent Independent Q-Learning

Este repositorio implementa un sistema de aprendizaje por refuerzo multiagente basado en **Independent Q-Learning**, con el objetivo de estudiar cómo influye la comunicación entre agentes en su aprendizaje y comportamiento estratégico.

Los experimentos se realizan sobre dos juegos de teoría de juegos:
- **Prisoner's Dilemma (Dilema del prisionero)**.
- **Stag Hunt (Caza del ciervo)**.

Se comparan tres escenarios:
- `none`: agentes sin comunicación.
- `actions`: comunicación de las acciones realizadas por los agentes.
- `observations`: comunicación de las recompensas obtenidas por los agentes.

## 1. Requisitos

- Python 3.10 o superior.
- pip.

Dependencias principales:
- `pandas`
- `matplotlib`

## 2. Instalación

Clona el repositorio y accede a su directorio:

```bash
git clone <URL_DEL_REPOSITORIO>
cd <NOMBRE_DEL_REPOSITORIO>
```

Se recomienda crear un entorno virtual:

```bash
python -m venv venv
```

Activar el entorno virtual:

**Windows:**
```bash
venv\Scripts\activate
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

Instala las dependencias:

```bash
pip install pandas matplotlib
```

## 3. Ejecución de los experimentos

La pipeline se ejecuta desde el archivo principal:

```bash
python main.py
```

Por defecto, se ejecutan los dos juegos (`prisoners_dilemma` y `stag_hunt`), utilizando la configuración baseline.

También es posible seleccionar un juego concreto:

```bash
python main.py --game prisoners_dilemma
```

```bash
python main.py --game stag_hunt
```

O ejecutar ambos explícitamente:

```bash
python main.py --game both
```

## 4. Personalización de la ejecución

El programa permite modificar algunos parámetros desde la línea de comandos:

| Parámetro | Descripción | Valor por defecto |
|---|---|---|
| `--game` | Juego que se ejecutará (`prisoners_dilemma`, `stag_hunt` o `both`) | `both` |
| `--episodes` | Número de episodios de entrenamiento | `20` |
| `--rounds` | Número de rondas por episodio | `500` |
| `--output` | Directorio donde se guardarán los resultados | `results` |
| `--no-plots` | Desactiva la generación de gráficas | Desactivado |

Por ejemplo, para ejecutar únicamente el dilema del prisionero con 50 episodios y 1000 rondas por episodio:

```bash
python main.py --game prisoners_dilemma --episodes 50 --rounds 1000
```

Para ejecutar los experimentos sin generar gráficas:

```bash
python main.py --game both --no-plots
```

Los parámetros adicionales del algoritmo, como `alpha`, `gamma`, `epsilon`, `epsilon_min` y `epsilon_decay`, se pueden modificar en `ExperimentConfig`.

## 5. Resultados

Al finalizar la ejecución, los resultados se guardan automáticamente en el directorio indicado mediante `--output`.

La estructura generada es:

```text
results/
└── baseline/
    ├── prisoners_dilemma/
    │   ├── prisoners_dilemma_rounds.csv
    │   ├── prisoners_dilemma_runs.csv
    │   ├── prisoners_dilemma_q_tables.csv
    │   ├── prisoners_dilemma_summary.csv
    │   ├── prisoners_dilemma_evaluation_rounds.csv
    │   ├── prisoners_dilemma_evaluation_runs.csv
    │   └── plots/
    │
    └── stag_hunt/
        ├── stag_hunt_rounds.csv
        ├── stag_hunt_runs.csv
        ├── stag_hunt_q_tables.csv
        ├── stag_hunt_summary.csv
        ├── stag_hunt_evaluation_rounds.csv
        ├── stag_hunt_evaluation_runs.csv
        └── plots/
```

Los archivos CSV contienen información sobre:
- Acciones y recompensas obtenidas en cada ronda.
- Métricas agregadas por episodio.
- Tablas Q aprendidas por cada agente.
- Resultados de la fase de evaluación greedy.
- Comparación entre los tres escenarios de comunicación.

La carpeta `plots` contiene las gráficas generadas para analizar la evolución de las recompensas, la convergencia, la estabilidad de las políticas y la frecuencia de selección de acciones y equilibrios de Nash.

## 6. Funcionamiento general de la pipeline

Para cada juego, la pipeline sigue estos pasos:

1. Inicializa los agentes y el entorno para cada semilla.
2. Ejecuta los episodios de entrenamiento en los tres escenarios de comunicación.
3. Actualiza las tablas Q mediante Independent Q-Learning.
4. Calcula las métricas de aprendizaje y convergencia.
5. Guarda las tablas Q aprendidas.
6. Ejecuta una fase de evaluación utilizando políticas greedy, sin exploración ni actualizaciones.
7. Agrega los resultados de las distintas semillas.
8. Exporta los resultados a CSV y genera las gráficas.

**Nota:** cada escenario se ejecuta de forma independiente para cada semilla. Las tablas Q se conservan entre episodios de entrenamiento, mientras que la información de comunicación se reinicia al comenzar cada episodio.
