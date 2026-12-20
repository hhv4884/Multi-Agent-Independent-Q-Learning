from dataclasses import dataclass, field
from typing import List


@dataclass
class ExperimentConfig:
    # número de episodios en entrenamiento que se ejecutarán por escenario
    # (con comunicación y sin ella)
    episodes: int = 20
    # número de rondas del juego que se ejecutarán en cada episodio
    rounds_per_episode: int = 500
    # número de rondas de evaluación greedy que se ejecutarán después
    # de terminar la fase de entrenamiento
    evaluation_rounds: int = 500
    # semillas utilizadas para inicializar los generadores de números aleatorios
    seeds: List[int] = field(default_factory=lambda: list(range(50)))
    # parámetros para el aprendizaje y la exploración de los agentes
    alpha: float = 0.1
    gamma: float = 0.95
    epsilon: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    # número de rondas consecutivas en las que se debe repetirse el mismo perfil de acciones
    # correspondiente al equilibrio de nash para considerar que se ha producido convergencia
    convergence_window: int = 50
    # directorio donde se guardan los resultados(csv) y las gráficas
    output_dir: str = "results"
    # se generan o no las gráficas de los experimentos
    make_plots: bool = True

    def __post_init__(self):
        # comprueba antes de ejecutar los experimentos que:
        # - haya al menos un episodio
        # - haya al menos una ronda
        # - que la ventana de convergencia tiene que ser positiva
        # - + comprobación de parámetros de entrenamiento
        if self.episodes < 1 or self.rounds_per_episode < 1:
            raise ValueError("Debe haber al menos un episodio y una ronda.")
        if self.evaluation_rounds <= 0:
            raise ValueError(
                "Debe de haber al menos una ronda para la fase de evaluación."
            )
        if self.convergence_window < 1:
            raise ValueError("convergence_window debe ser positivo.")
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha debe estar en (0, 1].")
        if not 0 <= self.gamma <= 1:
            raise ValueError("gamma debe estar en [0, 1].")
        if not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon debe estar en [0, 1].")
        if not 0 <= self.epsilon_min <= self.epsilon:
            raise ValueError("epsilon_min debe estar entre 0 y epsilon.")
        if not 0 < self.epsilon_decay <= 1:
            raise ValueError("epsilon_decay debe estar en (0, 1].")
