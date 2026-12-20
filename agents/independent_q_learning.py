import random
from typing import Hashable, Dict, List


class IndependentQLearningAgent:
    def __init__(
        self,
        agent_id: int,
        actions: List[str],
        alpha: float = 0.1,
        gamma: float = 0.95,
        # este es el caso de máxima exploración al principio
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        # permite reproducir las decisiones aleatorias de su ejecución
        seed: int | None = None,
    ):
        # validación de parámetros
        if not 0 < alpha <= 1:
            raise ValueError("alpha debe estar en (0, 1].")
        if not 0 <= gamma <= 1:
            raise ValueError("gamma debe estar en [0, 1].")
        if not 0 <= epsilon <= 1 or not 0 <= epsilon_min <= 1:
            raise ValueError("epsilon y epsilon_min deben estar en [0, 1].")
        if not 0 <= epsilon_min <= epsilon:
            raise ValueError("epsilon_min debe estar entre 0 y epsilon.")
        if not 0 < epsilon_decay <= 1:
            raise ValueError("epsilon_decay debe estar en (0, 1].")
        if not actions:
            raise ValueError("El agente debe tener al menos una acción.")
        if len(actions) != len(set(actions)):
            raise ValueError("La lista de acciones no puede contener duplicados.")
        self.agent_id = agent_id
        self.actions = list(actions)
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        # almacena el valor que el agente asigna a cada acción en cada estado
        self.q_table: Dict[Hashable, Dict[str, float]] = {}
        # generador de números pseudoaleatorios independiente para cada agente
        self.rng = random.Random(seed)

    # comprueba si un estado ya existe en la tabla q, en el caso de que no
    # lo crea e inicializa todos sus valores a 0 (para aprenderlo mediante
    # la experiencia)
    def _ensure_state(self, state: Hashable):
        if state not in self.q_table:
            self.q_table[state] = {action: 0.0 for action in self.actions}
        return self.q_table[state]

    # decide que acción realizará el agente en cada ronda que usa la estrategia
    # epsilon-greedy, que tiene dos opciones:
    # - explorar: con una probabilidad epsilon, elegir una acción aleatoria
    # (con el uso del rng)
    # - explotar: con probabilidad 1 - epsilon, elegir la acción que tenga
    # el mayor valor de Q en el estado actual. En caso de empate,
    # el desempate se realiza de manera aleatoria
    def select_action(self, state: Hashable, explore: bool = True) -> str:
        # el parámetro explore permite desactivar la exploración durante la
        # evaluación y utilizar solo la política greedy
        values = self._ensure_state(state)
        if explore and self.rng.random() < self.epsilon:
            return self.rng.choice(self.actions)
        # el mejor valor de Q
        best_value = max(values.values())
        # en caso de empate, de manera aleatoria selecciona una acción
        best_actions = [
            action
            for action, value in values.items()
            if abs(value - best_value) < 1e-12
        ]
        return self.rng.choice(best_actions)

    # calcula el objetivo de aprendizaje TD(Temporal Difference Target),
    # la recompensa que el agente espera obtener teniendo en cuenta la
    # recompensa inmediata y la mejor recompensa futura estimada
    # TDTarget = r + gamma * max(Q(s', a'))
    # reward: recompensa obtenida tras realizar la acción
    # gamma: factor de descuento de las recompensas futuras
    # next_state: estado observado después de ejecutar la acción
    # max(Q): mejor valor de Q estimado entre las acciones disponibles
    # en el siguiente estado
    def compute_td_target(self, reward: float, next_state: Hashable) -> float:
        # next_state:
        # el estado al que llega el agente después de realizar una acción
        # almacena los valores Q de las acciones disponibles en ese estado
        next_values = self._ensure_state(next_state)
        return reward + self.gamma * max(next_values.values())

    # actualiza la tabla Q
    # Q(s,a) = Q(s,a) + alpha * [r + gamma * max(Q(s',a')) - Q(s,a)]
    def update(self, state, action, reward, next_state, target=None):
        # el diccionario con los valores de Q actuales
        current_values = self._ensure_state(state)
        # objetivo TD, cuánto debería de valer aproximadamente la acción
        # realizada teniendo en cuenta la recompensa y el mejor valor futuro
        # estimado
        if target is None:
            target = self.compute_td_target(reward, next_state)
        # 1.el cálculo del error TD (target - current_values[action])
        # 2.multiplica el error TD por la tasa de aprendizaje
        # 3.se suma al resultado actual de Q
        current_values[action] += self.alpha * (target - current_values[action])

    # reducción progresiva de la probabilidad de exploración del agente
    def decay_exploration(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # devuelve una copia de la tabla Q del agente
    # sirve para obtener los valores Q finales de ambos agentes y guardarlos
    # en el archivo de los resultados del experimento
    def q_snapshot(self):
        return {str(state): dict(values) for state, values in self.q_table.items()}
