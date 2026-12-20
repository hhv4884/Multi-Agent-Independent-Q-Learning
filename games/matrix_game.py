from abc import ABC, abstractmethod
from typing import Dict, List, Tuple
from .nash import find_pure_nash_equilibria, find_pareto_efficient_profiles


# la estructura que deben de seguir los juegos
class MatrixGame(ABC):
    # cada juego debe especificar sus acciones y una función que devuelva
    # las recompensas correspondientes a cada combinación de acciones.
    # a partir de estos datos, la clase calcula automáticamente los
    # equilibrios de Nash y los perfiles pareto-eficientes.
    name: str
    actions: List[str]

    # obliga a que los juegos tengan un método para el cálculo de recompensas
    @abstractmethod
    def get_rewards(self, action_1: str, action_2: str) -> Tuple[float, float]:
        raise NotImplementedError

    # construye la matriz de recompensas correspondiente a todas las
    # combinaciones posibles de acciones a partir de las acciones y la
    # función de recompensa del juego
    @property
    def payoff_matrix(self) -> Dict[Tuple[str, str], Tuple[float, float]]:
        return {
            (a1, a2): self.get_rewards(a1, a2)
            for a1 in self.actions
            for a2 in self.actions
        }

    # obtiene los equilibrios de nash del juego utilizando sus acciones y
    # su función de recompensas. (ningún agente puede mejorar su recompensa
    # cambiando unilateralmente su acción)
    @property
    def nash_equilibria(self) -> List[Tuple[str, str]]:
        return find_pure_nash_equilibria(self.actions, self.get_rewards)

    # cálculo de los perfiles pareto-eficientes
    # para identificar aquellos casos pareto-eficientes, es decir, para
    # poder distinguir entre alcanzar un equilibrio de nash y un resultado que,
    # además de ser un equilibrio, sea eficiente para ambos agentes. (no
    # existe otro perfil de acciones que mejore la recompensa de al menos un
    # agente sin empeorar la del otro, mejorando estrictamente alguno)
    @property
    def pareto_efficient_profiles(self) -> List[Tuple[str, str]]:
        return find_pareto_efficient_profiles(self.actions, self.get_rewards)

    # obtiene los equilibrios de Nash que también son pareto-eficientes
    @property
    def efficient_equilibria(self) -> List[Tuple[str, str]]:
        pareto_profiles = self.pareto_efficient_profiles
        return [
            equilibrium
            for equilibrium in self.nash_equilibria
            if equilibrium in pareto_profiles
        ]

    # comprueba si un par de acciones pertenecen al equilibrio de nash
    def is_nash_equilibrium(self, action_1: str, action_2: str) -> bool:
        return (action_1, action_2) in self.nash_equilibria

    # comprueba si un perfil es un equilibrio de Nash pareto-eficiente
    def is_efficient_equilibrium(self, action_1: str, action_2: str) -> bool:
        return (action_1, action_2) in self.efficient_equilibria
