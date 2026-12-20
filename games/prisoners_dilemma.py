from .matrix_game import MatrixGame


class PrisonersDilemma(MatrixGame):
    # cada agente puede o cooperar (C) o defectar (D)
    name = "prisoners_dilemma"
    actions = ["C", "D"]

    # inicialización del constructor
    def __init__(self):
        # los valores de recompensa del dilema del prisionero siguen el orden:
        # T > R > P > S, donde:
        # - T (Temptation)-> recompensa por traicionar cuando el oponente coopera
        # - R (Reward)-> recompensa cuando ambos agentes cooperan
        # - P (Punishment)-> recompensa cuando ambos agentes traicionan
        # - S (Sucker): recompensa por cooperar cuando el oponente traiciona
        # los valores elegidos han sido T=5, R=3, P=1 y S=0.
        # este orden garantiza que traicionar sea siempre la mejor decisión
        # individual:
        # - en el caso en el que el oponente coopera, traicionar proporciona
        # 5 frente a los 3 que se obtendrían cooperando
        # - en el caso contrario, traicionar proporciona 1 frente a los 0
        #   que se obtendrían cooperando.
        #
        # Así, traicionar es una estrategia dominante para ambos agentes
        # y (D, D) es el único equilibrio de Nash. Sin embargo, ambos obtendrían
        # una recompensa mayor si cooperasen (C, C), lo que refleja el conflicto
        # entre el beneficio individual y el beneficio conjunto.
        self.payoffs = {
            ("C", "C"): (3.0, 3.0),
            ("C", "D"): (0.0, 5.0),
            ("D", "C"): (5.0, 0.0),
            ("D", "D"): (1.0, 1.0),
        }

    def get_rewards(self, action_1, action_2):
        # para comprobar si las acciones son válidas
        self._validate(action_1, action_2)
        return self.payoffs[(action_1, action_2)]

    def _validate(self, action_1, action_2):
        # tiene que estar dentro de las acciones contempladas
        if action_1 not in self.actions or action_2 not in self.actions:
            raise ValueError(f"Acciones inválidas: {action_1}, {action_2}")
