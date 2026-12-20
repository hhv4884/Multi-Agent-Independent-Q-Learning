from .matrix_game import MatrixGame


class StagHunt(MatrixGame):
    # cada agente puede o cazar un ciervo (S, stag) o una liebre (H, hare)
    name = "stag_hunt"
    actions = ["S", "H"]

    # inicialización del problema
    def __init__(self):
        # para este juego se establece el siguiente orden de recompensas:
        # 4 > 3 > 2 > 0.
        # - 4-> recompensa más alta, obtenida cuando ambos agentes coordinan
        #   sus acciones y cazan el ciervo
        # - 3-> recompensa por cazar la liebre mientras el otro agente caza
        #   el ciervo
        # - 2-> recompensa obtenida cuando ambos agentes eligen cazar la liebre
        # - 0-> recompensa por intentar cazar el ciervo sin que el otro agente
        #   también lo haga
        #
        # con esta distribución de recompensas hace que cazar el ciervo sea la
        # opción más beneficiosa si ambos agentes se coordinan, mientras que cazar
        # la liebre constituye una alternativa más segura si no existe
        # información sobre la decisión del otro agente.
        self.payoffs = {
            ("S", "S"): (4.0, 4.0),
            ("S", "H"): (0.0, 3.0),
            ("H", "S"): (3.0, 0.0),
            ("H", "H"): (2.0, 2.0),
        }

    def get_rewards(self, action_1, action_2):
        self._validate(action_1, action_2)
        return self.payoffs[(action_1, action_2)]

    def _validate(self, action_1, action_2):
        if action_1 not in self.actions or action_2 not in self.actions:
            raise ValueError(f"Acciones inválidas: {action_1}, {action_2}")
