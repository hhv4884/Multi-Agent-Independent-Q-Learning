from agents import IndependentQLearningAgent
from communication import CommunicationChannel, Message


class MultiAgentEnvironment:
    NO_OBSERVATION = ("NO_OBSERVATION",)

    # inicialización del entorno
    def __init__(
        self,
        game,
        agent_1: IndependentQLearningAgent,
        agent_2: IndependentQLearningAgent,
        communication_mode: str = "none",
    ):
        self.game = game
        self.agent_1 = agent_1
        self.agent_2 = agent_2
        self.communication_mode = communication_mode
        if communication_mode not in ("none", "actions", "observations"):
            raise ValueError("Modo de comunicación no válido.")
        self.channel = CommunicationChannel()
        self.last_opponent_action = {1: None, 2: None}
        self.last_opponent_observation = {1: None, 2: None}
        self.round_number = 0

    # determina el estado que observa el agente antes de escoger la acción.
    # caso sin comunicación: los dos agentes reciben siempre el mismo estado
    # (NO_OBSERVATION).
    # caso comunicación de acciones: el estado contiene la última acción
    # realizada por el oponente en la ronda anterior.
    # caso comunicación de observaciones: el estado contiene la última
    # recompensa obtenida por el oponente.
    # tener en cuenta que, al principio de cada episodio todavía no existe
    # información previa, por lo que se utilizan estados especiales para
    # indicar esta situación.
    def _state_for(self, agent_id):
        # Caso 1: no existe comunicación.
        if self.communication_mode == "none":
            return self.NO_OBSERVATION
        # Caso 2: comunicación de acciones.
        if self.communication_mode == "actions":
            previous_action = self.last_opponent_action[agent_id]
            if previous_action is None:
                return ("NO_PREVIOUS_ACTION",)
            return (previous_action,)
        # Caso 3: comunicación de observaciones.
        if self.communication_mode == "observations":
            previous_observation = self.last_opponent_observation[agent_id]
            if previous_observation is None:
                return ("NO_PREVIOUS_OBSERVATION",)
            return ("OPPONENT_REWARD", previous_observation)

    # ejecuta una ronda completa del entorno:
    # 1. determina el estado que observa cada agente antes de actuar.
    # 2. cada agente selecciona una acción mediante epsilon-greedy o una política
    #    greedy, dependiendo del parámetro explore.
    # 3. el juego calcula las recompensas obtenidas por ambos agentes.
    # 4. se determinan los siguientes estados a partir de la información del
    #    oponente: su acción, su recompensa o un estado constante, según el modo
    #    de comunicación.
    # 5. si learn=True, se calculan los objetivos TD de ambos agentes y se
    #    actualizan sus respectivas tablas Q.
    # 6. si existe comunicación, ambos agentes envían y reciben mensajes con la
    #    información correspondiente a su modo de comunicación. Esta información
    #    estará disponible para construir el estado de la siguiente ronda.
    # 7. si learn=True, se reduce el parámetro epsilon de ambos agentes.
    #
    # el parámetro learn permite distinguir entre la fase de entrenamiento,
    # en la que se actualizan las tablas Q y se reduce epsilon, y la fase de
    # evaluación, en la que no se realizan estas modificaciones.
    def step(self, explore=True, learn=True, episode_end=False):
        self.round_number += 1
        # obtención de los estados de los agentes
        state_1 = self._state_for(1)
        state_2 = self._state_for(2)
        # para guardar los valores en las gráficas de manera correcta y no
        # posteriormente a que disminuya
        epsilon_1 = self.agent_1.epsilon
        epsilon_2 = self.agent_2.epsilon
        # se seleccionan las acciones antes de revelar los resultados
        # de la ronda
        action_1 = self.agent_1.select_action(state_1, explore=explore)
        action_2 = self.agent_2.select_action(state_2, explore=explore)
        # obtención de los resultados de la ronda
        reward_1, reward_2 = self.game.get_rewards(action_1, action_2)
        # información que comunica cada agente.
        if self.communication_mode == "actions":
            information_1 = action_1
            information_2 = action_2
        elif self.communication_mode == "observations":
            information_1 = reward_1
            information_2 = reward_2
        # comunicación (o no) de las acciones tomadas por los respectivos oponentes
        if self.communication_mode == "none":
            next_state_1 = self.NO_OBSERVATION
            next_state_2 = self.NO_OBSERVATION
        elif self.communication_mode == "actions":
            if episode_end:
                next_state_1 = ("NO_PREVIOUS_ACTION",)
                next_state_2 = ("NO_PREVIOUS_ACTION",)
            else:
                next_state_1 = (action_2,)
                next_state_2 = (action_1,)
        elif self.communication_mode == "observations":
            if episode_end:
                next_state_1 = ("NO_PREVIOUS_OBSERVATION",)
                next_state_2 = ("NO_PREVIOUS_OBSERVATION",)
            else:
                next_state_1 = ("OPPONENT_REWARD", reward_2)
                next_state_2 = ("OPPONENT_REWARD", reward_1)
        if learn:
            # calcular ambos objetivos TD antes de actualizar
            # cualquiera de las dos tablas Q
            target_1 = self.agent_1.compute_td_target(reward_1, next_state_1)
            target_2 = self.agent_2.compute_td_target(reward_2, next_state_2)
            # actualiza la tabla Q de cada agente utilizando el objetivo TD
            self.agent_1.update(
                state_1, action_1, reward_1, next_state_1, target=target_1
            )
            self.agent_2.update(
                state_2, action_2, reward_2, next_state_2, target=target_2
            )
        # en el caso en el que haya comunicación, se envían los mensajes
        # destacar que los mensajes se envían después de que ambos agentes
        # hayan seleccionado sus acciones. Por tanto, ninguno puede conocer
        # la acción del oponente en la ronda actual antes de decidir.
        # la información recibida se utilizará como observación en la siguiente
        # ronda, introduciendo un retardo de una ronda.
        if self.communication_mode != "none":
            # Cada agente envía la información correspondiente a su modo.
            self.channel.send(Message("INFORM", 1, self.round_number, information_1))
            self.channel.send(Message("INFORM", 2, self.round_number, information_2))
            # Recepción de los mensajes del oponente.
            messages_for_1 = self.channel.receive(1, self.round_number)
            messages_for_2 = self.channel.receive(2, self.round_number)
            if messages_for_1:
                message = messages_for_1[-1]
                if self.communication_mode == "actions":
                    self.last_opponent_action[1] = message.content
                elif self.communication_mode == "observations":
                    self.last_opponent_observation[1] = message.content
            if messages_for_2:
                message = messages_for_2[-1]
                if self.communication_mode == "actions":
                    self.last_opponent_action[2] = message.content
                elif self.communication_mode == "observations":
                    self.last_opponent_observation[2] = message.content
            self.channel.clear_before(self.round_number + 1)
        # se decrementa la posibilidad de exploración de los agentes
        # en la fase de entrenamiento
        if learn:
            self.agent_1.decay_exploration()
            self.agent_2.decay_exploration()
        # devolución de los resultados de la ronda
        return {
            "round": self.round_number,
            "state_1": str(state_1),
            "state_2": str(state_2),
            "action_1": action_1,
            "action_2": action_2,
            "reward_1": reward_1,
            "reward_2": reward_2,
            "next_state_1": str(next_state_1),
            "next_state_2": str(next_state_2),
            "epsilon_1": epsilon_1,
            "epsilon_2": epsilon_2,
        }

    def reset_episode(self, reset_round_number=False):
        self.last_opponent_action = {1: None, 2: None}
        self.last_opponent_observation = {1: None, 2: None}
        self.channel.clear()
        if reset_round_number:
            self.round_number = 0
