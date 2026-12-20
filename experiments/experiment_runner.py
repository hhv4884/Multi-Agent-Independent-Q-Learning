from pathlib import Path
import pandas as pd
from agents import IndependentQLearningAgent
from environment import MultiAgentEnvironment
from .metrics import summarize_run, aggregate_results


class ExperimentRunner:
    def __init__(self, config, game_factory):
        self.config = config
        print("Esta es la configuración del juego:\n")
        print(config)
        self.game_factory = game_factory
        print("Estos son los datos del juego:\n")
        print(f"Las acciones: {game_factory.actions}")
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # se llama una vez por combinación de escenario y seed
    def _create_environment(self, seed, communication_mode):
        game = self.game_factory()
        common = dict(
            actions=game.actions,
            # tasa de aprendizaje:
            # cuánto modifica el agente su conocimiento anterior
            alpha=self.config.alpha,
            # factor de descuento:
            # controla cuánto valora el agente las recompensas futuras frente
            # a las recompensas inmediatas
            gamma=self.config.gamma,
            # probabilidad de exploración:
            # controla cuánto explora el agente en lugar de elegir la acción
            # que considere mejor
            epsilon=self.config.epsilon,
            # exploración mínima:
            # establece el mínimo inferior al que puede llegar epsilon
            epsilon_min=self.config.epsilon_min,
            # factor de reducción de exploración:
            # determina cuánto disminuye epsilon en cada ronda
            epsilon_decay=self.config.epsilon_decay,
        )
        # los dos agentes que van a tomar parte del juego, con semillas distintas
        agent_1 = IndependentQLearningAgent(agent_id=1, seed=seed, **common)
        agent_2 = IndependentQLearningAgent(agent_id=2, seed=seed + 100, **common)
        env = MultiAgentEnvironment(
            game, agent_1, agent_2, communication_mode=communication_mode
        )
        return game, env

    # ejecuta todos los experimentos para los tres escenarios de comunicación:
    # sin comunicación, comunicación de acciones y comunicación de recompensas.
    # para cada escenario y semilla:
    # 1. crea el juego, los agentes y el entorno.
    # 2. ejecuta los episodios de entrenamiento.
    # 3. calcula las métricas correspondientes a cada episodio.
    # 4. guarda una copia de las tablas Q aprendidas por los agentes al finalizar
    #    el entrenamiento.
    # 5. ejecuta la fase de evaluación utilizando una política greedy.
    # 6. organiza los resultados en DataFrames y los almacena en archivos CSV.
    # 7. genera las gráficas, si así se ha indicado en la configuración.
    def run(self):
        all_rounds = []
        all_runs = []
        all_q_tables = []
        all_evaluation_rounds = []
        all_evaluation_runs = []
        game_name = self.game_factory().name
        for communication in ("none", "actions", "observations"):
            # ejecución del juego con comunicación y sin comunicación
            for seed in self.config.seeds:
                game, env = self._create_environment(seed, communication)
                for episode in range(1, self.config.episodes + 1):
                    # reinicio del episodio para reiniciar la memoria de la
                    # última acción del oponente y vacía el canal de comunicación.
                    # las tablas Q y los valores de epsilon de los agentes se
                    # conservan.
                    # reset_round_number permite que la ronda comience en 1 y
                    # no en el valor acumulado que tenía antes.
                    env.reset_episode(reset_round_number=True)
                    # almacena el resultado de todas las rondas del episodio actual
                    episode_history = []
                    for round_number in range(self.config.rounds_per_episode):
                        episode_end = round_number == self.config.rounds_per_episode - 1
                        # ejecución de la ronda completa
                        row = env.step(
                            explore=True, learn=True, episode_end=episode_end
                        )
                        row.update(
                            {
                                "game": game_name,
                                "communication": communication,
                                "seed": seed,
                                "episode": episode,
                            }
                        )
                        episode_history.append(row)
                        all_rounds.append(row)
                    summary = summarize_run(
                        episode_history, game, self.config.convergence_window
                    )
                    summary.update(
                        {
                            "game": game_name,
                            "communication": communication,
                            "seed": seed,
                            "episode": episode,
                        }
                    )
                    all_runs.append(summary)
                env.reset_episode(reset_round_number=True)
                # almacena los valores Q aprendidos por cada agente para poder
                # analizar las políticas aprendidas durante el entrenamiento
                for agent in (env.agent_1, env.agent_2):
                    for state, values in agent.q_snapshot().items():
                        for action, q_value in values.items():
                            all_q_tables.append(
                                {
                                    "game": game_name,
                                    "communication": communication,
                                    "seed": seed,
                                    "agent": agent.agent_id,
                                    "state": state,
                                    "action": action,
                                    "q_value": q_value,
                                }
                            )
                evaluation_history = []
                for _ in range(self.config.evaluation_rounds):
                    # tener en cuenta que en el caso en el que dos acciones
                    # cuenten con el mismo valor máximo de Q se elige
                    # aleatoriamente entre ellas
                    result = env.step(explore=False, learn=False)
                    result["game"] = game_name
                    result["communication"] = communication
                    result["seed"] = seed
                    evaluation_history.append(result)
                evaluation_summary = summarize_run(
                    evaluation_history,
                    game,
                    self.config.convergence_window,
                )
                all_evaluation_rounds.extend(evaluation_history)
                all_evaluation_runs.append(
                    {
                        "game": game_name,
                        "communication": communication,
                        "seed": seed,
                        **evaluation_summary,
                    }
                )
        rounds_df = pd.DataFrame(all_rounds)
        runs_df = pd.DataFrame(all_runs)
        q_df = pd.DataFrame(all_q_tables)
        aggregate_df = pd.DataFrame(aggregate_results(all_runs))
        rounds_df.to_csv(self.output_dir / f"{game_name}_rounds.csv", index=False)
        runs_df.to_csv(self.output_dir / f"{game_name}_runs.csv", index=False)
        q_df.to_csv(self.output_dir / f"{game_name}_q_tables.csv", index=False)
        aggregate_df.to_csv(self.output_dir / f"{game_name}_summary.csv", index=False)
        evaluation_rounds_df = pd.DataFrame(all_evaluation_rounds)
        evaluation_runs_df = pd.DataFrame(all_evaluation_runs)
        evaluation_rounds_df.to_csv(
            self.output_dir / f"{game_name}_evaluation_rounds.csv", index=False
        )
        evaluation_runs_df.to_csv(
            self.output_dir / f"{game_name}_evaluation_runs.csv", index=False
        )
        if self.config.make_plots:
            from .plotting import create_plots

            create_plots(
                rounds_df,
                runs_df,
                aggregate_df,
                evaluation_rounds_df,
                evaluation_runs_df,
                self.output_dir,
                game_name,
            )
        return {
            "rounds": rounds_df,
            "runs": runs_df,
            "q_tables": q_df,
            "summary": aggregate_df,
            "evaluation_rounds": evaluation_rounds_df,
            "evaluation_runs": evaluation_runs_df,
        }
