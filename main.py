import argparse
from pathlib import Path
from datetime import datetime
import time

from games import PrisonersDilemma, StagHunt
from experiments import ExperimentConfig, ExperimentRunner


def main():
    parser = argparse.ArgumentParser(
        description="Experimentos de Independent Q-Learning multiagente."
    )
    # juego que se desea ejecutar
    parser.add_argument(
        "--game",
        choices=["prisoners_dilemma", "stag_hunt", "both"],
        default="both",
    )
    # parámetros generales del experimento
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=500)
    parser.add_argument("--output", default="results")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    # configuración baseline
    config = ExperimentConfig(
        episodes=args.episodes,
        rounds_per_episode=args.rounds,
        output_dir=args.output,
        make_plots=not args.no_plots,
    )
    games = {
        "prisoners_dilemma": PrisonersDilemma,
        "stag_hunt": StagHunt,
    }
    selected_games = games.keys() if args.game == "both" else [args.game]
    # tiempo total de ejecución
    total_start = time.perf_counter()
    total_experiments = len(selected_games)
    experiment_number = 0
    for game_name in selected_games:
        experiment_number += 1
        experiment_start = time.perf_counter()
        start_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print("\n" + "=" * 65)
        print(f"EXPERIMENTO {experiment_number}/{total_experiments}")
        print(f"Juego: {game_name}")
        print("Configuración: baseline")
        print(f"Inicio: {start_timestamp}")
        print(f"Semillas: {len(config.seeds)}")
        print(f"Episodios por semilla: {config.episodes}")
        print(f"Rondas por episodio: {config.rounds_per_episode}")
        print("=" * 65, flush=True)
        game_output = Path(config.output_dir) / "baseline" / game_name
        experiment_config = ExperimentConfig(
            episodes=config.episodes,
            rounds_per_episode=config.rounds_per_episode,
            evaluation_rounds=config.evaluation_rounds,
            seeds=config.seeds,
            alpha=config.alpha,
            gamma=config.gamma,
            epsilon=config.epsilon,
            epsilon_min=config.epsilon_min,
            epsilon_decay=config.epsilon_decay,
            convergence_window=config.convergence_window,
            output_dir=str(game_output),
            make_plots=config.make_plots,
        )
        runner = ExperimentRunner(
            experiment_config,
            games[game_name],
        )
        runner.run()
        elapsed = time.perf_counter() - experiment_start
        end_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"\nFinalizado: baseline - {game_name}")
        print(f"Fin: {end_timestamp}")
        print(f"Duración: {elapsed / 60:.2f} minutos " f"({elapsed:.2f} segundos)")
        print(f"Resultados guardados en: {game_output}")
    total_elapsed = time.perf_counter() - total_start
    print("\n" + "=" * 65)
    print("TODOS LOS EXPERIMENTOS HAN FINALIZADO")
    print(f"Experimentos ejecutados: {total_experiments}")
    print(f"Duración total: {total_elapsed / 60:.2f} minutos")
    print(f"Duración total: {total_elapsed / 3600:.2f} horas")
    print("=" * 65)


if __name__ == "__main__":
    main()
