from collections import Counter
import math


# recibe el historial, los equilibrios de nash y el tamaño de la ventana
# identifica la primera ronda a partir de la cual los agentes escogen
# aquellas acciones que se han asignado como que son las que hacen que
# mantengan el aquilibrio de nash durante un número consecutivo de rondas
# igual al tamaño de la ventana
def first_sustained_nash_round(history, game, window):
    # comprueba si los agentes han mantenido un equilibrio de nash durante
    # un número consecutivo de rondas igual a convergence_window
    if len(history) < window:
        # en el caso en el que no tenga suficientes rondas no puede comprobar
        # la convergencia
        return None
    for end in range(window, len(history) + 1):
        # en el caso en el que si que cuente con suficientes rondas recorre
        # varias ventanas consecutivas
        block = history[end - window : end]
        # Perfil de acciones de la primera ronda de la ventana.
        equilibrium = (
            block[0]["action_1"],
            block[0]["action_2"],
        )
        # Comprueba que el perfil sea un equilibrio de Nash
        # y que se mantenga durante toda la ventana.
        if (
            game.is_nash_equilibrium(*equilibrium)
            and all(
                (row["action_1"], row["action_2"]) == equilibrium
                for row in block
            )
        ):
            return block[0]["round"]

    return None


# mide la variación de las distribuciones de las acciones de los agentes
# entre dos ventanas consecutivas de rondas utilizando la distancia de
# variación total:
# TV(P,Q) = 0.5 * sum(|P(a) - Q(a)|)
def policy_variation(history, window=50):
    if len(history) < 2 * window:
        return None

    # para calcular la frecuencia de las acciones (la proporción de veces
    # que se ha escogido x acción)
    def distribution(rows, agent_key, actions):
        counts = Counter(row[agent_key] for row in rows)
        n = len(rows)
        return {action: counts[action] / n for action in actions}

    previous = history[-2 * window : -window]
    current = history[-window:]
    actions = sorted(
        set(row["action_1"] for row in history)
        | set(row["action_2"] for row in history)
    )
    values = []
    for key in ("action_1", "action_2"):
        p = distribution(previous, key, actions)
        q = distribution(current, key, actions)
        # cálculo de la distancia de variación total
        values.append(0.5 * sum(abs(p[a] - q[a]) for a in actions))
    # devuelve la media de ambas distancias, mientras más cercano a 0 sea
    # el valor devuelto indica que las frecuencias de las acciones han
    # variado poco
    # esta métrica aproxima la estabilidad del comportamiento observado,
    # pero no mide directamente la variación de los valores Q ni de la
    # política interna del agente
    return sum(values) / len(values)


# se ejecuta cuando han terminado todas las rondas de un episodio para
# calcular las métricas:
# - convergencia sostenida a un equilibrio de nash
# - ronda en la que comienza la primera ventana de convergencia
# - recompensas medias de ambos agentes
# - proporción de rondas en las que se juega un equilibrio de nash
# - proporción de rondas en las que se juega un equilibrio eficiente
# - variación empírica de las acciones entre ventanas consecutivas
def summarize_run(history, game, convergence_window):
    # se obtienen todas las acciones conjunta
    joint_actions = [(r["action_1"], r["action_2"]) for r in history]
    # se comprueba la convergencia
    convergence_round = first_sustained_nash_round(history, game, convergence_window)
    efficient_rate = None
    # comprueba si el juego tiene equilibrios eficientes definidos
    if game.efficient_equilibria:
        efficient_rate = sum(
            game.is_efficient_equilibrium(*pair) for pair in joint_actions
        ) / len(joint_actions)
    # recoge la frecuencia de selección de cada equilibrio de nash
    nash_equilibrium_rates = {}
    for equilibrium in game.nash_equilibria:
        equilibrium_name = "__".join(equilibrium)
        nash_equilibrium_rates[f"nash_rate__{equilibrium_name}"] = joint_actions.count(
            equilibrium
        ) / len(joint_actions)
    # recoge la frecuencia de selección de cada acción por agente
    action_rates = {}
    for action in game.actions:
        action_rates[f"action_rate_agent_1__{action}"] = sum(
            r["action_1"] == action for r in history
        ) / len(history)
        action_rates[f"action_rate_agent_2__{action}"] = sum(
            r["action_2"] == action for r in history
        ) / len(history)
    result = {
        "converged": convergence_round is not None,
        "convergence_round": convergence_round,
        "mean_reward_agent_1": sum(r["reward_1"] for r in history) / len(history),
        "mean_reward_agent_2": sum(r["reward_2"] for r in history) / len(history),
        "total_mean_reward": sum(r["reward_1"] + r["reward_2"] for r in history)
        / len(history),
        "nash_action_rate": sum(
            game.is_nash_equilibrium(*pair) for pair in joint_actions
        )
        / len(joint_actions),
        "efficient_equilibrium_action_rate": efficient_rate,
        # cálculo de la variación de la política
        "policy_variation": policy_variation(
            history, window=min(50, max(1, len(history) // 2))
        ),
        "rounds": len(history),
    }
    result.update(nash_equilibrium_rates)
    result.update(action_rates)
    return result


# agrega los resultados una vez se hayan terminado todos los experimentos
# porque recibe el resumen de todos los episodios (all_runs)
# calcula las medias y las tasas de convergencia para comparar los escenarios
# con comunicación y sin comunicación
def aggregate_results(run_results):
    groups = {}
    for row in run_results:
        key = (row["game"], row["communication"])
        groups.setdefault(key, []).append(row)
    summaries = []
    for (game, communication), rows in groups.items():
        converged = [
            r["convergence_round"] for r in rows if r["convergence_round"] is not None
        ]
        summaries.append(
            {
                "game": game,
                "communication": communication,
                "episodes": len(rows),
                "convergence_rate": sum(r["converged"] for r in rows) / len(rows),
                "mean_convergence_round_converged_only": (
                    sum(converged) / len(converged) if converged else None
                ),
                "mean_reward_agent_1": sum(r["mean_reward_agent_1"] for r in rows)
                / len(rows),
                "mean_reward_agent_2": sum(r["mean_reward_agent_2"] for r in rows)
                / len(rows),
                "mean_total_reward": sum(r["total_mean_reward"] for r in rows)
                / len(rows),
                "mean_nash_action_rate": sum(r["nash_action_rate"] for r in rows)
                / len(rows),
                "mean_policy_variation": _mean_optional(
                    [r["policy_variation"] for r in rows]
                ),
                "mean_efficient_equilibrium_action_rate": _mean_optional(
                    [r["efficient_equilibrium_action_rate"] for r in rows]
                ),
            }
        )
    return summaries


# calcula las medias ignorando los valores ausentes (None o NaN)
def _mean_optional(values):
    values = [v for v in values if v is not None and not math.isnan(v)]
    return sum(values) / len(values) if values else None
