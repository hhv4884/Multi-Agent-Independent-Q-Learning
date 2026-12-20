from typing import Callable, List, Tuple


# calcula los equilibrios de nash en estrategias puras de un juego de dos jugadores
# a partir de sus acciones y función de recompensas.
# un perfil es un equilibrio de Nash si ningún jugador puede mejorar su recompensa
# cambiando unilateralmente su acción.
def find_pure_nash_equilibria(
    actions: List[str],
    get_rewards: Callable[[str, str], Tuple[float, float]],
    tolerance: float = 1e-12,
) -> List[Tuple[str, str]]:
    equilibria = []
    # se recorren todas las combinaciones posibles de acciones.
    for action_1 in actions:
        for action_2 in actions:
            # recompensas del perfil actual.
            reward_1, reward_2 = get_rewards(action_1, action_2)
            # mejor recompensa que puede conseguir el agente 1
            # manteniendo fija la acción del agente 2.
            best_reward_1 = max(
                get_rewards(other_action_1, action_2)[0] for other_action_1 in actions
            )
            # mejor recompensa que puede conseguir el agente 2
            # manteniendo fija la acción del agente 1.
            best_reward_2 = max(
                get_rewards(action_1, other_action_2)[1] for other_action_2 in actions
            )
            # ningún agente puede mejorar unilateralmente su recompensa.
            if (
                reward_1 >= best_reward_1 - tolerance
                and reward_2 >= best_reward_2 - tolerance
            ):
                equilibria.append((action_1, action_2))

    return equilibria


# obtiene los perfiles de acciones Pareto-eficientes de un juego de dos jugadores.
# un perfil es Pareto-eficiente si no existe otro perfil que mejore la recompensa
# de al menos un jugador sin empeorar la del otro.
def find_pareto_efficient_profiles(
    actions: List[str],
    get_rewards: Callable[[str, str], Tuple[float, float]],
    tolerance: float = 1e-12,
) -> List[Tuple[str, str]]:
    profiles = [(action_1, action_2) for action_1 in actions for action_2 in actions]
    efficient_profiles = []
    for profile in profiles:
        reward_1, reward_2 = get_rewards(*profile)
        dominated = False
        for other_profile in profiles:
            if other_profile == profile:
                continue
            other_reward_1, other_reward_2 = get_rewards(*other_profile)
            # comprueba si otro perfil mejora o mantiene ambas recompensas
            # y mejora al menos una.
            if (
                other_reward_1 >= reward_1 - tolerance
                and other_reward_2 >= reward_2 - tolerance
                and (
                    other_reward_1 > reward_1 + tolerance
                    or other_reward_2 > reward_2 + tolerance
                )
            ):
                dominated = True
                break
        if not dominated:
            efficient_profiles.append(profile)
    return efficient_profiles
