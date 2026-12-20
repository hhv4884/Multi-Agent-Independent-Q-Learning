from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# recibe los dataframes con los resultados y crea una carpeta llamada
# plots dentro del directorio de salida.
# genera 4 gráficas:
# 1.recompensa media durante el entrenamiento -> representa la evolución
# de la recompensa media obtenida por los dos agentes en cada ronda. Sirve
# para comparar cómo influye la comunicación con las recompensas que
# reciben los agentes durante el aprendizaje.
# 2.tasa de convergencia -> representa el porcentaje de episodios en los
# que los agentes han mantenido un equilibrio de nash durante el número de
# rondas consecutivas establecido en convergence_window. Compara la frecuencia
# con la que se alcanza la convergencia en ambos escenarios.
# 3.tiempo medio de convergencia -> representa el número medio de rondas que
# necesitan los agentes para alcanzar la primera ventana de convergencia.
# El cálculo considera únicamente los episodios que han convergido.
# 4.estabilidad del comportamiento -> representa la variación media de las frecuencias
# de las acciones seleccionadas por los agentes entre dos ventanas consecutivas
# de rondas. Se utiliza la distancia de variación total: valores próximos a 0
# indican que las frecuencias de las acciones han cambiado poco entre ambas
# ventanas.
# 5. frecuencia de selección de los equilibrios de nash -> representa la proporción
# de veces que se alcanza cada equilibrio de Nash durante los episodios de entrenamiento.
# 6. evolución de la exploración -> representa la evolución del valor medio
# de epsilon durante el entrenamiento.
# 7. frecuencia de selección de acciones -> representa la proporción de veces
# que cada agente selecciona cada acción, permitiendo comparar el comportamiento
# de ambos escenarios.
def create_plots(
    rounds_df,
    runs_df,
    aggregate_df,
    evaluation_rounds_df,
    evaluation_runs_df,
    output_dir,
    game_name,
):
    output_dir = Path(output_dir)
    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    rounds_df = rounds_df.copy()
    evaluation_rounds_df = evaluation_rounds_df.copy()
    runs_df = runs_df.copy()
    evaluation_runs_df = evaluation_runs_df.copy()
    rounds_df["phase"] = "Entrenamiento"
    evaluation_rounds_df["phase"] = "Evaluación"
    runs_df["phase"] = "Entrenamiento"
    evaluation_runs_df["phase"] = "Evaluación"
    all_rounds_df = pd.concat(
        [rounds_df, evaluation_rounds_df],
        ignore_index=True,
    )
    all_runs_df = pd.concat(
        [runs_df, evaluation_runs_df],
        ignore_index=True,
    )
    communication_labels = [
        ("none", "Sin comunicación"),
        ("actions", "Comunicación de acciones"),
        ("observations", "Comunicación de observaciones"),
    ]
    phase_styles = {
        "Entrenamiento": "-",
        "Evaluación": "--",
    }
    # ---------------------------------------------------------
    # 1. Recompensa media durante entrenamiento y evaluación
    # ---------------------------------------------------------
    grouped_rewards = (
        all_rounds_df.groupby(["communication", "phase", "round"])[
            ["reward_1", "reward_2"]
        ]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(16, 9))
    for communication, communication_label in communication_labels:
        for phase, linestyle in phase_styles.items():
            subset = grouped_rewards[
                (grouped_rewards["communication"] == communication)
                & (grouped_rewards["phase"] == phase)
            ]
            if not subset.empty:
                mean_reward = (subset["reward_1"] + subset["reward_2"]) / 2
                ax.plot(
                    subset["round"],
                    mean_reward,
                    linestyle=linestyle,
                    linewidth=1.8,
                    label=f"{communication_label} - {phase}",
                )
    ax.set_xlabel("Ronda", fontsize=12)
    ax.set_ylabel("Recompensa media por agente", fontsize=12)
    ax.tick_params(axis="both", labelsize=10)
    ax.grid(
        axis="both",
        linestyle="--",
        alpha=0.3,
    )
    fig.suptitle(
        f"{game_name}: recompensas en entrenamiento y evaluación",
        fontsize=15,
        y=0.99,
    )
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=3,
        fontsize=10,
        frameon=True,
    )
    fig.subplots_adjust(
        left=0.08,
        right=0.97,
        top=0.78,
        bottom=0.12,
    )
    fig.savefig(
        plot_dir / f"{game_name}_rewards.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # ---------------------------------------------------------
    # 1. Recompensa media durante entrenamiento y evaluación
    # ---------------------------------------------------------

    grouped_rewards = (
        all_rounds_df.groupby(["communication", "phase", "round"])[
            ["reward_1", "reward_2"]
        ]
        .mean()
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(16, 9))
    for communication, communication_label in communication_labels:
        for phase, linestyle in phase_styles.items():
            subset = grouped_rewards[
                (grouped_rewards["communication"] == communication)
                & (grouped_rewards["phase"] == phase)
            ]
            if not subset.empty:
                mean_reward = (subset["reward_1"] + subset["reward_2"]) / 2
                ax.plot(
                    subset["round"],
                    mean_reward,
                    linestyle=linestyle,
                    linewidth=1.8,
                    label=f"{communication_label} - {phase}",
                )
    ax.set_xlabel("Ronda", fontsize=12)
    ax.set_ylabel("Recompensa media por agente", fontsize=12)
    ax.tick_params(axis="both", labelsize=10)
    ax.grid(
        axis="both",
        linestyle="--",
        alpha=0.3,
    )
    ax.set_title(
        f"{game_name}: recompensas en entrenamiento y evaluación",
        fontsize=15,
        pad=20,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.22),
        ncol=3,
        fontsize=10,
        frameon=True,
    )
    fig.subplots_adjust(
        left=0.08,
        right=0.97,
        top=0.72,
        bottom=0.12,
    )
    fig.savefig(
        plot_dir / f"{game_name}_rewards.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # ---------------------------------------------------------
    # 2. Tasa de convergencia
    # ---------------------------------------------------------

    convergence_by_seed = (
        all_runs_df.groupby(["communication", "phase", "seed"])["converged"]
        .mean()
        .reset_index()
    )
    convergence_data = (
        convergence_by_seed.groupby(["communication", "phase"])["converged"]
        .agg(["mean", "count"])
        .reset_index()
    )
    communication_order = [
        "none",
        "actions",
        "observations",
    ]
    phase_order = [
        "Entrenamiento",
        "Evaluación",
    ]
    convergence_data["communication_order"] = convergence_data["communication"].map(
        {name: i for i, name in enumerate(communication_order)}
    )
    convergence_data["phase_order"] = convergence_data["phase"].map(
        {name: i for i, name in enumerate(phase_order)}
    )
    convergence_data = convergence_data.sort_values(
        ["communication_order", "phase_order"]
    ).reset_index(drop=True)
    positions = range(len(convergence_data))
    label_names = {
        "none": "Sin comunicación",
        "actions": "Comunicación de acciones",
        "observations": "Comunicación de observaciones",
    }
    labels = [
        f"{label_names[row.communication]}\n{row.phase}"
        for row in convergence_data.itertuples()
    ]
    values = convergence_data["mean"] * 100
    plt.figure(figsize=(12, 6))
    bars = plt.bar(positions, values, width=0.7)
    plt.xticks(
        positions,
        labels,
        rotation=25,
        ha="right",
        fontsize=9,
    )
    plt.ylabel("Tasa de convergencia (%)")
    plt.ylim(0, 110)
    plt.title(f"{game_name}: tasa de convergencia")
    plt.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )
    plt.tight_layout()
    plt.savefig(
        plot_dir / f"{game_name}_convergence.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # ---------------------------------------------------------
    # 3. Tiempo medio de convergencia
    # ---------------------------------------------------------

    convergence_times = all_runs_df[all_runs_df["convergence_round"].notna()]
    convergence_times = (
        convergence_times.groupby(["communication", "phase"])["convergence_round"]
        .mean()
        .reset_index()
    )
    communication_order = [
        "none",
        "actions",
        "observations",
    ]
    phase_order = [
        "Entrenamiento",
        "Evaluación",
    ]
    convergence_times["communication_order"] = convergence_times["communication"].map(
        {name: i for i, name in enumerate(communication_order)}
    )
    convergence_times["phase_order"] = convergence_times["phase"].map(
        {name: i for i, name in enumerate(phase_order)}
    )
    convergence_times = convergence_times.sort_values(
        ["communication_order", "phase_order"]
    ).reset_index(drop=True)
    positions = range(len(convergence_times))
    label_names = {
        "none": "Sin comunicación",
        "actions": "Comunicación de acciones",
        "observations": "Comunicación de observaciones",
    }
    labels = [
        f"{label_names[row.communication]}\n{row.phase}"
        for row in convergence_times.itertuples()
    ]
    values = convergence_times["convergence_round"]
    plt.figure(figsize=(14, 7))
    plt.bar(positions, values, width=0.7)
    plt.xticks(
        positions,
        labels,
        rotation=25,
        ha="right",
        fontsize=9,
    )
    plt.ylabel("Rondas hasta la convergencia")
    plt.xlabel("Escenario de comunicación y fase")
    plt.title(f"{game_name}: tiempo medio de convergencia")
    plt.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        plot_dir / f"{game_name}_convergence_time.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    # ---------------------------------------------------------
    # 4. Estabilidad del comportamiento
    # ---------------------------------------------------------

    stability_data = (
        all_runs_df.groupby(["communication", "phase"])["policy_variation"]
        .mean()
        .reset_index()
    )
    stability_data = stability_data[stability_data["policy_variation"].notna()]
    communication_order = [
        "none",
        "actions",
        "observations",
    ]
    phase_order = [
        "Entrenamiento",
        "Evaluación",
    ]
    communication_names = {
        "none": "Sin comunicación",
        "actions": "Comunicación de acciones",
        "observations": "Comunicación de observaciones",
    }
    stability_data["communication_order"] = stability_data["communication"].map(
        {name: i for i, name in enumerate(communication_order)}
    )
    stability_data["phase_order"] = stability_data["phase"].map(
        {name: i for i, name in enumerate(phase_order)}
    )
    stability_data = stability_data.sort_values(
        ["communication_order", "phase_order"]
    ).reset_index(drop=True)
    positions = range(len(stability_data))
    labels = [
        f"{communication_names[row.communication]}\n{row.phase}"
        for row in stability_data.itertuples()
    ]
    values = stability_data["policy_variation"]
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.bar(
        positions,
        values,
        width=0.7,
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(
        labels,
        rotation=25,
        ha="right",
        fontsize=10,
    )
    ax.set_ylabel("Variación de las frecuencias de acción", fontsize=11)
    ax.set_xlabel("Escenario de comunicación y fase", fontsize=11)
    ax.set_title(
        f"{game_name}: estabilidad del comportamiento",
        fontsize=14,
        pad=20,
    )
    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )
    fig.subplots_adjust(
        bottom=0.25,
        top=0.90,
        left=0.10,
        right=0.97,
    )
    fig.savefig(
        plot_dir / f"{game_name}_policy_stability.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # ---------------------------------------------------------
    # 5. Frecuencia de selección de los equilibrios de Nash
    # ---------------------------------------------------------

    nash_columns = [
        column for column in all_runs_df.columns if column.startswith("nash_rate__")
    ]
    if nash_columns:
        nash_data = all_runs_df.melt(
            id_vars=["communication", "phase", "seed"],
            value_vars=nash_columns,
            var_name="equilibrium",
            value_name="frequency",
        )
        grouped_nash = (
            nash_data.groupby(["communication", "phase", "equilibrium"])["frequency"]
            .mean()
            .reset_index()
        )
        communication_order = [
            "none",
            "actions",
            "observations",
        ]
        phase_order = [
            "Entrenamiento",
            "Evaluación",
        ]
        equilibrium_order = nash_columns
        communication_names = {
            "none": "Sin comunicación",
            "actions": "Comunicación de acciones",
            "observations": "Comunicación de observaciones",
        }
        fig, ax = plt.subplots(figsize=(18, 9))
        positions = []
        labels = []
        values = []
        position = 0
        group_positions = []
        for communication in communication_order:
            for phase in phase_order:
                subset = grouped_nash[
                    (grouped_nash["communication"] == communication)
                    & (grouped_nash["phase"] == phase)
                ]
                if subset.empty:
                    continue
                subset = (
                    subset.set_index("equilibrium")
                    .reindex(equilibrium_order)
                    .dropna()
                    .reset_index()
                )
                current_group = []
                for row in subset.itertuples():
                    positions.append(position)
                    values.append(row.frequency * 100)
                    equilibrium_name = row.equilibrium.replace(
                        "nash_rate__", ""
                    ).replace("__", ", ")
                    labels.append(
                        f"({equilibrium_name})\n"
                        f"{communication_names[communication]}\n"
                        f"{phase}"
                    )
                    current_group.append(position)
                    position += 1
                group_positions.append(current_group)
                position += 1
        ax.bar(
            positions,
            values,
            width=0.65,
        )
        ax.set_xticks(positions)
        ax.set_xticklabels(
            labels,
            rotation=35,
            ha="right",
            fontsize=9,
        )
        ax.set_ylabel("Frecuencia de selección (%)", fontsize=11)
        ax.set_xlabel(
            "Equilibrio de Nash, escenario de comunicación y fase",
            fontsize=11,
        )
        ax.set_title(
            f"{game_name}: frecuencia de selección de los equilibrios de Nash",
            fontsize=14,
            pad=20,
        )
        ax.set_ylim(0, 105)
        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.3,
        )
        fig.tight_layout()
        fig.savefig(
            plot_dir / f"{game_name}_nash_equilibria.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

    # ---------------------------------------------------------
    # 6. Frecuencia de selección de acciones por agente
    # ---------------------------------------------------------

    action_columns = [
        column
        for column in all_runs_df.columns
        if column.startswith("action_rate_agent_")
    ]
    if action_columns:
        action_data = all_runs_df.melt(
            id_vars=["communication", "phase", "seed"],
            value_vars=action_columns,
            var_name="agent_action",
            value_name="frequency",
        )
        grouped_actions = (
            action_data.groupby(["communication", "phase", "agent_action"])["frequency"]
            .mean()
            .reset_index()
        )
        fig, ax = plt.subplots(figsize=(18, 11))
        for communication, communication_label in communication_labels:
            for phase in phase_styles:
                subset = grouped_actions[
                    (grouped_actions["communication"] == communication)
                    & (grouped_actions["phase"] == phase)
                ]
                if not subset.empty:
                    ax.bar(
                        [
                            f"{action.replace('action_rate_', '').replace('__', ' - ')}\n"
                            f"{communication_label}\n{phase}"
                            for action in subset["agent_action"]
                        ],
                        subset["frequency"] * 100,
                        label=f"{communication_label} - {phase}",
                    )
        ax.set_ylabel("Frecuencia de selección (%)", fontsize=11)
        ax.set_xlabel("Agente, acción, escenario y fase", fontsize=11)
        ax.set_title(
            f"{game_name}: frecuencia de selección de acciones",
            fontsize=14,
            pad=45,
        )
        ax.set_ylim(0, 115)
        ax.tick_params(
            axis="x",
            rotation=45,
            labelsize=8,
            pad=10,
        )
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.12),
            ncol=3,
            fontsize=9,
            frameon=True,
        )
        ax.grid(
            axis="y",
            linestyle="--",
            alpha=0.3,
        )
        fig.subplots_adjust(
            bottom=0.30,
            top=0.72,
            left=0.08,
            right=0.97,
        )
        fig.savefig(
            plot_dir / f"{game_name}_action_frequencies.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

    # =========================================================
    # 8. Evolución de la frecuencia de selección de acciones
    # =========================================================

    df = rounds_df.copy()
    rounds_per_episode = df["round"].max()
    df["training_step"] = (df["episode"] - 1) * rounds_per_episode + df["round"]
    df["window"] = (df["training_step"] - 1) // 50
    actions_df = df.melt(
        id_vars=[
            "communication",
            "seed",
            "training_step",
            "window",
        ],
        value_vars=["action_1", "action_2"],
        var_name="agent",
        value_name="action",
    )
    actions_df["agent"] = actions_df["agent"].map(
        {
            "action_1": "Agente 1",
            "action_2": "Agente 2",
        }
    )
    frequencies = (
        actions_df.groupby(
            [
                "communication",
                "seed",
                "window",
                "agent",
                "action",
            ]
        )
        .size()
        .reset_index(name="count")
    )
    frequencies["frequency"] = frequencies["count"] / frequencies.groupby(
        ["communication", "seed", "window", "agent"]
    )["count"].transform("sum")
    mean_frequencies = (
        frequencies.groupby(["communication", "window", "agent", "action"])["frequency"]
        .mean()
        .reset_index()
    )
    mean_frequencies["training_step"] = mean_frequencies["window"] * 50 + 25.5
    communication_names = {
        "none": "Sin comunicación",
        "actions": "Comunicación de acciones",
        "observations": "Comunicación de observaciones",
    }
    agents = ["Agente 1", "Agente 2"]
    actions = sorted(df["action_1"].unique())
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(17, 7),
        sharey=True,
    )
    for ax, agent in zip(axes, agents):
        for communication, communication_label in communication_names.items():
            for action in actions:
                subset = mean_frequencies[
                    (mean_frequencies["communication"] == communication)
                    & (mean_frequencies["agent"] == agent)
                    & (mean_frequencies["action"] == action)
                ]
                if not subset.empty:
                    ax.plot(
                        subset["training_step"],
                        subset["frequency"] * 100,
                        marker="o",
                        markersize=3,
                        linewidth=1.6,
                        label=f"{communication_label} - Acción {action}",
                    )
        ax.set_title(agent)
        ax.set_xlabel("Rondas acumuladas de entrenamiento")
        ax.set_ylabel("Frecuencia de selección (%)")
        ax.set_ylim(0, 100)
        ax.grid(axis="both", linestyle="--", alpha=0.3)
        ax.legend(fontsize=8, loc="best")
    fig.suptitle(
        f"{game_name}: evolución de la frecuencia de selección de acciones",
        fontsize=15,
    )
    fig.tight_layout()
    fig.savefig(
        plot_dir / f"{game_name}_action_frequency_evolution.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # =========================================================
    # 9. Distribución de perfiles de acción conjunta
    # =========================================================

    df = all_rounds_df.copy()
    actions = sorted(set(df["action_1"].unique()) | set(df["action_2"].unique()))
    profiles = [(action_1, action_2) for action_1 in actions for action_2 in actions]
    communications = ["none", "actions", "observations"]
    phases = ["Entrenamiento", "Evaluación"]
    results = []
    for communication in communications:
        for phase in phases:
            subset = df[(df["communication"] == communication) & (df["phase"] == phase)]
            for seed in sorted(subset["seed"].unique()):
                seed_data = subset[subset["seed"] == seed]
                total_rounds = len(seed_data)
                if total_rounds == 0:
                    continue
                counts = seed_data.groupby(["action_1", "action_2"]).size().to_dict()
                for profile in profiles:
                    count = counts.get(profile, 0)
                    results.append(
                        {
                            "communication": communication,
                            "phase": phase,
                            "seed": seed,
                            "profile": profile,
                            "frequency": count / total_rounds,
                        }
                    )
    profile_df = pd.DataFrame(results)
    mean_profiles = (
        profile_df.groupby(["communication", "phase", "profile"])["frequency"]
        .mean()
        .reset_index()
    )
    communication_labels = {
        "none": "Sin comunicación",
        "actions": "Comunicación de acciones",
        "observations": "Comunicación de observaciones",
    }
    groups = [
        (communication, phase) for communication in communications for phase in phases
    ]
    x = list(range(len(groups)))
    width = 0.8 / len(profiles)
    fig, ax = plt.subplots(figsize=(16, 8))
    for i, profile in enumerate(profiles):
        values = []
        for communication, phase in groups:
            subset = mean_profiles[
                (mean_profiles["communication"] == communication)
                & (mean_profiles["phase"] == phase)
                & (mean_profiles["profile"] == profile)
            ]
            if subset.empty:
                values.append(0)
            else:
                values.append(subset["frequency"].iloc[0] * 100)
        positions = [position - 0.4 + width / 2 + i * width for position in x]
        ax.bar(
            positions,
            values,
            width=width,
            label=f"({profile[0]}, {profile[1]})",
        )
    labels = [
        f"{communication_labels[communication]}\n{phase}"
        for communication, phase in groups
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        rotation=20,
        ha="right",
    )
    ax.set_ylabel("Frecuencia de selección (%)")
    ax.set_xlabel("Escenario de comunicación y fase")
    ax.set_title(
        f"{game_name}: distribución de perfiles de acción conjunta",
        fontsize=14,
    )
    ax.set_ylim(0, 100)
    ax.legend(
        title="Perfil de acciones",
        fontsize=9,
    )
    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )
    fig.tight_layout()
    fig.savefig(
        plot_dir / f"{game_name}_joint_action_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)
