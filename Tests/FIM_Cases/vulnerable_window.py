
import os
import re
import time
import arritmic3d as a3d
import numpy as np
import pandas as pd
import sys

sys.path.append('./test')
from plot_functions import delete_case_dir

# ============================================================
# 1. ANÁLISE DO ACM
# ============================================================

def analyze_acm (file_path, expected_stims = 2):

    total = 0
    soma_normal = 0
    soma_bloqueio = 0
    soma_espiral = 0

    nstim_espiral = []
    ta_espiral = []

    with open(file_path, "r") as file:

        for line in file:

            index = line.find("[")

            if index == -1:
                continue

            value_part = line[:index].strip()
            parts = value_part.split()

            if len(parts) < 2:
                continue

            coord_fields = parts[0].split(",")

            total += 1

            n_activations = int(float(parts[1]))

            if n_activations == -1:
                continue

            if n_activations > expected_stims:

                soma_espiral += 1
                nstim_espiral.append(n_activations)

                tempos = line[index + 1:line.find("]", index)].split()

                if tempos:
                    ta_espiral.append(float(tempos[-1]))

            elif n_activations == expected_stims:

                soma_normal += 1

            else:

                soma_bloqueio += 1

    if total == 0:
        raise ValueError("Nenhuma célula saudável encontrada no ACM.")

    # Porcentagens
    taxa_normal = soma_normal * 100 / total
    taxa_bloqueio = soma_bloqueio * 100 / total
    taxa_espiral = soma_espiral * 100 / total

    # Estatísticas das células com reentrada
    if nstim_espiral:

        mean_stim = np.mean(nstim_espiral)
        min_stim = np.min(nstim_espiral)
        max_stim = np.max(nstim_espiral)

        min_last_at = min(ta_espiral) if ta_espiral else np.nan
        max_last_at = max(ta_espiral) if ta_espiral else np.nan

    else:

        mean_stim = np.nan
        min_stim = np.nan
        max_stim = np.nan
        min_last_at = np.nan
        max_last_at = np.nan

    # Classificação
    if taxa_espiral >= 10:
        classification = "Espiral"

    elif taxa_bloqueio > 50:
        classification = "Bloqueio"

    else:
        classification = "Propagacao_Normal"

    return {
        "total_cells": total,
        "normal_cells": soma_normal,
        "block_cells": soma_bloqueio,
        "spiral_cells": soma_espiral,
        "taxa_normal": taxa_normal,
        "taxa_bloqueio": taxa_bloqueio,
        "taxa_espiral": taxa_espiral,
        "classification": classification,
        "mean_stim": mean_stim,
        "min_stim": min_stim,
        "max_stim": max_stim,
        "min_last_at": min_last_at,
        "max_last_at": max_last_at
    }


# ============================================================
# 2. EXECUÇÃO DA SIMULAÇÃO
# ============================================================

def run (case_dir, solver_type, fiber, s2_time):

    delete_case_dir(case_dir)

    os.makedirs(
        os.path.join(case_dir, "input_data"),
        exist_ok=True
    )

    # Construção da malha
    slab_path = os.path.join(
        case_dir, "input_data", "slab.vtk"
    )

    slab_args = [
        slab_path,
        "--nnodes", "501", "501", "2",
        "--spacing", "0.1", "0.1", "0.1",

        "--field", "restitution_model", "8",

        "--region",
        '{"shape": "side", "side": "south", "thickness": 25, "activation_region": 1}',

        "--region",
        '{"shape": "square", "cx": 0.0, "cy": 0.0, "r1": 25.0, "r2": 25.0, "activation_region": 2, "mode": "bitwise_or"}',

        "--field", "fibers_orientation", fiber
    ]

    a3d.build_slab(
        args_list = slab_args,
        save = True
    )

    # Configuração da simulação
    config = {
        "VTK_INPUT_FILE": slab_path,
        "SAVE_ACM": True,
        "APD_MODEL": "config_TenTuscher",
        "CV_MODEL": "config_TenTuscher",
        "ELECTROTONIC_EFFECT": 0.0,
        "CV_MEMORY_COEFF": 0.0,
        "APD_MEMORY_COEFF": 0.0,
        "SIMULATION_DURATION": 1000,
        "VTK_OUTPUT_PERIOD": 20,
        "VTK_OUTPUT_INITIAL_TIME": float(s2_time) - 1.110107,
        "COND_VELOC_TRANSVERSAL_REDUCTION": 0.268355,

        "PROTOCOL": [
            {
                "ACTIVATION_REGION": 1,
                "FIRST_ACTIVATION_TIME": 1.110107,
                "N_STIMS_PACING": [1],
                "BCL": [1000]
            },
            {
                "ACTIVATION_REGION": 2,
                "FIRST_ACTIVATION_TIME": float(s2_time),
                "N_STIMS_PACING": [1],
                "BCL": [float(s2_time)]
            }
        ]
    }

    print(f"\n--- S1-S2: {s2_time} ms ---")

    start_time = time.time()

    a3d.arritmic3d(
        case_dir,
        config = config,
        solver_type = solver_type
    )

    end_time = time.time()

    # Leitura do ACM
    file_path = os.path.join(
        case_dir,
        "Activation_Times.acm"
    )

    metrics = analyze_acm(
        file_path,
        expected_stims = 2
    )

    metrics["S2"] = s2_time
    metrics["execution_time_min"] = (end_time - start_time) / 60

    print(
        f"Resultado: {metrics['classification']}\n"
        f"Espiral: {metrics['taxa_espiral']:.2f}%\n"
        f"Bloqueio: {metrics['taxa_bloqueio']:.2f}%\n"
        f"Normal: {metrics['taxa_normal']:.2f}%"
    )

    return metrics


# ============================================================
# 3. VARREDURA S1-S2
# ============================================================

angles = [0]

S1_TIME = 1.110107

# s2_times = np.arange(200, 500, 10)
s2_times = [320]

results = []

for angle in angles:

    angle_rad = np.deg2rad(angle)

    fiber = (
        f'[{np.cos(angle_rad):.6f}, '
        f'{np.sin(angle_rad):.6f}, 0.0]'
    )

    for s2 in s2_times:

        case_dir = f"Tests/FIM/S1S2/{angle}/{s2}/"

        s2 += S1_TIME

        solver_type = a3d.PropagationSolverType.FIM_EIKONAL

        # case_dir = f"Tests/HEAP/S1S2/{angle}/{s2}/"

        # solver_type = a3d.PropagationSolverType.LEGACY_HEAP

        metrics = run(
            case_dir,
            solver_type,
            fiber,
            s2
        )

        metrics["angle"] = angle
        metrics["S1_S2"] = s2 - S1_TIME

        results.append(metrics)

        # Salva resultados parciais a cada simulação
        df = pd.DataFrame(results)

        df.to_csv(
            "vulnerable_window_FIM_.csv",
            index=False
        )


# ============================================================
# 4. RESUMO DA JANELA DE VULNERABILIDADE
# ============================================================

df = pd.DataFrame(results)

df_espiral = df[
    df["classification"] == "Espiral"
]

print("\n======================================")
print("       JANELA DE VULNERABILIDADE")
print("======================================")

if not df_espiral.empty:

    s2_min = df_espiral["S2"].min()
    s2_max = df_espiral["S2"].max()

    print(f"S2 mínimo: {s2_min} ms")
    print(f"S2 máximo: {s2_max} ms")

    print(
        f"Janela de vulnerabilidade: "
        f"{s2_min} - {s2_max} ms"
    )

else:

    print("Nenhuma reentrada encontrada.")

print("\nResultados:")
print(df[
    ["S2", "S1_S2", "classification",
     "taxa_espiral", "taxa_bloqueio", "taxa_normal"]
])

df.to_csv(
    "vulnerable_window_FIM_.csv",
    index=False
)
