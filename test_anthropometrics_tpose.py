"""
test_anthropometrics_tpose.py
=============================
Construye una pose T 3D ideal usando solo las longitudes guardadas en
anthropometrics.json.

Convencion de coordenadas:
    X = largo/profundidad
    Z = ancho izquierda-derecha
    Y = alto

Uso:
    python test_anthropometrics_tpose.py
    python test_anthropometrics_tpose.py --anthro anthropometrics.json --show
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


NUM_JOINTS = 25


def length_or_default(lengths: dict[str, float], name: str, default: float) -> float:
    value = lengths.get(name, default)
    if value is None or not np.isfinite(value) or value <= 0:
        return default
    return float(value)


def build_tpose(anthro: dict) -> np.ndarray:
    """
    Devuelve pose (25, 3) en coordenadas mundo [X, Y, Z].

    La pose intenta respetar exactamente las longitudes principales:
    caderas, piernas, brazos, pies, hombros y laterales del torso.
    """
    lengths = anthro["bone_lengths"]
    pose = np.full((NUM_JOINTS, 3), np.nan, dtype=float)

    shoulder_w = length_or_default(lengths, "RShoulder-LShoulder", 0.35)
    hip_w = length_or_default(lengths, "RHip-LHip", 0.18)

    r_thigh = length_or_default(lengths, "RHip-RKnee", 0.40)
    l_thigh = length_or_default(lengths, "LHip-LKnee", r_thigh)
    r_shank = length_or_default(lengths, "RKnee-RAnkle", 0.40)
    l_shank = length_or_default(lengths, "LKnee-LAnkle", r_shank)

    r_torso = length_or_default(lengths, "RShoulder-RHip", 0.55)
    l_torso = length_or_default(lengths, "LHip-LShoulder", r_torso)
    torso_len = 0.5 * (r_torso + l_torso)

    # Z positivo = lado derecho del sujeto; Z negativo = lado izquierdo.
    r_hip_z = hip_w / 2.0
    l_hip_z = -hip_w / 2.0
    r_sh_z = shoulder_w / 2.0
    l_sh_z = -shoulder_w / 2.0

    r_ankle_y = 0.0
    l_ankle_y = 0.0
    r_knee_y = r_ankle_y + r_shank
    l_knee_y = l_ankle_y + l_shank
    r_hip_y = r_knee_y + r_thigh
    l_hip_y = l_knee_y + l_thigh
    hip_y = 0.5 * (r_hip_y + l_hip_y)

    # Altura de hombros calculada para que el lateral hombro-cadera cierre.
    torso_dz = abs(r_sh_z - r_hip_z)
    torso_dy = np.sqrt(max(torso_len**2 - torso_dz**2, 0.0))
    shoulder_y = hip_y + torso_dy

    pose[9] = [0.0, r_hip_y, r_hip_z]        # RHip
    pose[12] = [0.0, l_hip_y, l_hip_z]       # LHip
    pose[10] = [0.0, r_knee_y, r_hip_z]      # RKnee
    pose[13] = [0.0, l_knee_y, l_hip_z]      # LKnee
    pose[11] = [0.0, r_ankle_y, r_hip_z]     # RAnkle
    pose[14] = [0.0, l_ankle_y, l_hip_z]     # LAnkle
    pose[2] = [0.0, shoulder_y, r_sh_z]      # RShoulder
    pose[5] = [0.0, shoulder_y, l_sh_z]      # LShoulder

    # Brazos en T: se extienden en el eje Z.
    r_upper = length_or_default(lengths, "RShoulder-RElbow", 0.25)
    l_upper = length_or_default(lengths, "LShoulder-LElbow", r_upper)
    r_fore = length_or_default(lengths, "RElbow-RWrist", 0.25)
    l_fore = length_or_default(lengths, "LElbow-LWrist", r_fore)

    pose[3] = [0.0, shoulder_y, r_sh_z + r_upper]
    pose[4] = [0.0, shoulder_y, r_sh_z + r_upper + r_fore]
    pose[6] = [0.0, shoulder_y, l_sh_z - l_upper]
    pose[7] = [0.0, shoulder_y, l_sh_z - l_upper - l_fore]

    # Pies: dedo hacia X positivo, talon hacia X negativo.
    r_toe = length_or_default(lengths, "RAnkle-RBigToe", 0.18)
    l_toe = length_or_default(lengths, "LAnkle-LBigToe", r_toe)
    r_heel = length_or_default(lengths, "RAnkle-RHeel", 0.07)
    l_heel = length_or_default(lengths, "LAnkle-LHeel", r_heel)

    pose[22] = [r_toe, r_ankle_y, r_hip_z]
    pose[19] = [l_toe, l_ankle_y, l_hip_z]
    pose[24] = [-r_heel, r_ankle_y, r_hip_z]
    pose[21] = [-l_heel, l_ankle_y, l_hip_z]

    # Cabeza aproximada desde orejas y nariz. No hay cuello en las medidas.
    ear_w = length_or_default(lengths, "LEar-REar", 0.14)
    ear_nose_r = length_or_default(lengths, "REar-Nose", 0.15)
    ear_nose_l = length_or_default(lengths, "LEar-Nose", ear_nose_r)
    ear_nose = 0.5 * (ear_nose_r + ear_nose_l)
    nose_x = np.sqrt(max(ear_nose**2 - (ear_w / 2.0) ** 2, 0.0))
    ear_y = shoulder_y + 0.22

    pose[17] = [0.0, ear_y, ear_w / 2.0]     # REar
    pose[18] = [0.0, ear_y, -ear_w / 2.0]    # LEar
    pose[0] = [nose_x, ear_y, 0.0]           # Nose

    return pose


def display_xyz(points_xyz: np.ndarray) -> np.ndarray:
    """Convierte [X,Y,Z] a ejes de Matplotlib [X,Z,Y]."""
    out = points_xyz.copy()
    out[..., 1] = points_xyz[..., 2]
    out[..., 2] = points_xyz[..., 1]
    return out


def set_equal_axes(ax, pose: np.ndarray) -> None:
    pts = display_xyz(pose[np.all(np.isfinite(pose), axis=1)])
    center = np.mean(pts, axis=0)
    radius = max(np.ptp(pts, axis=0).max() / 2.0, 0.5)
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(max(0.0, center[2] - radius), center[2] + radius)
    ax.set_box_aspect((1, 1, 1))


def plot_tpose(
    anthro: dict,
    pose: np.ndarray,
    output: Path,
    show: bool,
    show_segment_labels: bool,
) -> None:
    joint_names = {int(k): v for k, v in anthro["joint_names"].items()}
    bones = [(int(a), int(b), str(name)) for a, b, name in anthro["bones"]]
    lengths = anthro["bone_lengths"]

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    pose_disp = display_xyz(pose)

    for ja, jb, name in bones:
        if not (np.all(np.isfinite(pose[ja])) and np.all(np.isfinite(pose[jb]))):
            continue
        registered = lengths.get(name, np.nan)
        measured = float(np.linalg.norm(pose[ja] - pose[jb]))
        err = abs(measured - registered) if np.isfinite(registered) else 0.0
        color = "#2ecc71" if err < 0.01 else "#e67e22"
        ax.plot(
            [pose_disp[ja, 0], pose_disp[jb, 0]],
            [pose_disp[ja, 1], pose_disp[jb, 1]],
            [pose_disp[ja, 2], pose_disp[jb, 2]],
            color=color,
            linewidth=2.5,
        )
        if show_segment_labels:
            mid = 0.5 * (pose_disp[ja] + pose_disp[jb])
            ax.text(
                mid[0],
                mid[1],
                mid[2],
                f"{measured * 100:.1f} cm",
                fontsize=8,
                color="#111111",
                ha="center",
                va="center",
                bbox={
                    "boxstyle": "round,pad=0.15",
                    "facecolor": "white",
                    "edgecolor": "#bbbbbb",
                    "alpha": 0.75,
                },
            )

    valid = np.all(np.isfinite(pose), axis=1)
    ax.scatter(
        pose_disp[valid, 0],
        pose_disp[valid, 1],
        pose_disp[valid, 2],
        color="#1f77b4",
        s=35,
        depthshade=True,
    )

    for jid in np.where(valid)[0]:
        x, z, y = pose_disp[jid]
        ax.text(x, z, y, f"{jid}:{joint_names.get(jid, jid)}", fontsize=8)

    set_equal_axes(ax, pose)
    ax.set_xlabel("X largo/profundidad (m)")
    ax.set_ylabel("Z ancho (m)")
    ax.set_zlabel("Y alto (m)")
    ax.set_title("Pose T reconstruida desde anthropometrics.json")
    ax.view_init(elev=15, azim=-65)

    fig.tight_layout()
    fig.savefig(output, dpi=160)
    print(f"[OK] Figura guardada en: {output}")
    if show:
        plt.show()
    plt.close(fig)


def print_length_report(anthro: dict, pose: np.ndarray) -> None:
    lengths = anthro["bone_lengths"]
    bones = [(int(a), int(b), str(name)) for a, b, name in anthro["bones"]]
    print("\nComparacion de longitudes:")
    print(f"{'hueso':28s} {'json_m':>9s} {'tpose_m':>9s} {'err_cm':>8s}")
    print("-" * 60)
    for ja, jb, name in bones:
        if name not in lengths:
            continue
        if not (np.all(np.isfinite(pose[ja])) and np.all(np.isfinite(pose[jb]))):
            continue
        registered = float(lengths[name])
        measured = float(np.linalg.norm(pose[ja] - pose[jb]))
        err_cm = abs(measured - registered) * 100.0
        print(f"{name:28s} {registered:9.4f} {measured:9.4f} {err_cm:8.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualiza una pose T 3D desde anthropometrics.json"
    )
    parser.add_argument("--anthro", default="anthropometrics.json")
    parser.add_argument("--output", default="test_anthropometrics_tpose.png")
    parser.add_argument("--show", action="store_true")
    parser.add_argument(
        "--no-segment-labels",
        action="store_true",
        help="No dibujar etiquetas de longitud sobre los huesos",
    )
    args = parser.parse_args()

    anthro_path = Path(args.anthro)
    output_path = Path(args.output)

    with anthro_path.open("r", encoding="utf-8") as f:
        anthro = json.load(f)

    pose = build_tpose(anthro)
    print_length_report(anthro, pose)
    plot_tpose(
        anthro,
        pose,
        output_path,
        args.show,
        show_segment_labels=not args.no_segment_labels,
    )


if __name__ == "__main__":
    main()
