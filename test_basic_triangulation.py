import sys
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
from itertools import combinations


# ═══════════════════════════════════════════════════════════════════════════════
# Configuración de OpenPose
# ═══════════════════════════════════════════════════════════════════════════════
def init_openpose(model_folder: str, model_pose: str = "BODY_25"):
    """Inicializa OpenPose."""
    sys.path.append(r"C:\openpose\build\python")
    os.add_dll_directory(r"C:\openpose\build\bin")
    os.add_dll_directory(r"C:\openpose\build\x64\Release")
    os.add_dll_directory(r"C:\openpose\3rdparty\windows\opencv\x64\vc15\bin")
    os.add_dll_directory(r"C:\openpose\3rdparty\windows\caffe\bin")
    os.add_dll_directory(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin")

    from openpose import pyopenpose as op

    params = {
        "model_folder": model_folder,
        "model_pose": model_pose,
        "net_resolution": "-1x368",
        "hand": False,
        "face": False,
        "render_pose": 0,
        "display": 0,
    }

    wrapper = op.WrapperPython()
    wrapper.configure(params)
    wrapper.start()
    return wrapper


def detect_pose(wrapper, frame: np.ndarray):
    """Detecta pose con OpenPose. Retorna (keypoints, rendered) o None."""
    from openpose import pyopenpose as op

    datum = op.Datum()
    datum.cvInputData = frame
    wrapper.emplaceAndPop(op.VectorDatum([datum]))

    if datum.poseKeypoints is None or len(datum.poseKeypoints) == 0:
        return None

    best_idx = max(
        range(len(datum.poseKeypoints)),
        key=lambda i: np.mean(datum.poseKeypoints[i, :, 2]),
    )
    return datum.poseKeypoints[best_idx], datum.cvOutputData


# ═══════════════════════════════════════════════════════════════════════════════
# Utilidades geométricas
# ═══════════════════════════════════════════════════════════════════════════════
def skew(vec3: np.ndarray) -> np.ndarray:
    """Matriz antisimétrica [v]_x para un vector 3D."""
    x, y, z = vec3.ravel()
    return np.array([
        [0.0, -z,  y],
        [z,  0.0, -x],
        [-y, x,  0.0],
    ], dtype=np.float64)


def camera_center_from_P(P: np.ndarray) -> np.ndarray:
    """Obtiene el centro de cámara C tal que P @ C = 0."""
    _, _, vt = np.linalg.svd(P)
    C = vt[-1]
    if abs(C[3]) < 1e-12:
        raise ValueError("No se pudo obtener un centro de camara finito desde P.")
    return C / C[3]


def fundamental_from_projections(P1: np.ndarray, P2: np.ndarray) -> np.ndarray:
    """
    Calcula F a partir de dos matrices de proyeccion:
        F = [e2]_x P2 P1^+
    donde e2 = P2 C1 y C1 es el centro de la camara 1.
    """
    P1 = np.asarray(P1, dtype=np.float64)
    P2 = np.asarray(P2, dtype=np.float64)

    C1 = camera_center_from_P(P1)
    e2 = P2 @ C1
    F = skew(e2[:3]) @ P2 @ np.linalg.pinv(P1)

    # Forzar rango 2 por estabilidad numerica
    U, S, Vt = np.linalg.svd(F)
    S[-1] = 0.0
    F = U @ np.diag(S) @ Vt

    nrm = np.linalg.norm(F)
    if nrm > 0:
        F = F / nrm
    return F


# ═══════════════════════════════════════════════════════════════════════════════
# Hartley-Sturm practico en OpenCV
# ═══════════════════════════════════════════════════════════════════════════════
def correct_matches_hartley_sturm(points1: np.ndarray,
                                  points2: np.ndarray,
                                  F: np.ndarray):
    """
    Corrige correspondencias con cv2.correctMatches() (Optimal Triangulation Method).

    Args:
        points1: (N, 2)
        points2: (N, 2)
        F:       (3, 3)

    Returns:
        new_points1: (N, 2)
        new_points2: (N, 2)
    """
    if len(points1) == 0:
        return points1.copy(), points2.copy()

    pts1 = np.ascontiguousarray(points1, dtype=np.float64).reshape(1, -1, 2)
    pts2 = np.ascontiguousarray(points2, dtype=np.float64).reshape(1, -1, 2)

    new1, new2 = cv2.correctMatches(F.astype(np.float64), pts1, pts2)
    return new1.reshape(-1, 2), new2.reshape(-1, 2)


def triangulate_points_hartley_sturm(points1: np.ndarray,
                                     points2: np.ndarray,
                                     P1: np.ndarray,
                                     P2: np.ndarray,
                                     enforce_cheirality: bool = True):
    """
    Flujo Hartley-Sturm con OpenCV para un par de camaras:
      1) Calcula F desde P1, P2
      2) Corrige correspondencias con correctMatches()
      3) Triangula con triangulatePoints() sobre puntos corregidos

    Returns:
        X:          (N, 3) puntos 3D
        corr1:      (N, 2) puntos corregidos cam1
        corr2:      (N, 2) puntos corregidos cam2
        valid_mask: (N,)   True si paso cheirality
        F:          (3, 3) matriz fundamental
    """
    P1 = np.asarray(P1, dtype=np.float64)
    P2 = np.asarray(P2, dtype=np.float64)
    points1 = np.asarray(points1, dtype=np.float64)
    points2 = np.asarray(points2, dtype=np.float64)

    if points1.shape != points2.shape or points1.ndim != 2 or points1.shape[1] != 2:
        raise ValueError("points1 y points2 deben tener forma (N, 2) y coincidir.")

    if len(points1) == 0:
        return (
            np.empty((0, 3), dtype=np.float64),
            points1.copy(),
            points2.copy(),
            np.empty((0,), dtype=bool),
            fundamental_from_projections(P1, P2),
        )

    F = fundamental_from_projections(P1, P2)
    corr1, corr2 = correct_matches_hartley_sturm(points1, points2, F)

    pts1_2xN = corr1.T.astype(np.float64)
    pts2_2xN = corr2.T.astype(np.float64)

    X4 = cv2.triangulatePoints(P1, P2, pts1_2xN, pts2_2xN)
    X = (X4[:3, :] / X4[3, :]).T

    valid_mask = np.ones(len(X), dtype=bool)
    if enforce_cheirality:
        Xh = np.vstack([X.T, np.ones((1, len(X)), dtype=np.float64)])
        z1 = (P1 @ Xh)[2, :]
        z2 = (P2 @ Xh)[2, :]
        valid_mask = (z1 > 0) & (z2 > 0) & np.isfinite(X).all(axis=1)

    return X, corr1, corr2, valid_mask, F


def epipolar_error(F: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    """Error epipolar absoluto |x2^T F x1| para un par de puntos 2D."""
    x1 = np.array([p1[0], p1[1], 1.0], dtype=np.float64)
    x2 = np.array([p2[0], p2[1], 1.0], dtype=np.float64)
    return float(abs(x2.T @ F @ x1))


# ═══════════════════════════════════════════════════════════════════════════════
# Triangulacion multivista: Hartley-Sturm por par + fusion DLT
# ═══════════════════════════════════════════════════════════════════════════════
def triangulate_dlt(observations):
    """
    Triangulacion DLT lineal a partir de N observaciones 2D.

    Args:
        observations: lista de tuplas (P_i, uv_i) donde
                      P_i  es (3, 4) y uv_i es (2,).

    Returns:
        X: (3,) punto 3D en coordenadas metricas.
    """
    rows = []
    for P, uv in observations:
        u, v = uv[0], uv[1]
        rows.append(u * P[2, :] - P[0, :])
        rows.append(v * P[2, :] - P[1, :])

    A = np.array(rows, dtype=np.float64)
    _, _, Vt = np.linalg.svd(A)
    X4 = Vt[-1]
    if abs(X4[3]) < 1e-12:
        return np.full(3, np.nan)
    return X4[:3] / X4[3]


def triangulate_multiview_hs_dlt(keypoints_per_cam, Ps, cam_objects,
                                  active_joint_ids, conf_thresh=0.8,
                                  enforce_cheirality=True):
    """
    Triangulacion multivista: Hartley-Sturm por par + fusion DLT.

    Para cada joint j:
      1. Selecciona camaras con conf >= conf_thresh.
      2. Por cada par de camaras aplica Hartley-Sturm para obtener puntos corregidos.
      3. Promedia las correcciones recibidas por cada camara.
      4. Fusiona todas las observaciones corregidas con DLT.
      5. Verifica cheirality en todas las camaras participantes.

    Args:
        keypoints_per_cam : lista de arrays (N_joints, 3)
        Ps                : lista de matrices de proyeccion (3, 4)
        cam_objects       : objetos camara con metodo undistort_point()
        active_joint_ids  : joints a reconstruir
        conf_thresh       : umbral de confianza minimo
        enforce_cheirality: descartar puntos con z <= 0

    Returns:
        pose_3d : np.ndarray (N_joints_total, 3) — NaN donde no se pudo reconstruir
        info    : dict con estado de triangulacion por joint
    """
    n_joints_total = keypoints_per_cam[0].shape[0]
    n_cams = len(keypoints_per_cam)
    pose_3d = np.full((n_joints_total, 3), np.nan, dtype=np.float64)
    info = {}

    for j in active_joint_ids:

        # 1. Camaras con confianza suficiente
        valid_cams = [
            c for c in range(n_cams)
            if float(keypoints_per_cam[c][j, 2]) >= conf_thresh
        ]

        if len(valid_cams) < 2:
            info[j] = {"status": "insufficient_views", "n_cams": len(valid_cams)}
            continue

        # Puntos sin distorsion
        uvs_undist = {}
        for c in valid_cams:
            uv_dist = keypoints_per_cam[c][j, :2]
            uvs_undist[c] = np.asarray(
                cam_objects[c].undistort_point(uv_dist), dtype=np.float64
            ).reshape(2)

        # 2 & 3. Hartley-Sturm por cada par, acumular correcciones
        corrected_sum = {c: np.zeros(2, dtype=np.float64) for c in valid_cams}
        corrected_count = {c: 0 for c in valid_cams}

        for ci, ck in combinations(valid_cams, 2):
            F_ik = fundamental_from_projections(Ps[ci], Ps[ck])
            p_ci = uvs_undist[ci].reshape(1, 2)
            p_ck = uvs_undist[ck].reshape(1, 2)
            corr_ci, corr_ck = correct_matches_hartley_sturm(p_ci, p_ck, F_ik)
            corrected_sum[ci] += corr_ci.reshape(2)
            corrected_sum[ck] += corr_ck.reshape(2)
            corrected_count[ci] += 1
            corrected_count[ck] += 1

        # 4. Promedio de correcciones -> observaciones para DLT
        observations = []
        for c in valid_cams:
            uv_corr = corrected_sum[c] / corrected_count[c]
            observations.append((Ps[c], uv_corr))

        X = triangulate_dlt(observations)

        if not np.isfinite(X).all():
            info[j] = {"status": "dlt_failed", "n_cams": len(valid_cams)}
            continue

        # 5. Cheirality
        if enforce_cheirality:
            Xh = np.append(X, 1.0)
            ok = all((Ps[c] @ Xh)[2] > 0 for c in valid_cams)
            if not ok:
                info[j] = {"status": "cheirality_failed", "n_cams": len(valid_cams)}
                continue

        pose_3d[j] = X
        info[j] = {"status": "ok", "n_cams": len(valid_cams)}

    return pose_3d, info


# ═══════════════════════════════════════════════════════════════════════════════
# Esqueleto BODY_25/COCO
# ═══════════════════════════════════════════════════════════════════════════════

POSE_SCHEMAS = {
    "BODY_25": {
        "n_joints": 25,
        "joint_names": {
             0: "Nose", 1: "Neck",
             2: "RShoulder", 3: "RElbow", 4: "RWrist",
             5: "LShoulder", 6: "LElbow", 7: "LWrist",
             8: "MidHip",
             9: "RHip", 10: "RKnee", 11: "RAnkle",
            12: "LHip", 13: "LKnee", 14: "LAnkle",
            15: "REye", 16: "LEye",
            17: "REar", 18: "LEar",
            19: "LBigToe", 20: "LSmallToe", 21: "LHeel",
            22: "RBigToe", 23: "RSmallToe", 24: "RHeel",
        },
        "skeleton_lines": [
            (0, 1), (0, 15), (0, 16), (15, 17), (16, 18),
            (1, 2), (1, 5), (1, 8),
            (2, 3), (3, 4),
            (5, 6), (6, 7),
            (8, 9), (8, 12), (9, 12),
            (9, 10), (10, 11), (11, 24), (11, 22),
            (12, 13), (13, 14), (14, 21), (14, 19),
        ],
        "active_lines": [
            (5, 2), (2, 9), (9, 12), (12, 5),       # torso
            (2, 3), (3, 4),                           # brazo derecho
            (5, 6), (6, 7),                           # brazo izquierdo
            (9, 10), (10, 11), (11, 22), (11, 24),   # pierna derecha
            (12, 13), (13, 14), (14, 19), (14, 21),  # pierna izquierda
            (18, 0),(17,0), (17,18)                 # cabeza (Nose-Eyes-Ears)
        ],
        "main_bones": [
            (1, 2, "Neck-RShoulder"),
            (1, 5, "Neck-LShoulder"),
            (2, 3, "RShoulder-RElbow"),
            (3, 4, "RElbow-RWrist"),
            (5, 6, "LShoulder-LElbow"),
            (6, 7, "LElbow-LWrist"),
            (9, 10, "RHip-RKnee"),
            (10, 11, "RKnee-RAnkle"),
            (12, 13, "LHip-LKnee"),
            (13, 14, "LKnee-LAnkle"),
            (18, 0, "REar-Nose"),
            (17, 0, "LEar-Nose"),
            (17, 18, "LEar-REar"),
        ],
    },

    "COCO": {
        "n_joints": 18,
        "joint_names": {
            0: "Nose", 1: "Neck",
            2: "RShoulder", 3: "RElbow", 4: "RWrist",
            5: "LShoulder", 6: "LElbow", 7: "LWrist",
            8: "RHip", 9: "RKnee", 10: "RAnkle",
            11: "LHip", 12: "LKnee", 13: "LAnkle",
            14: "REye", 15: "LEye",
            16: "REar", 17: "LEar",
        },
        "skeleton_lines": [
            (0, 1), (0, 14), (0, 15), (14, 16), (15, 17),
            (1, 2), (2, 3), (3, 4),
            (1, 5), (5, 6), (6, 7),
            (1, 8), (8, 9), (9, 10),
            (1, 11), (11, 12), (12, 13),
        ],
        "active_lines": [
            (1, 2), (1, 5),                          # hombros
            (2, 3), (3, 4),                          # brazo derecho
            (5, 6), (6, 7),                          # brazo izquierdo
            (8, 9), (9, 10),                         # pierna derecha
            (11, 12), (12, 13),                      # pierna izquierda
            (1, 8), (1, 11),                         # torso
        ],
        "main_bones": [
            (1, 2, "Neck-RShoulder"),
            (1, 5, "Neck-LShoulder"),
            (2, 3, "RShoulder-RElbow"),
            (3, 4, "RElbow-RWrist"),
            (5, 6, "LShoulder-LElbow"),
            (6, 7, "LElbow-LWrist"),
            (8, 9, "RHip-RKnee"),
            (9, 10, "RKnee-RAnkle"),
            (11, 12, "LHip-LKnee"),
            (12, 13, "LKnee-LAnkle"),
        ],
    },
}


# ═══════════════════════════════════════════════════════════════════════════════
# Visualizacion
# ═══════════════════════════════════════════════════════════════════════════════
def plot_skeleton_3d(pose_3d: np.ndarray, skeleton_lines, title: str = "Esqueleto 3D"):
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    valid = ~np.isnan(pose_3d[:, 0])

    for j in range(pose_3d.shape[0]):
        if valid[j]:
            x, y, z = pose_3d[j]
            ax.scatter(x, y, z, c='red', s=60, depthshade=True)
            ax.text(x, y, z, f" {j}", fontsize=8)

    for ja, jb in skeleton_lines:
        if ja < pose_3d.shape[0] and jb < pose_3d.shape[0] and valid[ja] and valid[jb]:
            xs = [pose_3d[ja, 0], pose_3d[jb, 0]]
            ys = [pose_3d[ja, 1], pose_3d[jb, 1]]
            zs = [pose_3d[ja, 2], pose_3d[jb, 2]]
            ax.plot(xs, ys, zs, 'b-', linewidth=2)

    valid_pts = pose_3d[valid]
    if len(valid_pts) > 0:
        center = valid_pts.mean(axis=0)
        max_range = np.ptp(valid_pts, axis=0).max() / 2.0
        max_range = max(max_range, 0.5)
        ax.set_xlim(center[0] - max_range, center[0] + max_range)
        ax.set_ylim(center[1] - max_range, center[1] + max_range)
        ax.set_zlim(center[2] - max_range, center[2] + max_range)

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title(title)
    ax.view_init(elev=90, azim=-90)
    n_valid = valid.sum()
    print(f"\n  Joints reconstruidos: {n_valid}/{pose_3d.shape[0]}")

    return fig, ax


def show_detections_2d(frames, keypoints, cam_ids, skeleton_lines, conf_thresh=0.8):
    """
    Muestra las detecciones 2D de N camaras en una grilla automatica.

    Args:
        frames        : lista de N imagenes BGR
        keypoints     : lista de N arrays (N_joints, 3)
        cam_ids       : lista de N identificadores de camara
        skeleton_lines: lista de pares (ja, jb)
        conf_thresh   : umbral de confianza
    """
    n = len(frames)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    axes = np.array(axes).flatten()

    active_joint_ids = sorted({j for a, b in skeleton_lines for j in (a, b)})

    for ax, frame, kp, cam_id in zip(axes, frames, keypoints, cam_ids):
        img = frame.copy()

        for j in active_joint_ids:
            if j < kp.shape[0] and kp[j, 2] > conf_thresh:
                u, v = int(kp[j, 0]), int(kp[j, 1])
                cv2.circle(img, (u, v), 5, (0, 255, 0), -1)
                cv2.putText(img, str(j), (u + 5, v - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        for ja, jb in skeleton_lines:
            if ja < kp.shape[0] and jb < kp.shape[0]:
                if kp[ja, 2] > conf_thresh and kp[jb, 2] > conf_thresh:
                    pt1 = (int(kp[ja, 0]), int(kp[ja, 1]))
                    pt2 = (int(kp[jb, 0]), int(kp[jb, 1]))
                    cv2.line(img, pt1, pt2, (0, 200, 0), 2)

        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"Camara {cam_id} — joints activos")
        ax.axis('off')

    for ax in axes[n:]:
        ax.set_visible(False)

    fig.tight_layout()
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Triangulacion multivista N camaras — Hartley-Sturm por par + DLT"
    )
    parser.add_argument("--calib", type=Path, required=True,
                        help="calibration.json")
    parser.add_argument("--cams", type=Path, nargs="+", required=True,
                        help="Videos de cada camara, en el mismo orden que --cam-ids")
    parser.add_argument("--cam-ids", type=int, nargs="+", required=True,
                        help="IDs de las camaras en calibration.json (mismo orden que --cams)")
    parser.add_argument("--frame", type=int, default=50,
                        help="Frame a analizar")
    parser.add_argument("--openpose", type=Path, default=Path(r"C:\openpose\models"))
    parser.add_argument("--conf-thresh", type=float, default=0.8,
                        help="Umbral de confianza minimo por joint")
    parser.add_argument("--pose-model", type=str, default="BODY_25",
                        choices=["BODY_25", "COCO"],
                        help="Modelo de pose de OpenPose")
    args = parser.parse_args()

    # Validacion de argumentos
    if len(args.cams) != len(args.cam_ids):
        print("ERROR: --cams y --cam-ids deben tener el mismo numero de elementos.")
        return

    if len(args.cams) < 2:
        print("ERROR: Se necesitan al menos 2 camaras.")
        return

    schema           = POSE_SCHEMAS[args.pose_model]
    joint_names      = schema["joint_names"]
    active_lines     = schema["active_lines"]
    main_bones       = schema["main_bones"]
    n_joints         = schema["n_joints"]
    active_joint_ids = sorted({j for a, b in active_lines for j in (a, b)})
    n_cams           = len(args.cams)

    print("=" * 80)
    print(f"TRIANGULACION MULTIVISTA ({n_cams} CAMARAS) — HARTLEY-STURM + DLT")
    print("=" * 80)

    # ── 1. Calibracion ────────────────────────────────────────────────────────
    print(f"\n1. Cargando calibracion: {args.calib}")
    from C00_calibration import CameraRig

    rig = CameraRig.load_json(args.calib)

    cam_objects = []
    Ps = []
    for cam_id in args.cam_ids:
        if cam_id not in rig.ids:
            print(f"ERROR: Camara {cam_id} no existe en calibration.json")
            print(f"Camaras disponibles: {rig.ids}")
            return
        cam = rig[cam_id]
        cam_objects.append(cam)
        Ps.append(np.asarray(cam.P, dtype=np.float64))
        print(f"   Camara {cam_id}: P shape = {Ps[-1].shape} | dist = {cam.dist}")

    # ── 2. Lectura de frames ──────────────────────────────────────────────────
    print(f"\n2. Leyendo frame {args.frame} de {n_cams} videos...")
    frames = []
    for video_path, cam_id in zip(args.cams, args.cam_ids):
        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            print(f"ERROR: No se pudo leer frame {args.frame} de {video_path}")
            return
        frames.append(frame)
        print(f"   Camara {cam_id}: {frame.shape}")

    # ── 3. Deteccion de pose ──────────────────────────────────────────────────
    print(f"\n3. Ejecutando OpenPose en {n_cams} frames...")
    wrapper = init_openpose(str(args.openpose), args.pose_model)

    keypoints_per_cam = []   # None donde no hubo deteccion
    active_cam_indices = []  # indices de las camaras que si detectaron

    for i, (frame, cam_id) in enumerate(zip(frames, args.cam_ids)):
        print(f"   Detectando en camara {cam_id}...")
        result = detect_pose(wrapper, frame)

        if result is None:
            print(f"   Camara {cam_id}: sin deteccion, se omite.")
            keypoints_per_cam.append(None)
            continue

        kp, _ = result

        if kp.shape[0] != n_joints:
            print(f"   Camara {cam_id}: devolvio {kp.shape[0]} joints "
                  f"(esperado {n_joints}), se omite.")
            keypoints_per_cam.append(None)
            continue

        n_valid = (kp[:, 2] > args.conf_thresh).sum()
        print(f"   Camara {cam_id}: {n_valid}/{n_joints} joints con conf > {args.conf_thresh}")
        keypoints_per_cam.append(kp)
        active_cam_indices.append(i)

    if len(active_cam_indices) < 2:
        print(f"\nERROR: Solo {len(active_cam_indices)} camara(s) con deteccion valida. "
              f"Se necesitan al menos 2 para triangular.")
        return

    # Filtrar a las camaras activas
    active_cam_ids     = [args.cam_ids[i]  for i in active_cam_indices]
    active_frames      = [frames[i]        for i in active_cam_indices]
    active_Ps          = [Ps[i]            for i in active_cam_indices]
    active_cam_objects = [cam_objects[i]   for i in active_cam_indices]
    active_kps         = [keypoints_per_cam[i] for i in active_cam_indices]

    n_skipped = n_cams - len(active_cam_indices)
    if n_skipped:
        print(f"\n   {n_skipped} camara(s) omitida(s). "
              f"Continuando con {len(active_cam_indices)}/{n_cams} camaras.")

    # ── 4. Triangulacion multivista ───────────────────────────────────────────
    print(f"\n4. Triangulando joints (Hartley-Sturm por par + DLT)...")
    pose_3d, tri_info = triangulate_multiview_hs_dlt(
        keypoints_per_cam=active_kps,
        Ps=active_Ps,
        cam_objects=active_cam_objects,
        active_joint_ids=active_joint_ids,
        conf_thresh=args.conf_thresh,
    )

    n_triangulated = (~np.isnan(pose_3d[:, 0])).sum()
    print(f"   Joints reconstruidos: {n_triangulated}/{n_joints}")

    for j in active_joint_ids:
        st = tri_info.get(j, {})
        status = st.get("status", "not_attempted")
        n_v = st.get("n_cams", 0)
        name = joint_names.get(j, str(j))
        marker = "+" if status == "ok" else "-"
        print(f"   [{marker}] Joint {j:2d} ({name:<12s}): {status} [{n_v} camaras]")

    # ── 5. Longitudes de huesos ───────────────────────────────────────────────
    print(f"\n5. Longitudes de huesos principales:")
    for ja, jb, name in main_bones:
        if not np.isnan(pose_3d[ja, 0]) and not np.isnan(pose_3d[jb, 0]):
            length = np.linalg.norm(pose_3d[jb] - pose_3d[ja])
            flag = "  <-- revisar" if length > 1.0 else ""
            print(f"   {name:<24s}  {length:.4f} m{flag}")
        else:
            print(f"   {name:<24s}  --- no disponible ---")

    # ── 6. Visualizaciones ────────────────────────────────────────────────────
    print(f"\n6. Generando visualizaciones...")
    show_detections_2d(
        frames=active_frames,
        keypoints=active_kps,
        cam_ids=active_cam_ids,
        skeleton_lines=active_lines,
        conf_thresh=args.conf_thresh,
    )

    plot_skeleton_3d(
        pose_3d,
        skeleton_lines=active_lines,
        title=f"{args.pose_model} — {len(active_cam_indices)} camaras — Frame {args.frame}",
    )

    print("\n" + "=" * 80)
    print("Cerrando las ventanas terminara el script")
    print("=" * 80 + "\n")

    plt.show()


if __name__ == "__main__":
    main()
