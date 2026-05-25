"""
C01_anthropometrics.py
======================
Modulo de inicializacion antropometrica del sujeto.

Lee calibration.json (salida de C00), procesa N videos sincronizados
frame a frame con OpenPose BODY_25, y construye un SkeletonModel con:

    - Grafo de conectividad del esqueleto
    - Longitudes oseas calibradas (mediana sobre frames validos)
    - Pose base 3D inicial
    - Confianza de cada medida basada en error de reproyeccion

Triangulacion: Hartley-Sturm por par + fusion DLT (igual que test_basic_triangulation.py).
Se aplica correccion de distorsion antes de triangular.

Uso:
    python C01_anthropometrics.py --calib calibration.json --videos <dir> --output anthropometrics.json
"""

import os, sys, json, cv2, argparse
import numpy as np
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations

from C00_calibration import CameraRig


# ═══════════════════════════════════════════════════════════════════════════════
# Definicion del esqueleto BODY_25
# ═══════════════════════════════════════════════════════════════════════════════

NUM_JOINTS = 25

JOINT_NAMES = {
     0: "Nose",
     1: "Neck",
     2: "RShoulder",     3: "RElbow",      4: "RWrist",
     5: "LShoulder",     6: "LElbow",      7: "LWrist",
     8: "MidHip",
     9: "RHip",         10: "RKnee",      11: "RAnkle",
    12: "LHip",         13: "LKnee",      14: "LAnkle",
    15: "REye",         16: "LEye",
    17: "REar",         18: "LEar",
    19: "LBigToe",     20: "LSmallToe",   21: "LHeel",
    22: "RBigToe",     23: "RSmallToe",   24: "RHeel",
}

# Huesos: (joint_a, joint_b, nombre)
BONES = [
    # Cabeza
    (18,  0, "REar-Nose"),
    (17,  0, "LEar-Nose"),
    # LEar-REar se deriva de LEar-Nose y REar-Nose, no se mide directo.
    (17, 18, "LEar-REar"),

    # Torso
    ( 2,  5, "RShoulder-LShoulder"),
    ( 2,  9, "RShoulder-RHip"),
    ( 9, 12, "RHip-LHip"),
    (12,  5, "LHip-LShoulder"),

    # Brazo derecho
    ( 2,  3, "RShoulder-RElbow"),
    ( 3,  4, "RElbow-RWrist"),

    # Brazo izquierdo
    ( 5,  6, "LShoulder-LElbow"),
    ( 6,  7, "LElbow-LWrist"),

    # Pierna derecha
    ( 9, 10, "RHip-RKnee"),
    (10, 11, "RKnee-RAnkle"),
    (11, 22, "RAnkle-RBigToe"),
    (11, 24, "RAnkle-RHeel"),

    # Pierna izquierda
    (12, 13, "LHip-LKnee"),
    (13, 14, "LKnee-LAnkle"),
    (14, 19, "LAnkle-LBigToe"),
    (14, 21, "LAnkle-LHeel"),
]

DERIVED_BONES = {"LEar-REar"}

# Pares simetricos: (nombre_R, nombre_L).
# Solo se usan si se activa explicitamente --apply-bilateral-symmetry.
SYMMETRIC_PAIRS = [
    ("RShoulder-RElbow",  "LShoulder-LElbow"),
    ("RElbow-RWrist",     "LElbow-LWrist"),
    ("RHip-RKnee",        "LHip-LKnee"),
    ("RKnee-RAnkle",      "LKnee-LAnkle"),
    ("RAnkle-RBigToe",    "LAnkle-LBigToe"),
    ("RAnkle-RHeel",      "LAnkle-LHeel"),
    ("RShoulder-RHip",    "LHip-LShoulder"),   # torso lateral
    ("REar-Nose",         "LEar-Nose"),
]


def apply_symmetry(bone_lengths, bone_conf, bone_reproj):
    """
    Promedia pares simetricos ponderando por confianza.

    Para cada par (nombre_R, nombre_L) en SYMMETRIC_PAIRS:
      - Si ambos existen: longitud = promedio ponderado por confianza
      - Si solo uno existe: el otro hereda su valor
    Actualiza bone_lengths, bone_conf y bone_reproj in-place y retorna
    un log de los cambios aplicados.
    """
    log = []
    for name_r, name_l in SYMMETRIC_PAIRS:
        has_r = name_r in bone_lengths
        has_l = name_l in bone_lengths

        if not has_r and not has_l:
            continue

        if has_r and has_l:
            w_r = bone_conf[name_r]
            w_l = bone_conf[name_l]
            total_w = w_r + w_l
            if total_w < 1e-9:
                continue
            merged = (bone_lengths[name_r] * w_r + bone_lengths[name_l] * w_l) / total_w
            merged_err = (bone_reproj[name_r] * w_r + bone_reproj[name_l] * w_l) / total_w
            merged_conf = (w_r + w_l) / 2.0

            log.append(
                f"  {name_r:<28s} {bone_lengths[name_r]:.4f} m  "
                f"{name_l:<28s} {bone_lengths[name_l]:.4f} m  "
                f"-> {merged:.4f} m"
            )

            for name in (name_r, name_l):
                bone_lengths[name] = merged
                bone_conf[name]    = merged_conf
                bone_reproj[name]  = merged_err

        elif has_r and not has_l:
            bone_lengths[name_l] = bone_lengths[name_r]
            bone_conf[name_l]    = bone_conf[name_r]
            bone_reproj[name_l]  = bone_reproj[name_r]
            log.append(f"  {name_r} -> {name_l} (heredado, {name_l} no medido)")

        else:  # has_l and not has_r
            bone_lengths[name_r] = bone_lengths[name_l]
            bone_conf[name_r]    = bone_conf[name_l]
            bone_reproj[name_r]  = bone_reproj[name_l]
            log.append(f"  {name_l} -> {name_r} (heredado, {name_r} no medido)")

    return log


def build_neighbor_map():
    neighbors = defaultdict(list)
    for ja, jb, _ in BONES:
        if jb not in neighbors[ja]:
            neighbors[ja].append(jb)
        if ja not in neighbors[jb]:
            neighbors[jb].append(ja)
    return dict(neighbors)


def bone_key(ja, jb):
    a, b = min(ja, jb), max(ja, jb)
    for ba, bb, name in BONES:
        if (min(ba, bb), max(ba, bb)) == (a, b):
            return name
    return f"J{a}-J{b}"


# ═══════════════════════════════════════════════════════════════════════════════
# SkeletonModel
# ═══════════════════════════════════════════════════════════════════════════════
@dataclass
class SkeletonModel:
    joint_names:      dict
    bones:            list
    neighbors:        dict
    bone_lengths:     dict   # name -> metros
    bone_confidence:  dict   # name -> ratio [0, 1]
    bone_reproj_error: dict  # name -> pixels promedio
    base_pose:        np.ndarray   # (25, 3)
    pose_confidence:  float
    n_valid_frames:   int
    start_frame:      int = 0
    frames_processed: int = 0
    last_frame_processed: int | None = None

    def get_bone_length(self, ja, jb):
        return self.bone_lengths.get(bone_key(ja, jb))

    def get_anchors_for(self, joint_id):
        return self.neighbors.get(joint_id, [])

    def to_dict(self):
        return {
            "n_valid_frames":    self.n_valid_frames,
            "start_frame":       self.start_frame,
            "frames_processed":  self.frames_processed,
            "last_frame_processed": self.last_frame_processed,
            "pose_confidence":   self.pose_confidence,
            "joint_names":       {str(k): v for k, v in self.joint_names.items()},
            "bones":             [[ja, jb, name] for ja, jb, name in self.bones],
            "neighbors":         {str(k): v for k, v in self.neighbors.items()},
            "bone_lengths":      self.bone_lengths,
            "bone_confidence":   self.bone_confidence,
            "bone_reproj_error": self.bone_reproj_error,
            "base_pose":         self.base_pose.tolist(),
        }

    def save_json(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @staticmethod
    def load_json(path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return SkeletonModel(
            joint_names       = {int(k): v for k, v in d["joint_names"].items()},
            bones             = [(b[0], b[1], b[2]) for b in d["bones"]],
            neighbors         = {int(k): v for k, v in d["neighbors"].items()},
            bone_lengths      = d["bone_lengths"],
            bone_confidence   = d["bone_confidence"],
            bone_reproj_error = d.get("bone_reproj_error", {}),
            base_pose         = np.array(d["base_pose"]),
            pose_confidence   = d["pose_confidence"],
            n_valid_frames    = d["n_valid_frames"],
            start_frame       = d.get("start_frame", 0),
            frames_processed  = d.get("frames_processed", 0),
            last_frame_processed = d.get("last_frame_processed"),
        )


# ═══════════════════════════════════════════════════════════════════════════════
# OpenPose wrapper
# ═══════════════════════════════════════════════════════════════════════════════
def build_openpose_wrapper(model_folder):
    sys.path.append(r"C:\openpose\build\python")
    os.add_dll_directory(r"C:\openpose\build\bin")
    os.add_dll_directory(r"C:\openpose\build\x64\Release")
    os.add_dll_directory(r"C:\openpose\3rdparty\windows\opencv\x64\vc15\bin")
    os.add_dll_directory(r"C:\openpose\3rdparty\windows\caffe\bin")
    os.add_dll_directory(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin")
    from openpose import pyopenpose as op

    params = {
        "model_folder":   model_folder,
        "model_pose":     "BODY_25",
        "net_resolution": "-1x256",
        "hand":           False,
        "face":           False,
        "render_pose":    0,
        "display":        0,
    }
    wrapper = op.WrapperPython()
    wrapper.configure(params)
    wrapper.start()
    return wrapper


def detect_pose(wrapper, frame):
    """Detecta la persona principal. Retorna (25, 3) o None."""
    from openpose import pyopenpose as op

    datum = op.Datum()
    datum.cvInputData = frame
    wrapper.emplaceAndPop(op.VectorDatum([datum]))

    if datum.poseKeypoints is None or len(datum.poseKeypoints) == 0:
        return None

    best = max(
        range(len(datum.poseKeypoints)),
        key=lambda i: np.mean(datum.poseKeypoints[i, :, 2]),
    )
    return datum.poseKeypoints[best]


# ═══════════════════════════════════════════════════════════════════════════════
# Geometria: las mismas funciones probadas en test_basic_triangulation.py
# ═══════════════════════════════════════════════════════════════════════════════
def skew(vec3):
    x, y, z = vec3.ravel()
    return np.array([
        [ 0.0, -z,   y],
        [ z,   0.0, -x],
        [-y,   x,   0.0],
    ], dtype=np.float64)


def camera_center_from_P(P):
    _, _, vt = np.linalg.svd(P)
    C = vt[-1]
    if abs(C[3]) < 1e-12:
        raise ValueError("Centro de camara no finito.")
    return C / C[3]


def fundamental_from_projections(P1, P2):
    P1 = np.asarray(P1, dtype=np.float64)
    P2 = np.asarray(P2, dtype=np.float64)
    C1 = camera_center_from_P(P1)
    e2 = P2 @ C1
    F = skew(e2[:3]) @ P2 @ np.linalg.pinv(P1)
    U, S, Vt = np.linalg.svd(F)
    S[-1] = 0.0
    F = U @ np.diag(S) @ Vt
    nrm = np.linalg.norm(F)
    if nrm > 0:
        F = F / nrm
    return F


def correct_matches_hartley_sturm(points1, points2, F):
    if len(points1) == 0:
        return points1.copy(), points2.copy()
    pts1 = np.ascontiguousarray(points1, dtype=np.float64).reshape(1, -1, 2)
    pts2 = np.ascontiguousarray(points2, dtype=np.float64).reshape(1, -1, 2)
    new1, new2 = cv2.correctMatches(F.astype(np.float64), pts1, pts2)
    return new1.reshape(-1, 2), new2.reshape(-1, 2)


def triangulate_dlt(observations):
    """
    DLT lineal a partir de lista de tuplas (P_i, uv_i).
    P_i: (3,4), uv_i: (2,). Retorna (3,) o array de NaN si falla.
    """
    rows = []
    for P, uv in observations:
        u, v = float(uv[0]), float(uv[1])
        rows.append(u * P[2, :] - P[0, :])
        rows.append(v * P[2, :] - P[1, :])
    A = np.array(rows, dtype=np.float64)
    _, _, Vt = np.linalg.svd(A)
    X4 = Vt[-1]
    if abs(X4[3]) < 1e-12:
        return np.full(3, np.nan)
    return X4[:3] / X4[3]


def triangulate_joint_hs_dlt(joint_id, keypoints_list, Ps, cam_objects, conf_thresh):
    """
    Triangula UN joint usando Hartley-Sturm por par + fusion DLT.
    Igual logica que triangulate_multiview_hs_dlt de test_basic_triangulation.py
    pero para un solo joint.

    Args:
        joint_id       : indice del joint a triangular
        keypoints_list : lista de arrays (25, 3), uno por camara activa
        Ps             : lista de matrices (3, 4), una por camara activa
        cam_objects    : lista de objetos camara con undistort_point()
        conf_thresh    : umbral de confianza minimo

    Returns:
        X      : (3,) punto 3D, o array NaN si no fue posible
        n_cams : numero de camaras que contribuyeron
    """
    n_cams = len(keypoints_list)

    # Camaras con confianza suficiente para este joint
    valid_idx = [
        c for c in range(n_cams)
        if float(keypoints_list[c][joint_id, 2]) >= conf_thresh
    ]

    if len(valid_idx) < 2:
        return np.full(3, np.nan), 0

    # Corregir distorsion
    uvs_undist = {}
    for c in valid_idx:
        uv_dist = keypoints_list[c][joint_id, :2]
        uvs_undist[c] = np.asarray(
            cam_objects[c].undistort_point(uv_dist), dtype=np.float64
        ).reshape(2)

    # Hartley-Sturm por cada par, acumular correcciones
    corrected_sum   = {c: np.zeros(2, dtype=np.float64) for c in valid_idx}
    corrected_count = {c: 0 for c in valid_idx}

    for ci, ck in combinations(valid_idx, 2):
        F_ik = fundamental_from_projections(Ps[ci], Ps[ck])
        p_ci = uvs_undist[ci].reshape(1, 2)
        p_ck = uvs_undist[ck].reshape(1, 2)
        corr_ci, corr_ck = correct_matches_hartley_sturm(p_ci, p_ck, F_ik)
        corrected_sum[ci]   += corr_ci.reshape(2)
        corrected_sum[ck]   += corr_ck.reshape(2)
        corrected_count[ci] += 1
        corrected_count[ck] += 1

    # Promedio de correcciones -> observaciones DLT
    observations = [
        (Ps[c], corrected_sum[c] / corrected_count[c])
        for c in valid_idx
    ]

    X = triangulate_dlt(observations)

    if not np.isfinite(X).all():
        return np.full(3, np.nan), 0

    # Cheirality
    Xh = np.append(X, 1.0)
    if not all((Ps[c] @ Xh)[2] > 0 for c in valid_idx):
        return np.full(3, np.nan), 0

    return X, len(valid_idx)


def compute_reprojection_error(point_3d, joint_id, keypoints_list, Ps, cam_objects, conf_thresh):
    """
    Error de reproyeccion promedio (en pixeles) para un joint ya triangulado.
    Compara la proyeccion del punto 3D con la observacion original (con distorsion).
    """
    errors = []
    n_cams = len(keypoints_list)
    Xh = np.append(point_3d, 1.0)

    for c in range(n_cams):
        if float(keypoints_list[c][joint_id, 2]) < conf_thresh:
            continue
        uv_obs = keypoints_list[c][joint_id, :2]
        # Proyectar con la camara (incluye distorsion si cam.project la aplica)
        cam = cam_objects[c]
        if hasattr(cam, 'project'):
            uv_proj = np.asarray(cam.project(point_3d), dtype=np.float64).reshape(2)
        else:
            # Proyeccion lineal con P como fallback
            uvw = Ps[c] @ Xh
            uv_proj = uvw[:2] / uvw[2]
        errors.append(np.linalg.norm(uv_proj - uv_obs))

    return float(np.mean(errors)) if errors else np.inf


class AnthropometricsViewer:
    """Visualizacion Matplotlib opcional para depurar mediciones 2D/3D."""

    def __init__(self, cam_ids):
        import matplotlib.pyplot as plt

        self.plt = plt
        self.cam_ids = list(cam_ids)
        self.closed = False
        n_cams = max(1, len(self.cam_ids))
        self.fig = plt.figure(figsize=(16, max(7.5, 3.3 * n_cams)))
        grid = self.fig.add_gridspec(
            nrows=n_cams,
            ncols=2,
            width_ratios=[1.0, 1.35],
            wspace=0.08,
            hspace=0.16,
        )
        self.video_axes = []
        for row in range(n_cams):
            ax = self.fig.add_subplot(grid[row, 0])
            ax.axis("off")
            self.video_axes.append(ax)
        self.ax3d = self.fig.add_subplot(grid[:, 1], projection="3d")
        self.fig.canvas.mpl_connect("close_event", self._on_close)
        plt.ion()
        plt.show(block=False)

    def _on_close(self, _event):
        self.closed = True

    @staticmethod
    def _draw_keypoints(frame, keypoints, conf_thresh):
        img = frame.copy()
        if keypoints is not None:
            for jid in {j for ja, jb, _ in BONES for j in (ja, jb)}:
                if jid < keypoints.shape[0] and keypoints[jid, 2] >= conf_thresh:
                    u, v = int(keypoints[jid, 0]), int(keypoints[jid, 1])
                    cv2.circle(img, (u, v), 4, (0, 255, 0), -1)
                    cv2.putText(
                        img,
                        str(jid),
                        (u + 5, v - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )
            for ja, jb, _ in BONES:
                if ja < keypoints.shape[0] and jb < keypoints.shape[0]:
                    if keypoints[ja, 2] >= conf_thresh and keypoints[jb, 2] >= conf_thresh:
                        cv2.line(
                            img,
                            (int(keypoints[ja, 0]), int(keypoints[ja, 1])),
                            (int(keypoints[jb, 0]), int(keypoints[jb, 1])),
                            (0, 180, 0),
                            2,
                        )
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def update(
        self,
        frame_idx,
        frames_raw,
        keypoints_by_cam,
        pose3d,
        measured_bones,
        conf_thresh,
        frames_with_valid_bones,
        total_measurements,
        missing_bones,
        pause_s,
    ):
        if self.closed or not self.plt.fignum_exists(self.fig.number):
            self.closed = True
            return

        for ax, cam_id in zip(self.video_axes, self.cam_ids):
            ax.clear()
            ax.axis("off")
            if cam_id not in frames_raw:
                continue
            img = self._draw_keypoints(
                frames_raw[cam_id],
                keypoints_by_cam.get(cam_id),
                conf_thresh,
            )
            ax.imshow(img)
            ax.set_title(f"Cam {cam_id} | frame {frame_idx}", fontsize=10)
            ax.axis("off")

        self.ax3d.clear()
        valid = np.all(np.isfinite(pose3d), axis=1)
        if np.any(valid):
            self.ax3d.scatter(
                pose3d[valid, 0],
                pose3d[valid, 1],
                pose3d[valid, 2],
                color="#2ecc71",
                marker="o",
                s=35,
                label="joints triangulados",
            )
            for jid in np.where(valid)[0]:
                self.ax3d.text(
                    pose3d[jid, 0],
                    pose3d[jid, 1],
                    pose3d[jid, 2],
                    str(jid),
                    fontsize=7,
                    color="#111111",
                )
            pts = pose3d[valid]
            center = np.nanmean(pts, axis=0)
            radius = max(float(np.nanmax(np.ptp(pts, axis=0))) * 0.60, 0.60)
            self.ax3d.set_xlim(center[0] - radius, center[0] + radius)
            self.ax3d.set_ylim(center[1] - radius, center[1] + radius)
            self.ax3d.set_zlim(center[2] - radius, center[2] + radius)
            self.ax3d.set_box_aspect((1, 1, 1))

        for ja, jb, name, length, err in measured_bones:
            if not (valid[ja] and valid[jb]):
                continue
            color = "#3498db" if err <= 5.0 else "#e67e22"
            self.ax3d.plot(
                [pose3d[ja, 0], pose3d[jb, 0]],
                [pose3d[ja, 1], pose3d[jb, 1]],
                [pose3d[ja, 2], pose3d[jb, 2]],
                color=color,
                linewidth=2.2,
                alpha=0.9,
            )
            mid = 0.5 * (pose3d[ja] + pose3d[jb])
            self.ax3d.text(
                mid[0],
                mid[1],
                mid[2],
                f"{name} {length*100:.1f}cm",
                fontsize=7,
                color=color,
            )

        self.ax3d.set_xlabel("X (m)")
        self.ax3d.set_ylabel("Y (m)")
        self.ax3d.set_zlabel("Z (m)")
        missing_preview = ", ".join(missing_bones[:4])
        if len(missing_bones) > 4:
            missing_preview += ", ..."
        if not missing_preview:
            missing_preview = "ninguno"
        self.ax3d.set_title(
            f"Anthropometrics DLT | frame {frame_idx} | "
            f"huesos={len(measured_bones)} | valid={frames_with_valid_bones} | "
            f"med={total_measurements} | faltan={len(missing_bones)}: {missing_preview}"
        )
        if measured_bones:
            self.ax3d.legend(loc="upper right", fontsize=8)

        self.fig.canvas.draw_idle()
        self.plt.pause(max(float(pause_s), 0.001))


# ═══════════════════════════════════════════════════════════════════════════════
# Pipeline de calibracion antropometrica
# ═══════════════════════════════════════════════════════════════════════════════
def calibrate_anthropometrics(
    rig,
    video_paths,
    openpose_folder,
    cam_frame_offsets = None,
    conf_thresh      = 0.85,
    min_cameras      = 2,
    max_reproj_error = 5.0,
    max_bone_length  = 1.5,
    max_valid_frames = 100,
    start_frame      = 0,
    apply_bilateral_symmetry = False,
    require_all_bones = False,
    show = False,
    show_every = 1,
    show_pause = 0.001,
):
    """
    Procesa videos sincronizados para extraer longitudes oseas.

    Para CADA hueso en CADA frame:
      1. Triangula ambos extremos con Hartley-Sturm + DLT (con undistort)
      2. Valida con error de reproyeccion y cheirality
      3. Si valido, guarda la longitud

    Al finalizar calcula la mediana de las longitudes por hueso.

    Args:
        rig              : CameraRig con camaras calibradas
        video_paths      : {cam_id: ruta_video}
        openpose_folder  : ruta a la carpeta models de OpenPose
        cam_frame_offsets: {cam_id: offset_frames}; lee frame_idx + offset
        conf_thresh      : umbral de confianza OpenPose
        min_cameras      : minimo de camaras con confianza suficiente para triangular
        max_reproj_error : error de reproyeccion maximo permitido (pixels)
        max_bone_length  : longitud maxima valida de un hueso (metros)
        max_valid_frames : detener al acumular N frames con al menos 1 hueso valido
        start_frame      : frame inicial 0-based en todos los videos
        apply_bilateral_symmetry: si True, promedia/copia pares R-L
        require_all_bones: si True, no detener por max_valid_frames hasta medir
                           al menos una muestra de cada hueso en BONES
        show             : si True, muestra frames 2D y triangulacion 3D
        show_every       : redibuja cada N frames procesados
        show_pause       : pausa Matplotlib por redibujo, en segundos

    Returns:
        SkeletonModel calibrado
    """
    start_frame = int(start_frame)
    if start_frame < 0:
        raise ValueError("start_frame debe ser >= 0")

    cam_ids_ordered = sorted(video_paths.keys())
    cam_frame_offsets = cam_frame_offsets or {}
    offsets = {cam_id: int(cam_frame_offsets.get(cam_id, 0)) for cam_id in cam_ids_ordered}
    cam_objects     = [rig[c] for c in cam_ids_ordered]
    Ps              = [np.asarray(rig[c].P, dtype=np.float64) for c in cam_ids_ordered]

    # Abrir videos
    caps = {cam_id: cv2.VideoCapture(path) for cam_id, path in video_paths.items()}
    for cam_id, cap in caps.items():
        if not cap.isOpened():
            raise RuntimeError(f"No se pudo abrir el video de camara {cam_id}")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        offset = offsets.get(cam_id, 0)
        first_read_frame = start_frame + offset
        if first_read_frame < 0:
            raise ValueError(
                f"start_frame={start_frame} + offset={offset} da frame negativo "
                f"para camara {cam_id}."
            )
        if total_frames > 0 and first_read_frame >= total_frames:
            raise ValueError(
                f"start_frame={start_frame} + offset={offset} esta fuera del video "
                f"de camara {cam_id} ({total_frames} frames)."
            )
        if first_read_frame > 0:
            ok_seek = cap.set(cv2.CAP_PROP_POS_FRAMES, first_read_frame)
            actual = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            if not ok_seek:
                print(
                    f"Advertencia: no pude posicionar cam {cam_id} en frame {first_read_frame}; "
                    f"OpenCV reporta {actual}."
                )
        if offset:
            print(f"  cam {cam_id}: offset {offset:+d} frames")

    print("Iniciando OpenPose...")
    wrapper = build_openpose_wrapper(openpose_folder)

    bone_samples = defaultdict(list)   # name -> [longitudes]
    bone_errors  = defaultdict(list)   # name -> [errores reproyeccion]
    required_bone_names = {name for _, _, name in BONES if name not in DERIVED_BONES}

    frames_with_valid_bones = 0
    frame_idx = start_frame
    frames_processed = 0
    last_frame_idx = start_frame - 1
    viewer = AnthropometricsViewer(cam_ids_ordered) if show else None
    show_every = max(1, int(show_every))

    print("Procesando frames...")
    print(f"  conf_thresh={conf_thresh} | max_reproj_error={max_reproj_error} px | "
          f"max_bone_length={max_bone_length} m\n")
    if start_frame > 0:
        print(f"  Inicio: frame {start_frame} (indice 0-based)\n")

    while True:
        current_frame_idx = frame_idx

        # Leer frame sincronizado de cada camara
        frames_raw = {}
        for cam_id in cam_ids_ordered:
            read_idx = int(current_frame_idx + offsets.get(cam_id, 0))
            caps[cam_id].set(cv2.CAP_PROP_POS_FRAMES, read_idx)
            ok, frame = caps[cam_id].read()
            if not ok:
                frames_raw = {}
                break
            frames_raw[cam_id] = frame

        if not frames_raw:
            break

        frames_processed += 1
        last_frame_idx = current_frame_idx
        frame_idx += 1

        # Inferencia OpenPose — se procesa cada camara; las que fallen se omiten
        kp_list_active   = []   # keypoints (25,3) de las camaras que detectaron
        Ps_active        = []   # matrices P correspondientes
        cams_active      = []   # objetos camara correspondientes
        cam_ids_active   = []   # ids de camara para log
        keypoints_by_cam = {}

        for i, cam_id in enumerate(cam_ids_ordered):
            kp = detect_pose(wrapper, frames_raw[cam_id])
            keypoints_by_cam[cam_id] = kp
            if kp is not None:
                kp_list_active.append(kp)
                Ps_active.append(Ps[i])
                cams_active.append(cam_objects[i])
                cam_ids_active.append(cam_id)

        if len(kp_list_active) < min_cameras:
            if viewer is not None and frames_processed % show_every == 0:
                viewer.update(
                    current_frame_idx,
                    frames_raw,
                    keypoints_by_cam,
                    np.full((NUM_JOINTS, 3), np.nan),
                    [],
                    conf_thresh,
                    frames_with_valid_bones,
                    sum(len(v) for v in bone_samples.values()),
                    sorted(required_bone_names - set(bone_samples.keys())),
                    show_pause,
                )
                if viewer.closed:
                    break
            continue

        # Procesar cada hueso
        frame_bone_count = 0
        pose3d_frame = np.full((NUM_JOINTS, 3), np.nan)
        measured_bones = []

        for ja, jb, name in BONES:
            if name in DERIVED_BONES:
                continue
            # Triangular extremo A
            X_a, n_a = triangulate_joint_hs_dlt(
                ja, kp_list_active, Ps_active, cams_active, conf_thresh
            )
            if not np.isfinite(X_a).all():
                continue

            # Triangular extremo B
            X_b, n_b = triangulate_joint_hs_dlt(
                jb, kp_list_active, Ps_active, cams_active, conf_thresh
            )
            if not np.isfinite(X_b).all():
                continue

            # Ambos extremos necesitan al menos min_cameras camaras
            if n_a < min_cameras or n_b < min_cameras:
                continue

            # Error de reproyeccion de cada extremo
            err_a = compute_reprojection_error(
                X_a, ja, kp_list_active, Ps_active, cams_active, conf_thresh
            )
            err_b = compute_reprojection_error(
                X_b, jb, kp_list_active, Ps_active, cams_active, conf_thresh
            )
            avg_err = (err_a + err_b) / 2.0

            if avg_err > max_reproj_error:
                continue

            # Longitud del hueso
            length = float(np.linalg.norm(X_b - X_a))

            if length <= 0.0 or length > max_bone_length:
                continue

            bone_samples[name].append(length)
            bone_errors[name].append(avg_err)
            frame_bone_count += 1
            pose3d_frame[ja] = X_a
            pose3d_frame[jb] = X_b
            measured_bones.append((ja, jb, name, length, avg_err))

        if frame_bone_count > 0:
            frames_with_valid_bones += 1

        total = sum(len(v) for v in bone_samples.values())
        missing_bones = sorted(required_bone_names - set(bone_samples.keys()))
        if require_all_bones:
            missing_names = ", ".join(missing_bones[:3])
            if len(missing_bones) > 3:
                missing_names += ", ..."
            missing_txt = f" | faltan {len(missing_bones):2d}: {missing_names or 'ninguno'}"
        else:
            missing_txt = ""
        print(
            f"  Frame {current_frame_idx:4d} | huesos: {frame_bone_count:2d} | "
            f"frames validos: {frames_with_valid_bones:3d} | "
            f"mediciones: {total:4d}{missing_txt}",
            end="\r", flush=True
        )

        if viewer is not None and frames_processed % show_every == 0:
            viewer.update(
                current_frame_idx,
                frames_raw,
                keypoints_by_cam,
                pose3d_frame,
                measured_bones,
                conf_thresh,
                frames_with_valid_bones,
                total,
                missing_bones,
                show_pause,
            )
            if viewer.closed:
                print("\n\nVisualizacion cerrada por el usuario.")
                break

        if frames_with_valid_bones >= max_valid_frames:
            if not require_all_bones:
                print(f"\n\nAlcanzado limite de {max_valid_frames} frames validos.")
                break
            if not missing_bones:
                print(
                    f"\n\nAlcanzado limite de {max_valid_frames} frames validos "
                    "y los 19 huesos tienen al menos una muestra."
                )
                break

    for cap in caps.values():
        cap.release()

    if not bone_samples:
        raise RuntimeError(
            "No se pudo medir ningun hueso.\n"
            "Prueba con:\n"
            "  - Bajar conf_thresh (ej: 0.7)\n"
            "  - Subir max_reproj_error (ej: 8.0)\n"
            "  - Verificar que los videos muestran al sujeto claramente"
        )

    print(f"\n\nFrames procesados: {frames_processed}")
    if frames_processed > 0:
        print(f"Rango procesado: frame {start_frame} a {last_frame_idx} (0-based)")
    print(f"Frames con al menos 1 hueso valido: {frames_with_valid_bones}")
    missing_bones = sorted(required_bone_names - set(bone_samples.keys()))
    if missing_bones:
        msg = "Huesos sin ninguna medicion valida: " + ", ".join(missing_bones)
        if require_all_bones:
            raise RuntimeError(
                msg
                + "\nSe pidio --require-all-bones, pero se acabaron los videos "
                "antes de medir los 19 huesos."
            )
        print("Advertencia:", msg)

    # Consolidar con mediana
    bone_lengths = {name: float(np.median(vals)) for name, vals in bone_samples.items()}
    bone_conf    = {name: len(vals) / frames_with_valid_bones for name, vals in bone_samples.items()}
    bone_reproj  = {name: float(np.mean(errs)) for name, errs in bone_errors.items()}

    if "LEar-REar" not in bone_lengths:
        left_nose = bone_lengths.get("LEar-Nose")
        right_nose = bone_lengths.get("REar-Nose")
        if left_nose is not None and right_nose is not None:
            # Aproximacion conservadora: la distancia oreja-oreja se deriva de
            # las dos ramas nariz-oreja y no de una triangulacion directa ruidosa.
            bone_lengths["LEar-REar"] = float(left_nose + right_nose)
            bone_conf["LEar-REar"] = min(
                float(bone_conf.get("LEar-Nose", 0.0)),
                float(bone_conf.get("REar-Nose", 0.0)),
            )
            bone_reproj["LEar-REar"] = float(np.mean([
                bone_reproj.get("LEar-Nose", np.nan),
                bone_reproj.get("REar-Nose", np.nan),
            ]))
            print(
                "\nLEar-REar derivado de LEar-Nose + REar-Nose: "
                f"{bone_lengths['LEar-REar']:.4f} m"
            )

    # Por defecto se conservan medidas laterales independientes. La simetria
    # bilateral puede activarse para comparar o para datasets con mediciones
    # muy incompletas, pero no debe imponerse si queremos estudiar asimetrias.
    if apply_bilateral_symmetry:
        print("\nAplicando simetria bilateral...")
        sym_log = apply_symmetry(bone_lengths, bone_conf, bone_reproj)
        for line in sym_log:
            print(line)
    else:
        print("\nSimetria bilateral: desactivada; se conservan medidas R/L independientes.")

    base_pose = np.full((NUM_JOINTS, 3), np.nan)

    model = SkeletonModel(
        joint_names      = JOINT_NAMES,
        bones            = BONES,
        neighbors        = build_neighbor_map(),
        bone_lengths     = bone_lengths,
        bone_confidence  = bone_conf,
        bone_reproj_error = bone_reproj,
        base_pose        = base_pose,
        pose_confidence  = 0.0,
        n_valid_frames   = frames_with_valid_bones,
        start_frame      = start_frame,
        frames_processed = frames_processed,
        last_frame_processed = None if frames_processed == 0 else last_frame_idx,
    )

    # Resumen
    print(f"\n{'='*80}")
    print("LONGITUDES OSEAS CALIBRADAS")
    print(f"{'='*80}")
    print(f"{'Hueso':<30s} {'Longitud':>10s} {'Confianza':>12s} {'Error reproj':>14s}")
    print(f"{'-'*80}")
    for name in sorted(bone_lengths.keys()):
        length = bone_lengths[name]
        conf   = bone_conf[name]
        err    = bone_reproj[name]
        flag   = "  <-- revisar" if length > 1.0 else ""
        print(f"  {name:<28s} {length:>8.4f} m  {conf:>9.1%}  {err:>10.2f} px{flag}")
    print(f"{'='*80}")
    print(f"Huesos medidos: {len(bone_lengths)}")
    print(f"Confianza promedio:          {np.mean(list(bone_conf.values())):.1%}")
    print(f"Error reproyeccion promedio: {np.mean(list(bone_reproj.values())):.2f} px")
    print(f"{'='*80}\n")

    return model


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    script_dir = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(
        description="Calibracion antropometrica — Hartley-Sturm + DLT"
    )
    parser.add_argument("--calib", type=Path, default=script_dir / "calibration.json")
    parser.add_argument("--videos", type=Path, default=script_dir / "videos",
                        help="Directorio con videos sincronizados; se usa si no pasas --cams")
    parser.add_argument("--cams", type=Path, nargs="+", default=None,
                        help="Videos especificos a usar, en el mismo orden que --cam-ids")
    parser.add_argument("--cam-ids", type=int, nargs="+", default=None,
                        help="IDs de camara correspondientes a --cams")
    parser.add_argument("--cam-frame-offsets", type=int, nargs="+", default=None,
                        help="Offset por video, en frames: lee cam_i en frame_idx + offset_i")
    parser.add_argument("--output", type=Path, default=script_dir / "anthropometrics.json")
    parser.add_argument("--openpose", type=Path, default=Path(r"C:\openpose\models"))
    parser.add_argument("--max-frames", type=int, default=150,
                        help="Maximo de frames validos a acumular")
    parser.add_argument("--require-all-bones", action="store_true",
                        help="No detenerse por --max-frames hasta medir los 19 huesos; falla si el video termina antes")
    parser.add_argument("--show", action="store_true",
                        help="Muestra frames con OpenPose y triangulacion 3D durante la calibracion")
    parser.add_argument("--show-every", type=int, default=1,
                        help="Redibuja la visualizacion cada N frames procesados")
    parser.add_argument("--show-pause", type=float, default=0.001,
                        help="Pausa Matplotlib por redibujo, en segundos")
    parser.add_argument("--start-frame", type=int, default=0,
                        help="Frame inicial 0-based para comenzar el analisis en todos los videos")
    parser.add_argument("--conf-thresh", type=float, default=0.80,
                        help="Umbral de confianza OpenPose")
    parser.add_argument("--max-reproj-error", type=float, default=5.0,
                        help="Error de reproyeccion maximo en pixels")
    parser.add_argument("--max-bone-length", type=float, default=1.5,
                        help="Longitud maxima valida de un hueso en metros")
    parser.add_argument("--apply-bilateral-symmetry", action="store_true",
                        help="Promedia/copia pares R-L. Por defecto se conservan asimetrias.")
    args = parser.parse_args()

    rig = CameraRig.load_json(args.calib)
    print(f"Calibracion: {len(rig)} camaras — IDs: {rig.ids}")

    video_paths = {}
    if args.cams is not None:
        if args.cam_ids is None:
            raise ValueError("Si usas --cams tambien debes pasar --cam-ids.")
        if len(args.cams) != len(args.cam_ids):
            raise ValueError("--cams y --cam-ids deben tener el mismo numero de elementos.")
        for cam_id, path in zip(args.cam_ids, args.cams):
            if cam_id not in rig.ids:
                raise ValueError(f"Camara {cam_id} no existe en calibration.json. Disponibles: {rig.ids}")
            if not path.exists():
                raise FileNotFoundError(f"No existe el video para cam {cam_id}: {path}")
            video_paths[int(cam_id)] = str(path)
            print(f"  cam {cam_id} -> {path.name}")
    else:
        video_dir = args.videos
        if not video_dir.exists():
            raise FileNotFoundError(f"No existe el directorio de videos: {video_dir}")

        for cam_id in rig.ids:
            # Los videos usan numeracion 1-based (cam1, cam2, ...)
            # mientras que los IDs del JSON son 0-based (0, 1, 2, ...)
            n1 = cam_id + 1   # numero en el nombre del archivo
            patterns = [
                f"*_cam{n1}.mp4",    # TC_S1_walking1_cam1.mp4  <-- formato actual
                f"*_cam{n1}.MP4",
                f"*cam{n1}.mp4",
                f"cam{n1}.mp4",
                f"*_cam{cam_id}.mp4",  # fallback: mismo numero que el ID
                f"cam{cam_id}.mp4",
            ]
            found = None
            for pat in patterns:
                candidates = sorted(video_dir.glob(pat))
                if candidates:
                    found = candidates[0]
                    break
            if found is not None:
                video_paths[cam_id] = str(found)
                print(f"  cam {cam_id} -> {found.name}")
            else:
                print(f"  cam {cam_id} -> NO encontrado")

    if args.cam_frame_offsets is None:
        cam_frame_offsets = {cam_id: 0 for cam_id in sorted(video_paths)}
    else:
        if len(args.cam_frame_offsets) != len(video_paths):
            raise ValueError("--cam-frame-offsets debe tener un valor por cada video usado.")
        ordered_ids = list(args.cam_ids) if args.cams is not None else sorted(video_paths)
        cam_frame_offsets = {
            int(cam_id): int(offset)
            for cam_id, offset in zip(ordered_ids, args.cam_frame_offsets)
        }
    if any(cam_frame_offsets.values()):
        print("Offsets:")
        for cam_id in sorted(cam_frame_offsets):
            print(f"  cam {cam_id}: {cam_frame_offsets[cam_id]:+d}")

    if len(video_paths) < 2:
        raise RuntimeError(
            f"Solo se encontraron {len(video_paths)} videos en {video_dir}. "
            "Revisa el directorio y los nombres de archivo."
        )

    model = calibrate_anthropometrics(
        rig              = rig,
        video_paths      = video_paths,
        openpose_folder  = str(args.openpose),
        cam_frame_offsets = cam_frame_offsets,
        conf_thresh      = args.conf_thresh,
        max_reproj_error = args.max_reproj_error,
        max_bone_length  = args.max_bone_length,
        max_valid_frames = args.max_frames,
        start_frame      = args.start_frame,
        apply_bilateral_symmetry = args.apply_bilateral_symmetry,
        require_all_bones = args.require_all_bones,
        show             = args.show,
        show_every       = args.show_every,
        show_pause       = args.show_pause,
    )

    model.save_json(args.output)
    print(f"Guardado: {args.output}")


if __name__ == "__main__":
    main()
    
