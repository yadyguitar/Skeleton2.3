"""
C02b_debug_kalman_real_matplotlib.py
====================================

Debugger interactivo para probar Kalman con videos reales usando SOLO Matplotlib
para la visualización. OpenCV se usa únicamente para leer frames y dibujar keypoints,
pero NO se usa cv2.imshow() ni cv2.waitKey().

Pipeline:
    videos sincronizados
        -> OpenPose BODY_25
        -> triangulación parcial HS + DLT
        -> Kalman predict/update
        -> visualización frame por frame en Matplotlib

Uso ejemplo:
    python C02b_debug_kalman_real_matplotlib.py ^
        --calib calibration.json ^
        --anthro anthropometrics.json ^
        --cams TC_S1_walking1_cam1.mp4 TC_S1_walking1_cam2.mp4 TC_S1_walking1_cam3.mp4 ^
        --cam-ids 0 1 2 ^
        --openpose C:\openpose\models ^
        --start-frame 0 ^
        --conf-thresh 0.8 ^
        --fps 30

Controles dentro de la ventana Matplotlib:
    n / space / enter -> siguiente frame
    a                 -> avanzar 10 frames
    d                 -> avanzar 100 frames
    r                 -> reiniciar Kalman en el frame actual
    q / escape        -> salir

Nota:
    No hay retroceso porque Kalman depende del historial. Si retrocedes sin recalcular
    desde el inicio, verías un estado temporal falso.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

from C00_calibration import CameraRig

from C01_anthropometrics import (
    build_openpose_wrapper,
    detect_pose,
    triangulate_joint_hs_dlt,
    compute_reprojection_error,
    BONES,
    NUM_JOINTS,
)

from C02_kalman_init import load_kalman_rig_from_files


# ============================================================
# Joints activos de tu modelo antropométrico
# ============================================================

ACTIVE_JOINTS = sorted({
    j for ja, jb, _ in BONES
    for j in (ja, jb)
})

ACTIVE_LINES = [(ja, jb) for ja, jb, _ in BONES]


# ============================================================
# Utilidades generales
# ============================================================

def empty_pose3d():
    return np.full((NUM_JOINTS, 3), np.nan, dtype=np.float64)


def safe_nanmax(values, default=-1):
    values = np.asarray(values)
    if values.size == 0:
        return default
    if not np.isfinite(values).any():
        return default
    return np.nanmax(values)


def read_synced_frames(caps, frame_idx):
    """Lee el mismo frame_idx de todos los videos."""
    frames = []

    for cap in caps:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, frame = cap.read()

        if not ok:
            return None

        frames.append(frame)

    return frames


def draw_keypoints_on_frame(frame, keypoints, conf_thresh=0.8):
    """
    Dibuja keypoints BODY_25 activos sobre un frame BGR.
    Devuelve imagen RGB lista para Matplotlib.
    """
    img = frame.copy()

    if keypoints is not None:
        for j in ACTIVE_JOINTS:
            if j < keypoints.shape[0] and keypoints[j, 2] >= conf_thresh:
                u, v = int(keypoints[j, 0]), int(keypoints[j, 1])
                cv2.circle(img, (u, v), 4, (0, 255, 0), -1)
                cv2.putText(
                    img,
                    str(j),
                    (u + 5, v - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )

        for ja, jb in ACTIVE_LINES:
            if ja < keypoints.shape[0] and jb < keypoints.shape[0]:
                if keypoints[ja, 2] >= conf_thresh and keypoints[jb, 2] >= conf_thresh:
                    p1 = (int(keypoints[ja, 0]), int(keypoints[ja, 1]))
                    p2 = (int(keypoints[jb, 0]), int(keypoints[jb, 1]))
                    cv2.line(img, p1, p2, (0, 180, 0), 2)

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def triangulate_current_frame(
    keypoints_per_cam,
    Ps,
    cam_objects,
    conf_thresh=0.8,
    max_reproj_error=None,
):
    """
    Triangula todos los joints activos usando triangulate_joint_hs_dlt() de C01.

    Args:
        keypoints_per_cam : lista de arrays (25,3), solo cámaras con detección válida
        Ps                : lista de matrices P correspondientes
        cam_objects       : lista de cámaras correspondientes
        conf_thresh       : umbral OpenPose
        max_reproj_error  : si no es None, descarta observaciones con error mayor

    Returns:
        pose3d      : (25,3), NaN donde no hubo triangulación válida
        mask        : (25,), True donde hay observación 3D válida
        tri_info    : dict por joint
        reproj_info : dict por joint
    """
    pose3d = empty_pose3d()
    mask = np.zeros(NUM_JOINTS, dtype=bool)
    tri_info = {}
    reproj_info = {}

    for j in ACTIVE_JOINTS:
        X, n_cams = triangulate_joint_hs_dlt(
            joint_id=j,
            keypoints_list=keypoints_per_cam,
            Ps=Ps,
            cam_objects=cam_objects,
            conf_thresh=conf_thresh,
        )

        if not np.isfinite(X).all():
            tri_info[j] = {
                "status": "failed",
                "n_cams": int(n_cams),
            }
            continue

        reproj_error = compute_reprojection_error(
            point_3d=X,
            joint_id=j,
            keypoints_list=keypoints_per_cam,
            Ps=Ps,
            cam_objects=cam_objects,
            conf_thresh=conf_thresh,
        )

        if max_reproj_error is not None and reproj_error > max_reproj_error:
            tri_info[j] = {
                "status": "reproj_too_high",
                "n_cams": int(n_cams),
                "reproj_error": float(reproj_error),
            }
            continue

        pose3d[j] = X
        mask[j] = True

        tri_info[j] = {
            "status": "ok",
            "n_cams": int(n_cams),
            "reproj_error": float(reproj_error),
        }
        reproj_info[j] = float(reproj_error)

    return pose3d, mask, tri_info, reproj_info


# ============================================================
# Visualizador Matplotlib completo
# ============================================================

class MatplotlibKalmanDebugger:
    def __init__(self, n_cams):
        self.n_cams = n_cams
        self.last_key = None
        self.closed = False

        # Distribución: arriba videos, abajo 3D + texto.
        self.video_cols = min(3, n_cams)
        self.video_rows = int(np.ceil(n_cams / self.video_cols))

        fig_height = 4.2 * self.video_rows + 6.0
        self.fig = plt.figure(figsize=(16, fig_height))

        outer = self.fig.add_gridspec(
            nrows=2,
            ncols=1,
            height_ratios=[self.video_rows, 1.45],
            hspace=0.25,
        )

        video_grid = outer[0].subgridspec(
            self.video_rows,
            self.video_cols,
            wspace=0.03,
            hspace=0.12,
        )

        self.video_axes = []
        for i in range(self.video_rows * self.video_cols):
            ax = self.fig.add_subplot(video_grid[i // self.video_cols, i % self.video_cols])
            ax.axis("off")
            self.video_axes.append(ax)

        bottom_grid = outer[1].subgridspec(
            nrows=1,
            ncols=2,
            width_ratios=[1.35, 0.65],
            wspace=0.08,
        )

        self.ax3d = self.fig.add_subplot(bottom_grid[0, 0], projection="3d")
        self.ax_text = self.fig.add_subplot(bottom_grid[0, 1])
        self.ax_text.axis("off")

        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("close_event", self.on_close)

        plt.ion()
        plt.show(block=False)

    def on_key(self, event):
        self.last_key = event.key

    def on_close(self, event):
        self.closed = True

    def consume_key(self):
        key = self.last_key
        self.last_key = None
        return key

    def wait_for_key(self):
        """
        Espera una tecla dentro de Matplotlib sin usar cv2.waitKey().
        """
        self.last_key = None

        while self.last_key is None and not self.closed and plt.fignum_exists(self.fig.number):
            plt.pause(0.05)

        return self.consume_key()

    def draw_pose(self, pose, label, marker="o", alpha=1.0, linewidth=1.5):
        if pose is None:
            return

        valid = np.isfinite(pose[:, 0])
        if not np.any(valid):
            return

        xs = pose[valid, 0]
        ys = pose[valid, 1]
        zs = pose[valid, 2]

        self.ax3d.scatter(xs, ys, zs, marker=marker, alpha=alpha, label=label)

        for j in ACTIVE_JOINTS:
            if j < pose.shape[0] and valid[j]:
                x, y, z = pose[j]
                self.ax3d.text(x, y, z, str(j), fontsize=7)

        for ja, jb in ACTIVE_LINES:
            if ja < pose.shape[0] and jb < pose.shape[0]:
                if valid[ja] and valid[jb]:
                    self.ax3d.plot(
                        [pose[ja, 0], pose[jb, 0]],
                        [pose[ja, 1], pose[jb, 1]],
                        [pose[ja, 2], pose[jb, 2]],
                        alpha=alpha,
                        linewidth=linewidth,
                    )

    def update(
        self,
        frame_idx,
        frames_rgb,
        cam_ids,
        triangulated_pose,
        predicted_pose,
        filtered_pose,
        tri_info,
        frames_since_observed,
        n_detected_cams,
        mask,
    ):
        # -------------------------
        # Videos 2D
        # -------------------------
        for ax in self.video_axes:
            ax.clear()
            ax.axis("off")

        for i, ax in enumerate(self.video_axes):
            if i >= len(frames_rgb):
                ax.axis("off")
                continue

            ax.imshow(frames_rgb[i])
            ax.set_title(f"Cam {cam_ids[i]}", fontsize=10)
            ax.axis("off")

        # -------------------------
        # 3D
        # -------------------------
        self.ax3d.clear()

        self.draw_pose(
            triangulated_pose,
            label="triangulated observation",
            marker="x",
            alpha=0.95,
            linewidth=1.2,
        )

        self.draw_pose(
            predicted_pose,
            label="kalman prediction",
            marker="^",
            alpha=0.65,
            linewidth=1.0,
        )

        self.draw_pose(
            filtered_pose,
            label="kalman filtered",
            marker="o",
            alpha=1.0,
            linewidth=1.8,
        )

        all_points = []
        for pose in [triangulated_pose, predicted_pose, filtered_pose]:
            if pose is None:
                continue
            valid = np.isfinite(pose[:, 0])
            if np.any(valid):
                all_points.append(pose[valid])

        if all_points:
            pts = np.vstack(all_points)
            center = np.mean(pts, axis=0)
            radius = max(np.ptp(pts, axis=0).max() / 2.0, 0.75)

            self.ax3d.set_xlim(center[0] - radius, center[0] + radius)
            self.ax3d.set_ylim(center[1] - radius, center[1] + radius)
            self.ax3d.set_zlim(center[2] - radius, center[2] + radius)

        self.ax3d.set_xlabel("X (m)")
        self.ax3d.set_ylabel("Y (m)")
        self.ax3d.set_zlabel("Z (m)")
        self.ax3d.set_title(f"Kalman debugger — frame {frame_idx}")

        # Vista superior. Cambia estos valores si quieres lateral/frontal.
        self.ax3d.view_init(elev=90, azim=-90)

        handles, labels = self.ax3d.get_legend_handles_labels()
        if handles:
            self.ax3d.legend(loc="upper right", fontsize=8)

        # -------------------------
        # Texto diagnóstico
        # -------------------------
        self.ax_text.clear()
        self.ax_text.axis("off")

        ok_joints = [
            j for j in ACTIVE_JOINTS
            if tri_info.get(j, {}).get("status") == "ok"
        ]

        failed_joints = [
            j for j in ACTIVE_JOINTS
            if tri_info.get(j, {}).get("status") not in ["ok"]
        ]

        n_o2 = int(np.sum(mask[ACTIVE_JOINTS]))
        missing_max = int(safe_nanmax(frames_since_observed[ACTIVE_JOINTS], default=-1))

        reproj_lines = []
        for j in ok_joints[:10]:
            err = tri_info.get(j, {}).get("reproj_error", None)
            n_cams = tri_info.get(j, {}).get("n_cams", None)
            if err is not None:
                reproj_lines.append(f"  J{j:02d}: {err:6.2f}px, cams={n_cams}")

        text = (
            f"FRAME\n"
            f"  {frame_idx}\n\n"
            f"CAMERAS\n"
            f"  con persona: {n_detected_cams}/{self.n_cams}\n\n"
            f"TRIANGULACIÓN O2\n"
            f"  {n_o2}/{len(ACTIVE_JOINTS)} joints activos\n"
            f"  ok: {ok_joints}\n"
            f"  failed: {failed_joints}\n\n"
            f"KALMAN\n"
            f"  missing max: {missing_max}\n\n"
            f"REPROJECTION ERROR\n"
            + ("\n".join(reproj_lines) if reproj_lines else "  Sin joints triangulados")
            + "\n\nCONTROLES\n"
            + "  n / space / enter: siguiente\n"
            + "  a: +10 frames\n"
            + "  d: +100 frames\n"
            + "  r: reiniciar Kalman\n"
            + "  q / escape: salir"
        )

        self.ax_text.text(
            0.02,
            0.98,
            text,
            va="top",
            ha="left",
            fontsize=9,
            family="monospace",
        )

        self.fig.canvas.draw_idle()
        plt.pause(0.001)


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Debug interactivo de Kalman con videos reales + OpenPose + triangulación, visualizado en Matplotlib."
    )

    parser.add_argument("--calib", type=Path, required=True)
    parser.add_argument("--anthro", type=Path, required=True)
    parser.add_argument("--cams", type=Path, nargs="+", required=True)
    parser.add_argument("--cam-ids", type=int, nargs="+", required=True)
    parser.add_argument("--openpose", type=Path, default=Path(r"C:\openpose\models"))

    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--conf-thresh", type=float, default=0.8)
    parser.add_argument("--max-reproj-error", type=float, default=None)
    parser.add_argument("--step", type=int, default=1)

    args = parser.parse_args()

    if len(args.cams) != len(args.cam_ids):
        raise ValueError("--cams y --cam-ids deben tener el mismo número de elementos.")

    if len(args.cams) < 2:
        raise ValueError("Necesitas al menos 2 cámaras para triangular.")

    # ------------------------------------------------------------
    # 1. Cargar calibración
    # ------------------------------------------------------------
    print("\n[1] Cargando calibración...")
    rig = CameraRig.load_json(args.calib)

    cam_objects = []
    Ps = []

    for cam_id in args.cam_ids:
        if cam_id not in rig.ids:
            raise ValueError(f"Cámara {cam_id} no existe en calibration.json. Disponibles: {rig.ids}")

        cam = rig[cam_id]
        cam_objects.append(cam)
        Ps.append(np.asarray(cam.P, dtype=np.float64))

        print(f"    Cam {cam_id}: P={cam.P.shape}, dist={cam.dist}")

    # ------------------------------------------------------------
    # 2. Abrir videos
    # ------------------------------------------------------------
    print("\n[2] Abriendo videos...")
    caps = []

    for path, cam_id in zip(args.cams, args.cam_ids):
        cap = cv2.VideoCapture(str(path))

        if not cap.isOpened():
            raise RuntimeError(f"No pude abrir video de cámara {cam_id}: {path}")

        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"    Cam {cam_id}: {path.name} | frames={n_frames}")

        caps.append(cap)

    total_frames = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) for cap in caps)

    # ------------------------------------------------------------
    # 3. Inicializar OpenPose
    # ------------------------------------------------------------
    print("\n[3] Inicializando OpenPose...")
    wrapper = build_openpose_wrapper(str(args.openpose))

    # ------------------------------------------------------------
    # 4. Inicializar Kalman
    # ------------------------------------------------------------
    print("\n[4] Inicializando Kalman...")
    kalman = load_kalman_rig_from_files(str(args.anthro), fps=args.fps)
    print(kalman.summary())

    frames_since_observed = np.full(NUM_JOINTS, 999, dtype=int)
    ever_observed = np.zeros(NUM_JOINTS, dtype=bool)

    viewer = MatplotlibKalmanDebugger(n_cams=len(args.cams))

    frame_idx = args.start_frame

    print("\nControles en la ventana Matplotlib:")
    print("    n / space / enter  -> siguiente frame")
    print("    a                  -> avanzar 10 frames")
    print("    d                  -> avanzar 100 frames")
    print("    r                  -> reiniciar Kalman en este frame")
    print("    q / escape          -> salir")
    print("\nOjo: no implemento retroceso porque Kalman depende del historial.\n")

    while frame_idx < total_frames:
        if viewer.closed or not plt.fignum_exists(viewer.fig.number):
            break

        # --------------------------------------------------------
        # Leer frames sincronizados
        # --------------------------------------------------------
        frames = read_synced_frames(caps, frame_idx)

        if frames is None:
            print("[FIN] Ya no se pudieron leer más frames.")
            break

        # --------------------------------------------------------
        # OpenPose por cámara
        # --------------------------------------------------------
        keypoints_per_cam_all = []
        active_kps = []
        active_Ps = []
        active_cam_objects = []

        for i, (frame, cam_id) in enumerate(zip(frames, args.cam_ids)):
            kp = detect_pose(wrapper, frame)

            if kp is None:
                keypoints_per_cam_all.append(None)
                continue

            if kp.shape[0] != NUM_JOINTS:
                print(
                    f"[WARN] Cam {cam_id}: OpenPose devolvió {kp.shape[0]} joints, "
                    f"esperado {NUM_JOINTS}."
                )
                keypoints_per_cam_all.append(None)
                continue

            keypoints_per_cam_all.append(kp)
            active_kps.append(kp)
            active_Ps.append(Ps[i])
            active_cam_objects.append(cam_objects[i])

        n_detected_cams = len(active_kps)

        # --------------------------------------------------------
        # Kalman predict
        # --------------------------------------------------------
        predicted_pose = kalman.predict_all()

        if n_detected_cams >= 2:
            # ----------------------------------------------------
            # Triangulación parcial del frame
            # ----------------------------------------------------
            triangulated_pose, mask, tri_info, reproj_info = triangulate_current_frame(
                keypoints_per_cam=active_kps,
                Ps=active_Ps,
                cam_objects=active_cam_objects,
                conf_thresh=args.conf_thresh,
                max_reproj_error=args.max_reproj_error,
            )

            # ----------------------------------------------------
            # Actualizar Kalman solo con joints triangulados
            # ----------------------------------------------------
            filtered_pose = kalman.update_all(
                observations=triangulated_pose,
                mask=mask,
            )

            for j in ACTIVE_JOINTS:
                if mask[j]:
                    frames_since_observed[j] = 0
                    ever_observed[j] = True
                else:
                    frames_since_observed[j] += 1

        else:
            triangulated_pose = empty_pose3d()
            mask = np.zeros(NUM_JOINTS, dtype=bool)
            tri_info = {}
            reproj_info = {}

            # No hay update. Solo predicción / estado actual.
            filtered_pose = kalman.pose_matrix()
            frames_since_observed[ACTIVE_JOINTS] += 1

        # --------------------------------------------------------
        # Preparar frames RGB con keypoints 2D
        # --------------------------------------------------------
        frames_rgb = []
        for frame, kp in zip(frames, keypoints_per_cam_all):
            img_rgb = draw_keypoints_on_frame(
                frame=frame,
                keypoints=kp,
                conf_thresh=args.conf_thresh,
            )
            frames_rgb.append(img_rgb)

        # --------------------------------------------------------
        # Visualización Matplotlib
        # --------------------------------------------------------
        viewer.update(
            frame_idx=frame_idx,
            frames_rgb=frames_rgb,
            cam_ids=args.cam_ids,
            triangulated_pose=triangulated_pose,
            predicted_pose=predicted_pose,
            filtered_pose=filtered_pose,
            tri_info=tri_info,
            frames_since_observed=frames_since_observed,
            n_detected_cams=n_detected_cams,
            mask=mask,
        )

        # --------------------------------------------------------
        # Log útil en consola
        # --------------------------------------------------------
        ok_joints = [
            j for j in ACTIVE_JOINTS
            if tri_info.get(j, {}).get("status") == "ok"
        ]

        print(
            f"Frame {frame_idx:06d} | "
            f"cams activas={n_detected_cams}/{len(args.cams)} | "
            f"O2={len(ok_joints):02d}/{len(ACTIVE_JOINTS)} | "
            f"ok joints={ok_joints}"
        )

        # --------------------------------------------------------
        # Esperar tecla de Matplotlib
        # --------------------------------------------------------
        key = viewer.wait_for_key()

        if key is None:
            break

        key = str(key).lower()

        if key in ["q", "escape"]:
            break

        elif key == "a":
            frame_idx += 10

        elif key == "d":
            frame_idx += 100

        elif key == "r":
            print("[INFO] Reiniciando Kalman desde este frame.")
            kalman = load_kalman_rig_from_files(str(args.anthro), fps=args.fps)
            frames_since_observed = np.full(NUM_JOINTS, 999, dtype=int)
            ever_observed = np.zeros(NUM_JOINTS, dtype=bool)
            # No avanzamos frame. Reprocesa el mismo.

        elif key in ["n", " ", "enter"]:
            frame_idx += args.step

        else:
            # Cualquier otra tecla avanza un frame para no trabarte.
            frame_idx += args.step

    for cap in caps:
        cap.release()

    plt.ioff()
    plt.close("all")


if __name__ == "__main__":
    main()
