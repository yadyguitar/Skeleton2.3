"""
test_fk.py
==========

Debugger interactivo para ver la prediccion FK que usa C03_tracker:

    videos -> OpenPose -> triangulacion O2 confiable
           -> OneEuroFKPredictor
           -> visualizacion O2 crudo vs FK predicho

Uso ejemplo:
    py -3.10 test_fk.py ^
        --calib calibration.json ^
        --anthro anthropometrics.json ^
        --cams videos\\left_cam1.mp4 videos\\rpi_cam3.mp4 ^
        --cam-ids 0 2 ^
        --cam-frame-offsets 0 3 ^
        --start-frame 10050 ^
        --openpose C:\\openpose\\models

Controles:
    n / space / enter -> siguiente frame
    a                 -> avanzar 10 frames
    d                 -> avanzar 100 frames
    r                 -> reiniciar FK
    q / escape        -> salir
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from C00_calibration import CameraRig, as_opencv_distortion
from C01_anthropometrics import (
    BONES,
    NUM_JOINTS,
    JOINT_NAMES,
    build_openpose_wrapper,
    compute_reprojection_error,
    detect_pose,
    triangulate_joint_hs_dlt,
)
from C02_kalman_init import load_kalman_rig_from_files
from C03_tracker import OneEuroFKPredictor, UndistortedCameraView


ACTIVE_JOINTS = sorted({j for ja, jb, _ in BONES for j in (ja, jb)})
ACTIVE_LINES = [(ja, jb) for ja, jb, _ in BONES]


def empty_pose3d() -> np.ndarray:
    return np.full((NUM_JOINTS, 3), np.nan, dtype=float)


def read_offset_frames(caps, base_frame_idx: int, offsets: list[int]) -> list[np.ndarray] | None:
    frames = []
    for cap, offset in zip(caps, offsets):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(base_frame_idx + offset))
        ok, frame = cap.read()
        if not ok:
            return None
        frames.append(frame)
    return frames


def draw_keypoints_on_frame(frame: np.ndarray, keypoints: np.ndarray | None, conf_thresh: float) -> np.ndarray:
    img = frame.copy()
    if keypoints is not None:
        for jid in ACTIVE_JOINTS:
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
        for ja, jb in ACTIVE_LINES:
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


def triangulate_current_frame(
    keypoints_per_cam: list[np.ndarray],
    Ps: list[np.ndarray],
    cam_objects: list,
    conf_thresh: float,
    max_reproj_error: float | None,
) -> tuple[np.ndarray, np.ndarray, dict[int, dict]]:
    pose3d = empty_pose3d()
    mask = np.zeros(NUM_JOINTS, dtype=bool)
    tri_info: dict[int, dict] = {}

    for jid in ACTIVE_JOINTS:
        X, n_cams = triangulate_joint_hs_dlt(
            joint_id=jid,
            keypoints_list=keypoints_per_cam,
            Ps=Ps,
            cam_objects=cam_objects,
            conf_thresh=conf_thresh,
        )
        if not np.all(np.isfinite(X)):
            tri_info[jid] = {"status": "failed", "n_cams": int(n_cams)}
            continue

        reproj_error = compute_reprojection_error(
            point_3d=X,
            joint_id=jid,
            keypoints_list=keypoints_per_cam,
            Ps=Ps,
            cam_objects=cam_objects,
            conf_thresh=conf_thresh,
        )
        if max_reproj_error is not None and reproj_error > max_reproj_error:
            tri_info[jid] = {
                "status": "reproj_too_high",
                "n_cams": int(n_cams),
                "reproj_error": float(reproj_error),
            }
            continue

        pose3d[jid] = X
        mask[jid] = True
        tri_info[jid] = {
            "status": "ok",
            "n_cams": int(n_cams),
            "reproj_error": float(reproj_error),
        }

    return pose3d, mask, tri_info


class FKViewer:
    def __init__(self, n_cams: int):
        self.n_cams = int(n_cams)
        self.closed = False
        self.last_key = None

        fig_h = max(8.0, 3.8 * n_cams)
        self.fig = plt.figure(figsize=(17, fig_h))
        grid = self.fig.add_gridspec(
            nrows=max(2, n_cams),
            ncols=3,
            width_ratios=[1.05, 1.65, 0.75],
            wspace=0.12,
            hspace=0.16,
        )

        self.video_axes = []
        for i in range(n_cams):
            ax = self.fig.add_subplot(grid[i, 0])
            ax.axis("off")
            self.video_axes.append(ax)

        self.ax3d = self.fig.add_subplot(grid[:, 1], projection="3d")
        self.ax_text = self.fig.add_subplot(grid[:, 2])
        self.ax_text.axis("off")

        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("close_event", self.on_close)
        plt.ion()
        plt.show(block=False)

    def on_key(self, event):
        self.last_key = event.key

    def on_close(self, event):
        self.closed = True

    def wait_for_key(self):
        self.last_key = None
        while self.last_key is None and not self.closed and plt.fignum_exists(self.fig.number):
            plt.pause(0.05)
        key = self.last_key
        self.last_key = None
        return key

    @staticmethod
    def _valid(pose: np.ndarray) -> np.ndarray:
        return np.all(np.isfinite(pose), axis=1)

    def draw_pose(self, pose: np.ndarray, label: str, color: str, marker: str, linewidth: float, alpha: float):
        valid = self._valid(pose)
        if not np.any(valid):
            return
        self.ax3d.scatter(
            pose[valid, 0],
            pose[valid, 1],
            pose[valid, 2],
            color=color,
            marker=marker,
            s=35,
            alpha=alpha,
            label=label,
        )
        for ja, jb in ACTIVE_LINES:
            if ja < pose.shape[0] and jb < pose.shape[0] and valid[ja] and valid[jb]:
                self.ax3d.plot(
                    [pose[ja, 0], pose[jb, 0]],
                    [pose[ja, 1], pose[jb, 1]],
                    [pose[ja, 2], pose[jb, 2]],
                    color=color,
                    linewidth=linewidth,
                    alpha=alpha,
                )
        for jid in ACTIVE_JOINTS:
            if valid[jid]:
                self.ax3d.text(
                    pose[jid, 0],
                    pose[jid, 1],
                    pose[jid, 2],
                    str(jid),
                    color=color,
                    fontsize=7,
                )

    def update(
        self,
        frame_idx: int,
        video_frame_indices: list[int],
        frames_rgb: list[np.ndarray],
        cam_ids: list[int],
        o2_pose: np.ndarray,
        fk_pose: np.ndarray,
        virtual_torso: np.ndarray | None,
        o2_mask: np.ndarray,
        tri_info: dict[int, dict],
        n_detected_cams: int,
    ):
        for ax in self.video_axes:
            ax.clear()
            ax.axis("off")
        for i, ax in enumerate(self.video_axes):
            ax.imshow(frames_rgb[i])
            ax.set_title(f"Cam {cam_ids[i]} | fr {video_frame_indices[i]}", fontsize=10)
            ax.axis("off")

        self.ax3d.clear()
        self.draw_pose(o2_pose, "O2 triangulado", "#2ecc71", "x", 1.4, 0.9)
        self.draw_pose(fk_pose, "FK OneEuro", "#e84393", "o", 2.4, 0.95)
        if virtual_torso is not None and np.all(np.isfinite(virtual_torso)):
            self.ax3d.scatter(
                [virtual_torso[0]],
                [virtual_torso[1]],
                [virtual_torso[2]],
                color="#111111",
                marker="D",
                s=55,
                label="Torso virtual",
            )
            self.ax3d.text(
                virtual_torso[0],
                virtual_torso[1],
                virtual_torso[2],
                "T",
                color="#111111",
                fontsize=9,
            )

        pts = []
        for pose in (o2_pose, fk_pose):
            valid = self._valid(pose)
            if np.any(valid):
                pts.append(pose[valid])
        if virtual_torso is not None and np.all(np.isfinite(virtual_torso)):
            pts.append(np.asarray(virtual_torso, dtype=float).reshape(1, 3))
        if pts:
            all_pts = np.vstack(pts)
            center = np.nanmean(all_pts, axis=0)
            radius = max(float(np.nanmax(np.ptp(all_pts, axis=0))) * 0.55, 0.75)
            self.ax3d.set_xlim(center[0] - radius, center[0] + radius)
            self.ax3d.set_ylim(center[1] - radius, center[1] + radius)
            self.ax3d.set_zlim(center[2] - radius, center[2] + radius)
            self.ax3d.set_box_aspect((1, 1, 1))

        self.ax3d.set_xlabel("X (m)")
        self.ax3d.set_ylabel("Y (m)")
        self.ax3d.set_zlabel("Z (m)")
        self.ax3d.set_title(f"FK debugger -- frame {frame_idx}")
        self.ax3d.view_init(elev=18, azim=-65)
        self.ax3d.legend(loc="upper right", fontsize=8)

        ok_joints = [jid for jid in ACTIVE_JOINTS if tri_info.get(jid, {}).get("status") == "ok"]
        fk_valid = [jid for jid in ACTIVE_JOINTS if np.all(np.isfinite(fk_pose[jid]))]
        reproj_lines = []
        for jid in ok_joints[:12]:
            info = tri_info.get(jid, {})
            reproj_lines.append(
                f"  {jid:02d} {JOINT_NAMES.get(jid, f'J{jid}')[:10]:10s} "
                f"{float(info.get('reproj_error', np.nan)):5.1f}px cams={info.get('n_cams', '-')}"
            )

        self.ax_text.clear()
        self.ax_text.axis("off")
        text = (
            f"FRAME\n"
            f"  base: {frame_idx}\n"
            f"  videos: {video_frame_indices}\n\n"
            f"CAMERAS\n"
            f"  con OpenPose: {n_detected_cams}/{self.n_cams}\n\n"
            f"O2\n"
            f"  joints: {int(np.sum(o2_mask[ACTIVE_JOINTS]))}/{len(ACTIVE_JOINTS)}\n"
            f"  ok: {ok_joints}\n\n"
            f"FK OneEuro\n"
            f"  joints predichos: {len(fk_valid)}/{len(ACTIVE_JOINTS)}\n"
            f"  valid: {fk_valid}\n\n"
            f"TORSO VIRTUAL\n"
            f"  {np.array2string(virtual_torso, precision=3) if virtual_torso is not None and np.all(np.isfinite(virtual_torso)) else 'sin datos'}\n\n"
            f"REPROJ O2\n"
            + ("\n".join(reproj_lines) if reproj_lines else "  Sin O2 confiables")
            + "\n\nCONTROLES\n"
            + "  n / space / enter: siguiente\n"
            + "  a: +10 frames\n"
            + "  d: +100 frames\n"
            + "  r: reiniciar FK\n"
            + "  q / escape: salir"
        )
        self.ax_text.text(0.02, 0.98, text, va="top", ha="left", fontsize=9, family="monospace")
        self.fig.canvas.draw_idle()
        plt.pause(0.001)


def build_fk_predictor(anthro_path: Path, fps: float) -> OneEuroFKPredictor:
    rig = load_kalman_rig_from_files(str(anthro_path), fps=fps)
    return OneEuroFKPredictor(
        parents=getattr(rig, "parents", {}),
        bone_lengths=getattr(rig, "bone_lengths", {}),
        fps=fps,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualiza la prediccion FK OneEuro que se usa como prior en O1.A1/O1.A2."
    )
    parser.add_argument("--calib", type=Path, required=True)
    parser.add_argument("--anthro", type=Path, required=True)
    parser.add_argument("--cams", type=Path, nargs="+", required=True)
    parser.add_argument("--cam-ids", type=int, nargs="+", required=True)
    parser.add_argument("--cam-frame-offsets", type=int, nargs="+", default=None)
    parser.add_argument("--openpose", type=Path, default=Path(r"C:\openpose\models"))
    parser.add_argument("--undistort-images-alpha", type=float, default=None,
                        help="Trabaja OpenPose, triangulacion y visualizacion sobre frames undistorsionados")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--conf-thresh", type=float, default=0.8)
    parser.add_argument("--max-reproj-error", type=float, default=None)
    parser.add_argument("--step", type=int, default=1)
    args = parser.parse_args()

    if len(args.cams) != len(args.cam_ids):
        raise ValueError("--cams y --cam-ids deben tener el mismo numero de elementos.")
    if len(args.cams) < 2:
        raise ValueError("Necesitas al menos 2 camaras para triangular O2.")
    offsets = args.cam_frame_offsets or [0] * len(args.cams)
    if len(offsets) != len(args.cams):
        raise ValueError("--cam-frame-offsets debe tener el mismo numero de elementos que --cams.")
    if args.undistort_images_alpha is not None:
        args.undistort_images_alpha = float(np.clip(args.undistort_images_alpha, 0.0, 1.0))

    print("\n[1] Cargando calibracion...")
    rig = CameraRig.load_json(args.calib)
    cam_objects = []
    Ps = []
    for cam_id in args.cam_ids:
        if cam_id not in rig.ids:
            raise ValueError(f"Camara {cam_id} no existe en {args.calib}. Disponibles: {rig.ids}")
        cam = rig[cam_id]
        cam_objects.append(cam)
        Ps.append(np.asarray(cam.P, dtype=float))
        print(f"    Cam {cam_id}: OK")

    print("\n[2] Abriendo videos...")
    caps = []
    frame_sizes = []
    for path, cam_id, offset in zip(args.cams, args.cam_ids, offsets):
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"No pude abrir video de camara {cam_id}: {path}")
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"    Cam {cam_id}: {path.name} | {n_frames} frames | {frame_w}x{frame_h} | offset {offset:+d}")
        caps.append(cap)
        frame_sizes.append((frame_w, frame_h))
    total_frames = min(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - max(0, off) for cap, off in zip(caps, offsets))

    image_undistort_maps = None
    if args.undistort_images_alpha is not None:
        image_undistort_maps = []
        undist_cams = []
        undist_Ps = []
        print(
            "\n[2.5] test_fk trabajara en frames undistorsionados "
            f"(alpha={args.undistort_images_alpha:g})."
        )
        for cam, (frame_w, frame_h) in zip(cam_objects, frame_sizes):
            new_K, _ = cv2.getOptimalNewCameraMatrix(
                cam.K,
                as_opencv_distortion(cam.dist),
                (frame_w, frame_h),
                args.undistort_images_alpha,
                (frame_w, frame_h),
            )
            map_x, map_y = cv2.initUndistortRectifyMap(
                cam.K,
                as_opencv_distortion(cam.dist),
                None,
                new_K,
                (frame_w, frame_h),
                cv2.CV_32FC1,
            )
            undist_cam = UndistortedCameraView(cam, new_K)
            image_undistort_maps.append((map_x, map_y))
            undist_cams.append(undist_cam)
            undist_Ps.append(np.asarray(undist_cam.P, dtype=float))
            print(f"    Cam {cam.camera_id}: newK fx={new_K[0,0]:.1f} fy={new_K[1,1]:.1f} | dist=0")
        cam_objects = undist_cams
        Ps = undist_Ps

    print("\n[3] Inicializando OpenPose...")
    wrapper = build_openpose_wrapper(str(args.openpose))

    print("\n[4] Inicializando FK OneEuro...")
    fk_predictor = build_fk_predictor(args.anthro, args.fps)

    viewer = FKViewer(n_cams=len(args.cams))
    frame_idx = int(args.start_frame)

    while frame_idx < total_frames:
        if viewer.closed or not plt.fignum_exists(viewer.fig.number):
            break

        frames = read_offset_frames(caps, frame_idx, offsets)
        if frames is None:
            print("[FIN] No se pudieron leer mas frames.")
            break
        frames_for_processing = frames
        if image_undistort_maps is not None:
            frames_for_processing = [
                cv2.remap(
                    frame,
                    map_x,
                    map_y,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                )
                for frame, (map_x, map_y) in zip(frames, image_undistort_maps)
            ]

        keypoints_all = []
        active_kps = []
        active_Ps = []
        active_cams = []
        for frame, P, cam in zip(frames_for_processing, Ps, cam_objects):
            kp = detect_pose(wrapper, frame)
            keypoints_all.append(kp)
            if kp is not None and kp.shape[0] == NUM_JOINTS:
                active_kps.append(kp)
                active_Ps.append(P)
                active_cams.append(cam)

        if len(active_kps) >= 2:
            o2_pose, o2_mask, tri_info = triangulate_current_frame(
                active_kps,
                active_Ps,
                active_cams,
                conf_thresh=args.conf_thresh,
                max_reproj_error=args.max_reproj_error,
            )
        else:
            o2_pose = empty_pose3d()
            o2_mask = np.zeros(NUM_JOINTS, dtype=bool)
            tri_info = {}

        fk_predictor.update_from_o2(o2_pose, o2_mask)
        fk_pose = fk_predictor.predict(o2_pose, o2_mask)
        virtual_torso = fk_predictor.last_virtual_torso.copy()

        frames_rgb = [
            draw_keypoints_on_frame(frame, kp, args.conf_thresh)
            for frame, kp in zip(frames_for_processing, keypoints_all)
        ]
        video_frame_indices = [int(frame_idx + off) for off in offsets]
        viewer.update(
            frame_idx=frame_idx,
            video_frame_indices=video_frame_indices,
            frames_rgb=frames_rgb,
            cam_ids=args.cam_ids,
            o2_pose=o2_pose,
            fk_pose=fk_pose,
            virtual_torso=virtual_torso,
            o2_mask=o2_mask,
            tri_info=tri_info,
            n_detected_cams=len(active_kps),
        )

        ok_joints = [jid for jid in ACTIVE_JOINTS if tri_info.get(jid, {}).get("status") == "ok"]
        fk_valid = [jid for jid in ACTIVE_JOINTS if np.all(np.isfinite(fk_pose[jid]))]
        print(
            f"Frame {frame_idx:06d} | cams={len(active_kps)}/{len(args.cams)} | "
            f"O2={len(ok_joints):02d}/{len(ACTIVE_JOINTS)} | "
            f"FK={len(fk_valid):02d}/{len(ACTIVE_JOINTS)}"
        )

        key = viewer.wait_for_key()
        if key is None:
            break
        key = str(key).lower()
        if key in ("q", "escape"):
            break
        if key == "a":
            frame_idx += 10
        elif key == "d":
            frame_idx += 100
        elif key == "r":
            print("[INFO] Reiniciando FK desde este frame.")
            fk_predictor = build_fk_predictor(args.anthro, args.fps)
        else:
            frame_idx += args.step

    for cap in caps:
        cap.release()
    plt.ioff()
    plt.close("all")


if __name__ == "__main__":
    main()
