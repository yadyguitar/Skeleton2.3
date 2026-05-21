"""
C00_calibration.py
==================
Inicializacion del rig actual de 3 camaras.

Este proyecto usa zed_left como frame mundo, y las otras camaras estan
calibradas contra zed_left:

    cam 0: zed_left   R=I, t=0
    cam 1: zed_right  p_right = R @ p_left + t
    cam 2: rpi        p_rpi   = R @ p_left + t

Por defecto construye calibration.json desde:
    intrinsics/intrinsics_left.json
    intrinsics/intrinsics_right.json
    intrinsics/intrinsics_rpi.json
    extrinsics_zed_left_zed_right_report.json
    extrinsics_zed_left_rpi_report.json

Uso:
    python C00_calibration.py
    python C00_calibration.py --output calibration.json
    python C00_calibration.py --from-cal calibration_3cams.cal --output calibration.json
"""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(r"C:\Users\yadyg\OneDrive\Documentos\PHD_Codigo\2.3")
DEFAULT_OUTPUT_JSON = ROOT / "calibration.json"
DEFAULT_OUTPUT_CAL = ROOT / "calibration_3cams.cal"

CAMERA_SPECS = [
    {
        "camera_id": 0,
        "name": "zed_left",
        "intrinsics": ROOT / "intrinsics" / "intrinsics_left.json",
        "origin": True,
    },
    {
        "camera_id": 1,
        "name": "zed_right",
        "intrinsics": ROOT / "intrinsics" / "intrinsics_right.json",
        "extrinsics_report": ROOT / "extrinsics_zed_left_zed_right_report.json",
    },
    {
        "camera_id": 2,
        "name": "rpi",
        "intrinsics": ROOT / "intrinsics" / "intrinsics_rpi.json",
        "extrinsics_report": ROOT / "extrinsics_zed_left_rpi_report.json",
    },
]


def _first_float(d: dict, *keys: str) -> float | None:
    for key in keys:
        if key not in d:
            continue
        try:
            value = float(d[key])
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            return value
    return None


def as_opencv_distortion(dist: np.ndarray) -> np.ndarray:
    """Return distortion in a shape/length accepted by OpenCV."""
    flat = np.asarray(dist, dtype=np.float64).reshape(-1)
    if len(flat) in (4, 5, 8, 12, 14):
        return flat.reshape(-1, 1)

    # Legacy .cal files sometimes contain only radial coefficients.
    cv_dist = np.zeros(5, dtype=np.float64)
    if len(flat) >= 1:
        cv_dist[0] = flat[0]  # k1
    if len(flat) >= 2:
        cv_dist[1] = flat[1]  # k2
    if len(flat) >= 3:
        cv_dist[4] = flat[2]  # k3
    return cv_dist.reshape(-1, 1)


@dataclass
class Camera:
    camera_id: int
    name: str
    roi: list[int]
    K: np.ndarray
    dist: np.ndarray
    R: np.ndarray
    t: np.ndarray
    calibration_rms_px: float | None = None
    reprojection_error_px: float | None = None
    extrinsics_rms_px: float | None = None
    P: np.ndarray = field(init=False)
    center: np.ndarray = field(init=False)

    def __post_init__(self):
        self.K = np.asarray(self.K, dtype=np.float64).reshape(3, 3)
        self.dist = np.asarray(self.dist, dtype=np.float64).reshape(-1)
        self.R = np.asarray(self.R, dtype=np.float64).reshape(3, 3)
        self.t = np.asarray(self.t, dtype=np.float64).reshape(3, 1)
        self.P = self.K @ np.hstack([self.R, self.t])
        self.center = (-self.R.T @ self.t).reshape(3)

    def undistort_point(self, uv: np.ndarray) -> np.ndarray:
        """Distorted pixel (u,v) -> ideal pinhole pixel (u,v)."""
        pts = np.asarray(uv, dtype=np.float64).reshape(1, 1, 2)
        undist = cv2.undistortPoints(
            pts,
            self.K,
            as_opencv_distortion(self.dist),
            P=self.K,
        )
        return undist[0, 0]

    def project(self, point_3d: np.ndarray) -> np.ndarray:
        """Project a world point to this camera using its distortion model."""
        p_cam = self.R @ np.asarray(point_3d, dtype=np.float64).reshape(3, 1) + self.t
        rvec = np.zeros((3, 1), dtype=np.float64)
        tvec = np.zeros((3, 1), dtype=np.float64)
        pts, _ = cv2.projectPoints(
            p_cam.reshape(1, 1, 3),
            rvec,
            tvec,
            self.K,
            as_opencv_distortion(self.dist),
        )
        return pts[0, 0]

    def unproject_ray(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Distorted pixel (u,v) -> ray origin/direction in world coords."""
        pts = np.asarray(uv, dtype=np.float64).reshape(1, 1, 2)
        norm = cv2.undistortPoints(
            pts,
            self.K,
            as_opencv_distortion(self.dist),
        )[0, 0]
        d_cam = np.array([norm[0], norm[1], 1.0], dtype=np.float64)
        d_world = self.R.T @ d_cam
        d_world /= np.linalg.norm(d_world)
        return self.center.copy(), d_world

    def to_dict(self) -> dict:
        data = {
            "camera_id": int(self.camera_id),
            "name": self.name,
            "roi": [int(v) for v in self.roi],
            "intrinsics": {
                "fx": float(self.K[0, 0]),
                "fy": float(self.K[1, 1]),
                "cx": float(self.K[0, 2]),
                "cy": float(self.K[1, 2]),
            },
            "K": self.K.tolist(),
            "distortion": self.dist.tolist(),
            "distortion_model": "opencv",
            "R": self.R.reshape(-1).tolist(),
            "t": self.t.reshape(-1).tolist(),
            "P": self.P.tolist(),
            "center": self.center.tolist(),
        }
        if self.calibration_rms_px is not None:
            data["calibration_rms_px"] = float(self.calibration_rms_px)
        if self.reprojection_error_px is not None:
            data["reprojection_error_px"] = float(self.reprojection_error_px)
        if self.extrinsics_rms_px is not None:
            data["extrinsics_rms_px"] = float(self.extrinsics_rms_px)
        return data

    @staticmethod
    def from_dict(d: dict) -> "Camera":
        intr = d["intrinsics"]
        K = np.array(
            [
                [intr["fx"], 0.0, intr["cx"]],
                [0.0, intr["fy"], intr["cy"]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return Camera(
            camera_id=int(d["camera_id"]),
            name=d.get("name", f"cam_{d['camera_id']}"),
            roi=list(map(int, d["roi"])),
            K=K,
            dist=np.array(d["distortion"], dtype=np.float64),
            R=np.array(d["R"], dtype=np.float64).reshape(3, 3),
            t=np.array(d["t"], dtype=np.float64).reshape(3, 1),
            calibration_rms_px=_first_float(
                d,
                "calibration_rms_px",
                "rms_px",
                "rms",
                "mean_reprojection_error_px",
            ),
            reprojection_error_px=_first_float(
                d,
                "reprojection_error_px",
                "reproj_error_px",
                "avg_reprojection_error_px",
            ),
            extrinsics_rms_px=_first_float(d, "extrinsics_rms_px", "stereo_rms_px"),
        )


class CameraRig:
    def __init__(self, cameras: list[Camera], units: str = "meters"):
        self.cameras = {cam.camera_id: cam for cam in cameras}
        self.units = units

    def __getitem__(self, cam_id: int) -> Camera:
        return self.cameras[cam_id]

    def __len__(self) -> int:
        return len(self.cameras)

    def __iter__(self):
        return iter(self.cameras[cid] for cid in self.ids)

    @property
    def ids(self) -> list[int]:
        return sorted(self.cameras.keys())

    @property
    def names(self) -> list[str]:
        return [self.cameras[cid].name for cid in self.ids]

    @property
    def P_matrices(self) -> dict[int, np.ndarray]:
        return {cid: self.cameras[cid].P for cid in self.ids}

    def to_dict(self) -> dict:
        return {
            "num_cameras": len(self.cameras),
            "units": self.units,
            "world_camera": "zed_left",
            "camera_order": self.names,
            "cameras": [self.cameras[cid].to_dict() for cid in self.ids],
        }

    def save_json(self, path: Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @staticmethod
    def load_json(path: Path) -> "CameraRig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        cameras = [Camera.from_dict(c) for c in data["cameras"]]
        return CameraRig(cameras, units=data.get("units", "meters"))


def load_intrinsics(path: Path) -> tuple[np.ndarray, np.ndarray, list[int], float | None]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    K = np.array(data["K"], dtype=np.float64)
    dist = np.array(data["dist"], dtype=np.float64)
    width = int(data["image_size"]["width"])
    height = int(data["image_size"]["height"])
    roi = [0, height - 1, 0, width - 1]
    rms = _first_float(data, "reprojection_error", "calibration_rms_px", "rms_px")
    return K, dist, roi, rms


def load_extrinsic_report(path: Path, expected_secondary: str) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("origin_camera") != "zed_left":
        raise ValueError(f"{path} no usa zed_left como origen.")
    if data.get("secondary_camera") != expected_secondary:
        raise ValueError(
            f"{path} es para {data.get('secondary_camera')}, "
            f"pero esperaba {expected_secondary}."
        )
    return data


def build_current_rig() -> CameraRig:
    cameras = []
    for spec in CAMERA_SPECS:
        K, dist, roi, intr_rms = load_intrinsics(spec["intrinsics"])

        if spec.get("origin", False):
            R = np.eye(3, dtype=np.float64)
            t = np.zeros((3, 1), dtype=np.float64)
            reproj = None
            extr_rms = None
        else:
            report = load_extrinsic_report(spec["extrinsics_report"], spec["name"])
            R = np.array(report["R_secondary_from_origin"], dtype=np.float64)
            t = np.array(report["t_secondary_from_origin_m"], dtype=np.float64).reshape(3, 1)
            extr_rms = _first_float(report, "stereo_rms_px")
            reproj_key = "secondary"
            reproj = _first_float(report.get("reprojection", {}).get(reproj_key, {}), "mean_px")

        cameras.append(
            Camera(
                camera_id=spec["camera_id"],
                name=spec["name"],
                roi=roi,
                K=K,
                dist=dist,
                R=R,
                t=t,
                calibration_rms_px=intr_rms,
                reprojection_error_px=reproj,
                extrinsics_rms_px=extr_rms,
            )
        )

    return CameraRig(cameras)


def parse_cal(cal_path: Path) -> CameraRig:
    tokens = Path(cal_path).read_text(encoding="utf-8").split()
    idx = 0
    num_cameras = int(tokens[idx])
    idx += 1
    distortion_order = int(tokens[idx])
    idx += 1

    cameras = []
    for cam_id in range(num_cameras):
        roi = list(map(int, tokens[idx:idx + 4]))
        idx += 4
        fx, fy, cx, cy = map(float, tokens[idx:idx + 4])
        idx += 4
        dist = list(map(float, tokens[idx:idx + distortion_order]))
        idx += distortion_order
        R = list(map(float, tokens[idx:idx + 9]))
        idx += 9
        t = list(map(float, tokens[idx:idx + 3]))
        idx += 3

        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
        cameras.append(
            Camera(
                camera_id=cam_id,
                name=f"cam_{cam_id}",
                roi=roi,
                K=K,
                dist=np.array(dist, dtype=np.float64),
                R=np.array(R, dtype=np.float64).reshape(3, 3),
                t=np.array(t, dtype=np.float64).reshape(3, 1),
            )
        )

    return CameraRig(cameras)


def _fmt_float(value: float) -> str:
    return f"{float(value):.12g}"


def _distortion_for_cal(dist: np.ndarray, order: int) -> np.ndarray:
    flat = np.asarray(dist, dtype=np.float64).reshape(-1)
    out = np.zeros(order, dtype=np.float64)
    out[: min(order, len(flat))] = flat[: min(order, len(flat))]
    return out


def write_cal(rig: CameraRig, path: Path, distortion_order: int = 1):
    lines = [f"{len(rig)} {int(distortion_order)}"]
    for cam in rig:
        lines.append(" ".join(str(int(v)) for v in cam.roi))
        intr = [cam.K[0, 0], cam.K[1, 1], cam.K[0, 2], cam.K[1, 2]]
        lines.append(" ".join(_fmt_float(v) for v in intr))
        cal_dist = _distortion_for_cal(cam.dist, distortion_order)
        lines.append(" ".join(_fmt_float(v) for v in cal_dist))
        for row in cam.R:
            lines.append(" ".join(_fmt_float(v) for v in row))
        lines.append(" ".join(_fmt_float(v) for v in cam.t.reshape(3)))

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_summary(rig: CameraRig):
    print(f"  {len(rig)} camaras | unidades: {rig.units}")
    for cam in rig:
        print(
            f"  cam {cam.camera_id} ({cam.name}): "
            f"centro = [{cam.center[0]:.3f}, {cam.center[1]:.3f}, {cam.center[2]:.3f}]"
        )
        if cam.extrinsics_rms_px is not None:
            print(f"    extrinsics RMS = {cam.extrinsics_rms_px:.4f} px")


def main():
    parser = argparse.ArgumentParser(description="Construye calibration.json para el rig 2.3")
    parser.add_argument(
        "--from-cal",
        type=Path,
        default=None,
        help="Modo compatibilidad: parsea un .cal en vez de construir el rig actual.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_JSON)
    parser.add_argument(
        "--output-cal",
        type=Path,
        default=DEFAULT_OUTPUT_CAL,
        help="Tambien escribe un .cal combinado. Usa --no-output-cal para omitirlo.",
    )
    parser.add_argument("--no-output-cal", action="store_true")
    parser.add_argument("--cal-distortion-order", type=int, default=1)
    args = parser.parse_args()

    if args.from_cal is not None:
        print(f"Leyendo .cal: {args.from_cal}")
        rig = parse_cal(args.from_cal)
    else:
        print("Construyendo rig actual desde intrinsecos + extrinsecos left->right/left->rpi")
        rig = build_current_rig()

    rig.save_json(args.output)
    print(f"Guardado JSON: {args.output}")

    if not args.no_output_cal:
        write_cal(rig, args.output_cal, args.cal_distortion_order)
        print(f"Guardado CAL : {args.output_cal}")

    print_summary(rig)


if __name__ == "__main__":
    main()
