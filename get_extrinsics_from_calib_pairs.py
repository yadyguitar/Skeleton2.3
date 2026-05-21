import argparse
import json
from pathlib import Path

import cv2
import numpy as np


# =========================================================
# Defaults
# =========================================================
ROOT = Path(r"C:\Users\yadyg\OneDrive\Documentos\PHD_Codigo\2.3")

INTRINSICS = {
    "zed_left": ROOT / "intrinsics" / "intrinsics_left.json",
    "zed_right": ROOT / "intrinsics" / "intrinsics_right.json",
    "rpi": ROOT / "intrinsics" / "intrinsics_rpi.json",
}

DEFAULT_ORIGIN = "zed_left"
DEFAULT_SECONDARY = "rpi"
DEFAULT_PAIRS_DIR = ROOT / "calib_pairs" / f"{DEFAULT_ORIGIN}__{DEFAULT_SECONDARY}"
DEFAULT_OUT_CAL = ROOT / "calibration_zed_left_rpi.cal"
DEFAULT_OUT_JSON = ROOT / "extrinsics_zed_left_rpi_report.json"

# El parser de tu proyecto lee "distortion_order" coeficientes. El archivo de
# ejemplo usa 1, asi que por defecto exportamos solo k1. La calibracion interna
# SI usa todos los coeficientes OpenCV del JSON.
OUTPUT_DISTORTION_ORDER = 1

MIN_COMMON_CHARUCO = 10
PREPROCESS_UPSCALES = (1.0, 1.5)
PREPROCESS_VARIANTS = ("raw", "clahe", "clahe_sharp")


# =========================================================
# IO / intrinsics
# =========================================================
def load_intrinsics(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    K = np.array(data["K"], dtype=np.float64)
    dist = np.array(data["dist"], dtype=np.float64).reshape(-1, 1)
    size = (
        int(data["image_size"]["width"]),
        int(data["image_size"]["height"]),
    )
    return data, K, dist, size


def resolve_intrinsics_path(camera_name, intrinsics_arg):
    if intrinsics_arg is not None:
        return Path(intrinsics_arg)
    if camera_name not in INTRINSICS:
        raise KeyError(
            f"No tengo ruta de intrinsecos para {camera_name}. "
            "Pasa --origin-intrinsics o --secondary-intrinsics."
        )
    return INTRINSICS[camera_name]


def load_pairs(pairs_dir, origin, secondary):
    report_path = Path(pairs_dir) / "pairs_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        rows = []
        for item in report.get("pairs", []):
            ref = item["reference"]
            target = item["target"]
            if ref["camera"] == origin and target["camera"] == secondary:
                rows.append(
                    {
                        "pair": item["pair"],
                        "origin_file": Path(ref["file"]),
                        "secondary_file": Path(target["file"]),
                        "origin_frame": ref.get("frame"),
                        "secondary_frame": target.get("frame"),
                    }
                )
            elif ref["camera"] == secondary and target["camera"] == origin:
                rows.append(
                    {
                        "pair": item["pair"],
                        "origin_file": Path(target["file"]),
                        "secondary_file": Path(ref["file"]),
                        "origin_frame": target.get("frame"),
                        "secondary_frame": ref.get("frame"),
                    }
                )
        return rows

    rows = []
    for pair_dir in sorted(Path(pairs_dir).glob("pair_*")):
        origin_file = pair_dir / f"{origin}.png"
        secondary_file = pair_dir / f"{secondary}.png"
        if origin_file.exists() and secondary_file.exists():
            rows.append(
                {
                    "pair": pair_dir.name,
                    "origin_file": origin_file,
                    "secondary_file": secondary_file,
                    "origin_frame": None,
                    "secondary_frame": None,
                }
            )
    return rows


# =========================================================
# ChArUco detection in distorted original image coordinates
# =========================================================
def make_detector(dictionary):
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 95
    params.adaptiveThreshWinSizeStep = 8
    params.adaptiveThreshConstant = 7
    params.minMarkerPerimeterRate = 0.01
    params.maxMarkerPerimeterRate = 4.0
    params.polygonalApproxAccuracyRate = 0.03
    params.minCornerDistanceRate = 0.02
    params.minMarkerDistanceRate = 0.02
    params.maxErroneousBitsInBorderRate = 0.45
    params.errorCorrectionRate = 0.7
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5
    params.cornerRefinementMaxIterations = 30
    params.cornerRefinementMinAccuracy = 0.01
    return cv2.aruco.ArucoDetector(dictionary, params)


def sharpen_gray(gray):
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    return cv2.addWeighted(gray, 1.65, blur, -0.65, 0)


def preprocess_gray(frame_bgr, variant, upscale, clahe):
    work = frame_bgr
    if upscale != 1.0:
        work = cv2.resize(
            frame_bgr,
            (0, 0),
            fx=upscale,
            fy=upscale,
            interpolation=cv2.INTER_CUBIC,
        )

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    if variant in ("clahe", "clahe_sharp"):
        gray = clahe.apply(gray)
    if variant == "clahe_sharp":
        gray = sharpen_gray(gray)
    return gray


def scale_marker_corners(marker_corners, inv_scale):
    if inv_scale == 1.0:
        return marker_corners
    return [(corners * inv_scale).astype(np.float32) for corners in marker_corners]


def detect_charuco_original_coords(frame_bgr, detector, board, K, dist, min_charuco):
    raw_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

    best = None
    for upscale in PREPROCESS_UPSCALES:
        for variant in PREPROCESS_VARIANTS:
            gray = preprocess_gray(frame_bgr, variant, upscale, clahe)
            marker_corners, marker_ids, _rejected = detector.detectMarkers(gray)
            if marker_ids is None or len(marker_ids) < 4:
                continue

            marker_corners = scale_marker_corners(marker_corners, 1.0 / upscale)
            refined = cv2.aruco.refineDetectedMarkers(
                raw_gray,
                board,
                marker_corners,
                marker_ids,
                [],
                K,
                dist,
            )
            if isinstance(refined, tuple) and len(refined) >= 2:
                marker_corners = refined[0]
                marker_ids = refined[1]
            if marker_ids is None or len(marker_ids) < 4:
                continue

            ok, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
                marker_corners,
                marker_ids,
                raw_gray,
                board,
                cameraMatrix=K,
                distCoeffs=dist,
            )
            if not ok or charuco_corners is None or charuco_ids is None:
                continue

            current = {
                "corners": charuco_corners.astype(np.float32),
                "ids": charuco_ids.astype(np.int32),
                "n": int(len(charuco_ids)),
                "markers": int(len(marker_ids)),
                "variant": f"{variant}@{upscale:g}x",
            }
            if best is None or current["n"] > best["n"]:
                best = current
            if current["n"] >= min_charuco and current["n"] >= board.getChessboardCorners().shape[0]:
                return current

    if best is None or best["n"] < min_charuco:
        return None
    return best


def common_charuco_points(det_a, det_b, board_corners):
    ids_a = det_a["ids"].reshape(-1)
    ids_b = det_b["ids"].reshape(-1)
    index_a = {int(charuco_id): i for i, charuco_id in enumerate(ids_a)}
    index_b = {int(charuco_id): i for i, charuco_id in enumerate(ids_b)}
    common_ids = sorted(set(index_a).intersection(index_b))

    object_points = []
    image_points_a = []
    image_points_b = []
    for charuco_id in common_ids:
        object_points.append(board_corners[charuco_id])
        image_points_a.append(det_a["corners"][index_a[charuco_id], 0])
        image_points_b.append(det_b["corners"][index_b[charuco_id], 0])

    return (
        np.asarray(object_points, dtype=np.float32).reshape(-1, 1, 3),
        np.asarray(image_points_a, dtype=np.float32).reshape(-1, 1, 2),
        np.asarray(image_points_b, dtype=np.float32).reshape(-1, 1, 2),
        common_ids,
    )


# =========================================================
# Calibration / evaluation
# =========================================================
def stereo_calibrate_fixed_intrinsics(
    object_points,
    image_points_origin,
    image_points_secondary,
    K_origin,
    dist_origin,
    K_secondary,
    dist_secondary,
    image_size_origin,
):
    flags = calibration_flags_for_dist(dist_origin, dist_secondary)
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        200,
        1e-9,
    )
    (
        rms,
        _K1,
        _d1,
        _K2,
        _d2,
        R,
        T,
        E,
        F,
        rvecs,
        tvecs,
        per_view_errors,
    ) = cv2.stereoCalibrateExtended(
        object_points,
        image_points_origin,
        image_points_secondary,
        K_origin.copy(),
        dist_origin.copy(),
        K_secondary.copy(),
        dist_secondary.copy(),
        image_size_origin,
        None,
        None,
        None,
        None,
        None,
        None,
        flags=flags,
        criteria=criteria,
    )
    return float(rms), R, T.reshape(3, 1), E, F, rvecs, tvecs, per_view_errors, int(flags)


def calibration_flags_for_dist(dist_origin, dist_secondary):
    max_len = max(
        len(np.asarray(dist_origin).reshape(-1)),
        len(np.asarray(dist_secondary).reshape(-1)),
    )
    flags = cv2.CALIB_FIX_INTRINSIC
    if max_len >= 8:
        flags |= cv2.CALIB_RATIONAL_MODEL
    if max_len >= 12:
        flags |= cv2.CALIB_THIN_PRISM_MODEL
    if max_len >= 14:
        flags |= cv2.CALIB_TILTED_MODEL
    return flags


def reprojection_report(
    object_points,
    image_points_origin,
    image_points_secondary,
    K_origin,
    dist_origin,
    K_secondary,
    dist_secondary,
    R_sec_origin,
    t_sec_origin,
    rvecs_origin=None,
    tvecs_origin=None,
):
    per_view = []
    all_errors_origin = []
    all_errors_secondary = []

    for view_idx, (obj, img_o, img_s) in enumerate(
        zip(object_points, image_points_origin, image_points_secondary)
    ):
        if rvecs_origin is not None and tvecs_origin is not None:
            rvec_o = rvecs_origin[view_idx]
            tvec_o = tvecs_origin[view_idx]
        else:
            ok, rvec_o, tvec_o = cv2.solvePnP(
                obj,
                img_o,
                K_origin,
                dist_origin,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
            if not ok:
                continue

        proj_o, _ = cv2.projectPoints(obj, rvec_o, tvec_o, K_origin, dist_origin)
        R_origin_board, _ = cv2.Rodrigues(rvec_o)
        R_secondary_board = R_sec_origin @ R_origin_board
        t_secondary_board = R_sec_origin @ tvec_o.reshape(3, 1) + t_sec_origin
        rvec_s, _ = cv2.Rodrigues(R_secondary_board)
        proj_s, _ = cv2.projectPoints(obj, rvec_s, t_secondary_board, K_secondary, dist_secondary)

        err_o = np.linalg.norm(proj_o.reshape(-1, 2) - img_o.reshape(-1, 2), axis=1)
        err_s = np.linalg.norm(proj_s.reshape(-1, 2) - img_s.reshape(-1, 2), axis=1)
        all_errors_origin.extend(err_o.tolist())
        all_errors_secondary.extend(err_s.tolist())
        per_view.append(
            {
                "origin_mean_px": float(np.mean(err_o)),
                "origin_median_px": float(np.median(err_o)),
                "secondary_mean_px": float(np.mean(err_s)),
                "secondary_median_px": float(np.median(err_s)),
                "n_points": int(len(obj)),
            }
        )

    def stats(values):
        if not values:
            return {"mean_px": None, "median_px": None, "max_px": None}
        arr = np.asarray(values, dtype=np.float64)
        return {
            "mean_px": float(np.mean(arr)),
            "median_px": float(np.median(arr)),
            "max_px": float(np.max(arr)),
        }

    return {
        "origin": stats(all_errors_origin),
        "secondary": stats(all_errors_secondary),
        "per_view": per_view,
    }


# =========================================================
# Export
# =========================================================
def fmt_float(x):
    return f"{float(x):.12g}"


def distortion_for_cal(dist, order):
    flat = np.asarray(dist, dtype=np.float64).reshape(-1)
    out = np.zeros(order, dtype=np.float64)
    n = min(order, len(flat))
    out[:n] = flat[:n]
    return out


def write_cal_file(path, cameras, distortion_order):
    lines = [f"{len(cameras)} {int(distortion_order)}"]
    for cam in cameras:
        min_row, max_row, min_col, max_col = cam["roi"]
        lines.append(f"{min_row} {max_row} {min_col} {max_col}")
        fx, fy, cx, cy = cam["intrinsics"]
        lines.append(" ".join(fmt_float(v) for v in (fx, fy, cx, cy)))
        lines.append(" ".join(fmt_float(v) for v in cam["distortion"]))
        R = np.asarray(cam["R"], dtype=np.float64).reshape(3, 3)
        for row in R:
            lines.append(" ".join(fmt_float(v) for v in row))
        t = np.asarray(cam["t"], dtype=np.float64).reshape(3)
        lines.append(" ".join(fmt_float(v) for v in t))

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def camera_block(K, dist, size, R, t, distortion_order):
    width, height = size
    return {
        "roi": [0, height - 1, 0, width - 1],
        "intrinsics": [K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
        "distortion": distortion_for_cal(dist, distortion_order),
        "R": np.asarray(R, dtype=np.float64).reshape(3, 3),
        "t": np.asarray(t, dtype=np.float64).reshape(3),
    }


# =========================================================
# Main
# =========================================================
def main():
    parser = argparse.ArgumentParser(
        description=(
            "Estima la extrinseca entre dos camaras usando calib_pairs con "
            "imagenes originales distorsionadas."
        )
    )
    parser.add_argument("--origin", default=DEFAULT_ORIGIN)
    parser.add_argument("--secondary", default=DEFAULT_SECONDARY)
    parser.add_argument("--pairs-dir", type=Path, default=DEFAULT_PAIRS_DIR)
    parser.add_argument("--origin-intrinsics", type=Path, default=None)
    parser.add_argument("--secondary-intrinsics", type=Path, default=None)
    parser.add_argument("--out-cal", type=Path, default=DEFAULT_OUT_CAL)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--distortion-order", type=int, default=OUTPUT_DISTORTION_ORDER)
    parser.add_argument("--min-common-charuco", type=int, default=MIN_COMMON_CHARUCO)
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=0,
        help="0 usa todos los pares; un entero positivo limita la prueba.",
    )
    args = parser.parse_args()

    origin_intr_path = resolve_intrinsics_path(args.origin, args.origin_intrinsics)
    secondary_intr_path = resolve_intrinsics_path(args.secondary, args.secondary_intrinsics)
    origin_data, K_origin, dist_origin, size_origin = load_intrinsics(origin_intr_path)
    secondary_data, K_secondary, dist_secondary, size_secondary = load_intrinsics(secondary_intr_path)

    board_cfg = origin_data["board"]
    dictionary = cv2.aruco.getPredefinedDictionary(int(board_cfg["dict_used"]))
    board = cv2.aruco.CharucoBoard(
        (int(board_cfg["squaresX"]), int(board_cfg["squaresY"])),
        float(board_cfg["squareLength_m"]),
        float(board_cfg["markerLength_m"]),
        dictionary,
    )
    board_corners = board.getChessboardCorners().astype(np.float32)
    detector = make_detector(dictionary)

    pair_rows = load_pairs(args.pairs_dir, args.origin, args.secondary)
    if args.max_pairs > 0:
        pair_rows = pair_rows[: args.max_pairs]
    if not pair_rows:
        raise RuntimeError(f"No encontre pares utiles en {args.pairs_dir}")

    object_points = []
    image_points_origin = []
    image_points_secondary = []
    used_pairs = []
    rejected_pairs = []

    print("=== SETUP ===", flush=True)
    print("Origen       :", args.origin, origin_intr_path, flush=True)
    print("Secundaria   :", args.secondary, secondary_intr_path, flush=True)
    print("Pairs dir    :", args.pairs_dir, flush=True)
    print("Pares leidos :", len(pair_rows), flush=True)

    for idx, row in enumerate(pair_rows, start=1):
        img_origin = cv2.imread(str(row["origin_file"]))
        img_secondary = cv2.imread(str(row["secondary_file"]))
        if img_origin is None or img_secondary is None:
            rejected_pairs.append({**row, "reason": "image_read_failed"})
            continue

        det_origin = detect_charuco_original_coords(
            img_origin,
            detector,
            board,
            K_origin,
            dist_origin,
            args.min_common_charuco,
        )
        det_secondary = detect_charuco_original_coords(
            img_secondary,
            detector,
            board,
            K_secondary,
            dist_secondary,
            args.min_common_charuco,
        )
        if det_origin is None or det_secondary is None:
            rejected_pairs.append(
                {
                    "pair": row["pair"],
                    "origin_file": str(row["origin_file"]),
                    "secondary_file": str(row["secondary_file"]),
                    "reason": "charuco_detection_failed",
                    "origin_charuco": 0 if det_origin is None else det_origin["n"],
                    "secondary_charuco": 0 if det_secondary is None else det_secondary["n"],
                }
            )
            continue

        obj, pts_origin, pts_secondary, common_ids = common_charuco_points(
            det_origin,
            det_secondary,
            board_corners,
        )
        if len(common_ids) < args.min_common_charuco:
            rejected_pairs.append(
                {
                    "pair": row["pair"],
                    "origin_file": str(row["origin_file"]),
                    "secondary_file": str(row["secondary_file"]),
                    "reason": "not_enough_common_charuco",
                    "origin_charuco": det_origin["n"],
                    "secondary_charuco": det_secondary["n"],
                    "common_charuco": len(common_ids),
                }
            )
            continue

        object_points.append(obj)
        image_points_origin.append(pts_origin)
        image_points_secondary.append(pts_secondary)
        used_pairs.append(
            {
                "pair": row["pair"],
                "origin_file": str(row["origin_file"]),
                "secondary_file": str(row["secondary_file"]),
                "origin_frame": row["origin_frame"],
                "secondary_frame": row["secondary_frame"],
                "origin_charuco": det_origin["n"],
                "secondary_charuco": det_secondary["n"],
                "common_charuco": len(common_ids),
                "origin_variant": det_origin["variant"],
                "secondary_variant": det_secondary["variant"],
            }
        )

        if idx == 1 or idx % 5 == 0 or idx == len(pair_rows):
            print(f"[DETECT] {idx}/{len(pair_rows)} usados={len(used_pairs)}", flush=True)

    if len(used_pairs) < 3:
        raise RuntimeError(
            f"Muy pocos pares utiles ({len(used_pairs)}). "
            "Necesitamos al menos 3, idealmente 15+."
        )

    (
        rms,
        R_sec_origin,
        t_sec_origin,
        E,
        F,
        rvecs_origin,
        tvecs_origin,
        per_view_errors,
        calibration_flags,
    ) = stereo_calibrate_fixed_intrinsics(
        object_points,
        image_points_origin,
        image_points_secondary,
        K_origin,
        dist_origin,
        K_secondary,
        dist_secondary,
        size_origin,
    )
    reproj = reprojection_report(
        object_points,
        image_points_origin,
        image_points_secondary,
        K_origin,
        dist_origin,
        K_secondary,
        dist_secondary,
        R_sec_origin,
        t_sec_origin,
        rvecs_origin,
        tvecs_origin,
    )

    cameras = [
        camera_block(
            K_origin,
            dist_origin,
            size_origin,
            np.eye(3),
            np.zeros(3),
            args.distortion_order,
        ),
        camera_block(
            K_secondary,
            dist_secondary,
            size_secondary,
            R_sec_origin,
            t_sec_origin,
            args.distortion_order,
        ),
    ]
    write_cal_file(args.out_cal, cameras, args.distortion_order)

    report = {
        "origin_camera": args.origin,
        "secondary_camera": args.secondary,
        "convention": (
            "World frame is the origin camera frame. Camera 0 has R=I,t=0. "
            "Camera 1 uses p_secondary = R @ p_origin + t."
        ),
        "pairs_dir": str(args.pairs_dir),
        "origin_intrinsics": str(origin_intr_path),
        "secondary_intrinsics": str(secondary_intr_path),
        "output_cal": str(args.out_cal),
        "distortion_order_in_cal": int(args.distortion_order),
        "opencv_calibration_flags": int(calibration_flags),
        "stereo_rms_px": float(rms),
        "stereo_per_view_errors_px": np.asarray(per_view_errors).tolist(),
        "R_secondary_from_origin": R_sec_origin.tolist(),
        "t_secondary_from_origin_m": t_sec_origin.reshape(3).tolist(),
        "secondary_center_in_origin_m": (-R_sec_origin.T @ t_sec_origin).reshape(3).tolist(),
        "reprojection": reproj,
        "num_pairs_total": int(len(pair_rows)),
        "num_pairs_used": int(len(used_pairs)),
        "num_pairs_rejected": int(len(rejected_pairs)),
        "used_pairs": used_pairs,
        "rejected_pairs": rejected_pairs,
        "E": E.tolist(),
        "F": F.tolist(),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== RESULTADO ===", flush=True)
    print("Pares usados       :", len(used_pairs), "/", len(pair_rows), flush=True)
    print("Stereo RMS px      :", f"{rms:.4f}", flush=True)
    print("Reproj origen px   :", reproj["origin"], flush=True)
    print("Reproj secundaria  :", reproj["secondary"], flush=True)
    print("R secundaria<-origen:\n", R_sec_origin, flush=True)
    print("t secundaria<-origen [m]:", t_sec_origin.reshape(3), flush=True)
    print("Centro secundaria en origen [m]:", (-R_sec_origin.T @ t_sec_origin).reshape(3), flush=True)
    print("CAL guardado       :", args.out_cal, flush=True)
    print("Reporte guardado   :", args.out_json, flush=True)


if __name__ == "__main__":
    main()
