import cv2
import json
import numpy as np
from pathlib import Path
import pyzed.sl as sl


# =========================================================
# CONFIG PRINCIPAL
# =========================================================
ROOT = Path(r"C:\Users\yadyg\OneDrive\Documentos\PHD_Codigo\2.3")

# Camara de referencia global: ZED izquierda.
ZED_SVO_PATH = ROOT / "extrinsics" / "zed.svo2"
RPI_MP4_PATH = ROOT /  "extrinsics" / "rpi.mp4"

INTRINSICS = {
    "zed_left": ROOT / "intrinsics" / "intrinsics_left.json",
    "zed_right": ROOT / "intrinsics" / "intrinsics_right.json",
    "rpi": ROOT / "intrinsics" / "intrinsics_rpi.json",
}

OUT_DIR = ROOT / "calib_pairs"

# Sincronia visual medida:
#   frame 104 de ZED == frame 249 de RPI.
ZED_SYNC_FRAME = 0 + 1022
RPI_SYNC_FRAME = 145 + 1022

# Deteccion / scan.
MIN_CHARUCO = 13
MIN_CHARUCO_BY_CAMERA = {
    "zed_left": 13,
    "zed_right": 13,
    # RPI es mas dificil por rolling shutter + distorsion; para buscar candidatos
    # aceptamos algunos puntos menos y dejamos el conteo registrado en el reporte.
    "rpi": 10,
}
MAX_PAIRS = 100
MAX_CHECKS_ZED = 20000
STEP_ZED = 1
SKIP_AFTER_SAVE_ZED = 10
PREVIEW = True

# Ahorita trabajamos exclusivamente el par dificil.
# Para volver al stereo ZED, agrega ("zed_left__zed_right", "zed_right").
PAIR_SETS_TO_SCAN = [
    ("zed_left__rpi", "rpi"),
]

# Guarda mosaicos para revisar que preprocesamiento ayudo a detectar.
SAVE_ACCEPT_DEBUG = True
SAVE_REJECT_DEBUG = True
REJECT_DEBUG_EVERY_ZED = 90
MAX_REJECT_DEBUG = 60

# Preprocesamiento solo para detectar. Los PNG guardados para calibrar siguen
# siendo los frames originales.
DETECTION_PREPROCESS = {
    "zed_left": {
        "upscale": 1.5,
        "undistort_alphas": [],
        "variants": ["raw", "clahe", "clahe_sharp"],
    },
    "zed_right": {
        "upscale": 1.5,
        "undistort_alphas": [],
        "variants": ["raw", "clahe", "clahe_sharp"],
    },
    "rpi": {
        "upscale": 1.5,
        # 0.0 corrige fuerte y recorta; 0.45 conserva mas borde si el tablero
        # esta cerca de las esquinas.
        "undistort_alphas": [0.0, 0.45],
        "variants": ["raw", "clahe", "clahe_sharp"],
    },
}

CLAHE = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
UNDISTORT_MAP_CACHE = {}
BOARD_MAX_CHARUCO = None


# =========================================================
# Utilidades
# =========================================================
def load_intrinsics(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    K = np.array(data["K"], dtype=np.float64)
    dist = np.array(data["dist"], dtype=np.float64).reshape(-1, 1)
    return data, K, dist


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


def resize_for_detection(frame_bgr, upscale):
    if upscale == 1.0:
        return frame_bgr
    return cv2.resize(
        frame_bgr,
        (0, 0),
        fx=upscale,
        fy=upscale,
        interpolation=cv2.INTER_CUBIC,
    )


def undistort_for_detection(frame_bgr, camera_name, K, dist, alpha):
    h, w = frame_bgr.shape[:2]
    key = (camera_name, w, h, float(alpha))
    if key not in UNDISTORT_MAP_CACHE:
        newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha, (w, h))
        map1, map2 = cv2.initUndistortRectifyMap(
            K,
            dist,
            None,
            newK,
            (w, h),
            cv2.CV_16SC2,
        )
        UNDISTORT_MAP_CACHE[key] = (map1, map2)
    map1, map2 = UNDISTORT_MAP_CACHE[key]
    return cv2.remap(frame_bgr, map1, map2, cv2.INTER_LINEAR)


def sharpen_gray(gray):
    blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
    return cv2.addWeighted(gray, 1.65, blur, -0.65, 0)


def make_gray_variant(work_bgr, variant):
    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    if variant in ("clahe", "clahe_sharp"):
        gray = CLAHE.apply(gray)
    if variant == "clahe_sharp":
        gray = sharpen_gray(gray)
    return gray


def detection_attempts(frame_bgr, camera_name, camera_model):
    cfg = DETECTION_PREPROCESS[camera_name]
    bases = [("raw", frame_bgr)]

    K, dist = camera_model
    if K is not None and dist is not None:
        for alpha in cfg["undistort_alphas"]:
            und = undistort_for_detection(frame_bgr, camera_name, K, dist, alpha)
            bases.append((f"undistort_a{alpha:g}", und))

    for base_name, base_bgr in bases:
        work_bgr = resize_for_detection(base_bgr, cfg["upscale"])
        for variant in cfg["variants"]:
            gray = make_gray_variant(work_bgr, variant)
            if variant == "raw":
                display_bgr = work_bgr.copy()
            else:
                display_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            name = base_name if variant == "raw" else f"{base_name}+{variant}"
            yield name, gray, display_bgr, cfg["upscale"]


def charuco_attempt(gray, detector, board):
    marker_corners, marker_ids, rejected = detector.detectMarkers(gray)
    n_markers = 0 if marker_ids is None else int(len(marker_ids))
    result = {
        "markers": n_markers,
        "charuco": 0,
        "charucoCorners": None,
        "charucoIds": None,
    }
    if marker_ids is None or len(marker_ids) < 4:
        return result

    refined = cv2.aruco.refineDetectedMarkers(
        gray,
        board,
        marker_corners,
        marker_ids,
        rejected,
    )
    if isinstance(refined, tuple) and len(refined) >= 2:
        marker_corners = refined[0]
        marker_ids = refined[1]
    if marker_ids is None or len(marker_ids) < 4:
        return result

    ok, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
        marker_corners,
        marker_ids,
        gray,
        board,
    )
    if ok and charuco_corners is not None and charuco_ids is not None:
        result["charuco"] = int(len(charuco_ids))
        result["charucoCorners"] = charuco_corners
        result["charucoIds"] = charuco_ids
    return result


def sharpness_score(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def better_summary(candidate, current):
    if current is None:
        return True
    if candidate["charuco"] != current["charuco"]:
        return candidate["charuco"] > current["charuco"]
    return candidate["markers"] > current["markers"]


def detect_charuco(frame_bgr, camera_name, camera_model, detector, board, min_charuco=10):
    best_valid = None
    best_any = None

    for variant_name, gray, display_bgr, upscale in detection_attempts(
        frame_bgr,
        camera_name,
        camera_model,
    ):
        attempt = charuco_attempt(gray, detector, board)
        summary = {
            "variant": variant_name,
            "markers": int(attempt["markers"]),
            "charuco": int(attempt["charuco"]),
            "sharpness": sharpness_score(gray),
            "upscale": float(upscale),
        }
        candidate = {
            "summary": summary,
            "work": display_bgr,
            "charucoCorners": attempt["charucoCorners"],
            "charucoIds": attempt["charucoIds"],
        }

        if better_summary(summary, None if best_any is None else best_any["summary"]):
            best_any = candidate

        if attempt["charuco"] >= min_charuco:
            if best_valid is None or better_summary(summary, best_valid["summary"]):
                best_valid = candidate
            if BOARD_MAX_CHARUCO is not None and attempt["charuco"] >= BOARD_MAX_CHARUCO:
                break

    chosen = best_valid if best_valid is not None else best_any
    if chosen is None:
        return None, frame_bgr, {
            "variant": "none",
            "markers": 0,
            "charuco": 0,
            "sharpness": 0.0,
            "upscale": 1.0,
        }

    summary = chosen["summary"]
    if best_valid is None:
        return None, chosen["work"], summary

    detection = {
        "charucoCorners": chosen["charucoCorners"],
        "charucoIds": chosen["charucoIds"],
        "n": int(summary["charuco"]),
        "markers": int(summary["markers"]),
        "variant": summary["variant"],
    }
    return detection, chosen["work"], summary


def draw_detection(frame_bgr, detection):
    vis = frame_bgr.copy()
    if detection is not None:
        cv2.aruco.drawDetectedCornersCharuco(
            vis,
            detection["charucoCorners"],
            detection["charucoIds"],
            (0, 255, 0),
        )
    return vis


def draw_debug_view(frame_bgr, detection, summary, label, frame_idx):
    vis = draw_detection(frame_bgr, detection)
    n = 0 if detection is None else detection["n"]
    put_label(vis, f"{label} frame={frame_idx} n={n} best={summary['charuco']}")
    put_label(
        vis,
        (
            f"markers={summary['markers']} sharp={summary['sharpness']:.1f} "
            f"{summary['variant']}"
        ),
        y=64,
    )
    return vis


def put_label(img, text, y=32):
    cv2.putText(
        img,
        text,
        (20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )


def make_side_by_side(left, right, max_width=2200):
    h1, w1 = left.shape[:2]
    h2, w2 = right.shape[:2]
    H = max(h1, h2)
    canvas = np.zeros((H, w1 + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1] = left
    canvas[:h2, w1:w1 + w2] = right

    if canvas.shape[1] > max_width:
        scale = max_width / canvas.shape[1]
        canvas = cv2.resize(canvas, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return canvas


# =========================================================
# Lectura ZED / RPI
# =========================================================
def open_zed_svo(svo_path):
    init = sl.InitParameters()
    init.set_from_svo_file(str(svo_path))
    init.svo_real_time_mode = False
    init.depth_mode = sl.DEPTH_MODE.NONE
    init.coordinate_units = sl.UNIT.METER

    zed = sl.Camera()
    err = zed.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"No se pudo abrir ZED SVO: {svo_path}. Error: {err}")
    return zed


def zed_mat_to_bgr(mat):
    img = mat.get_data()
    if img is None:
        return None
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.ndim == 3 and img.shape[2] == 3:
        return img.copy()
    return None


def get_zed_frame(zed, frame_idx, view):
    zed.set_svo_position(int(frame_idx))
    if zed.grab() != sl.ERROR_CODE.SUCCESS:
        return None

    mat = sl.Mat()
    zed.retrieve_image(mat, view)
    return zed_mat_to_bgr(mat)


def get_video_frame(cap, frame_idx):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    if not ok or frame is None:
        return None
    return frame


def zed_to_rpi_frame(zed_idx, fps_zed, fps_rpi):
    t = (zed_idx - ZED_SYNC_FRAME) / fps_zed
    return int(round(RPI_SYNC_FRAME + t * fps_rpi))


# =========================================================
# Setup board / videos
# =========================================================
left_data, K_left, dist_left = load_intrinsics(INTRINSICS["zed_left"])
right_data, K_right, dist_right = load_intrinsics(INTRINSICS["zed_right"])
rpi_data, K_rpi, dist_rpi = load_intrinsics(INTRINSICS["rpi"])
CAMERA_MODELS = {
    "zed_left": (K_left, dist_left),
    "zed_right": (K_right, dist_right),
    "rpi": (K_rpi, dist_rpi),
}

board_cfg = left_data["board"]
SQUARES_X = int(board_cfg["squaresX"])
SQUARES_Y = int(board_cfg["squaresY"])
square_length = float(board_cfg["squareLength_m"])
marker_length = float(board_cfg["markerLength_m"])
dict_used = int(board_cfg["dict_used"])

dictionary = cv2.aruco.getPredefinedDictionary(dict_used)
detector = make_detector(dictionary)
board = cv2.aruco.CharucoBoard(
    (SQUARES_X, SQUARES_Y),
    square_length,
    marker_length,
    dictionary,
)
BOARD_MAX_CHARUCO = (SQUARES_X - 1) * (SQUARES_Y - 1)

zed = open_zed_svo(ZED_SVO_PATH)
zed_total = int(zed.get_svo_number_of_frames())
zed_info = zed.get_camera_information()
fps_zed = float(zed_info.camera_configuration.fps)

cap_rpi = cv2.VideoCapture(str(RPI_MP4_PATH))
if not cap_rpi.isOpened():
    zed.close()
    raise RuntimeError(f"No pude abrir RPI MP4: {RPI_MP4_PATH}")

fps_rpi = float(cap_rpi.get(cv2.CAP_PROP_FPS))
rpi_total = int(cap_rpi.get(cv2.CAP_PROP_FRAME_COUNT))

print("=== SETUP ===")
print("Referencia       : zed_left")
print("ZED SVO          :", ZED_SVO_PATH)
print("RPI MP4          :", RPI_MP4_PATH)
print("ZED frames/fps   :", zed_total, fps_zed)
print("RPI frames/fps   :", rpi_total, fps_rpi)
print("Sync             : zed", ZED_SYNC_FRAME, "== rpi", RPI_SYNC_FRAME)
print("Board            :", SQUARES_X, "x", SQUARES_Y, "dict:", dict_used)
print("Pares a escanear :", ", ".join(name for name, _ in PAIR_SETS_TO_SCAN))
print("Min Charuco      :", MIN_CHARUCO_BY_CAMERA)


# =========================================================
# Scan & save
# =========================================================
def scan_and_save_pair_set(pair_name, target_kind):
    pair_out = OUT_DIR / pair_name
    pair_out.mkdir(parents=True, exist_ok=True)
    reject_debug_dir = pair_out / "_debug_rejects"
    reject_debug_saved = 0
    if SAVE_REJECT_DEBUG:
        reject_debug_dir.mkdir(exist_ok=True)

    window_name = f"SCAN {pair_name}"
    if PREVIEW:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1400, 720)

    pairs = []
    saved = 0
    k = 0

    try:
        while k < MAX_CHECKS_ZED:
            zed_idx = ZED_SYNC_FRAME + k
            if zed_idx < 0 or zed_idx >= zed_total:
                break

            ref_frame = get_zed_frame(zed, zed_idx, sl.VIEW.LEFT)
            if ref_frame is None:
                k += STEP_ZED
                continue

            if target_kind == "zed_right":
                target_idx = zed_idx
                target_frame = get_zed_frame(zed, target_idx, sl.VIEW.RIGHT)
                target_label = "zed_right"
            elif target_kind == "rpi":
                target_idx = zed_to_rpi_frame(zed_idx, fps_zed, fps_rpi)
                if target_idx < 0 or target_idx >= rpi_total:
                    print(f"RPI fuera de rango: {target_idx}")
                    break
                target_frame = get_video_frame(cap_rpi, target_idx)
                target_label = "rpi"
            else:
                raise ValueError(f"target_kind no soportado: {target_kind}")

            if target_frame is None:
                k += STEP_ZED
                continue

            d_ref, ref_work, ref_summary = detect_charuco(
                ref_frame,
                "zed_left",
                CAMERA_MODELS["zed_left"],
                detector,
                board,
                min_charuco=MIN_CHARUCO_BY_CAMERA["zed_left"],
            )
            d_target, target_work, target_summary = detect_charuco(
                target_frame,
                target_label,
                CAMERA_MODELS[target_label],
                detector,
                board,
                min_charuco=MIN_CHARUCO_BY_CAMERA[target_label],
            )

            ok = d_ref is not None and d_target is not None

            ref_vis = draw_debug_view(ref_work, d_ref, ref_summary, "zed_left", zed_idx)
            target_vis = draw_debug_view(target_work, d_target, target_summary, target_label, target_idx)
            put_label(ref_vis, f"{'OK' if ok else 'WAIT'} | saved={saved}/{MAX_PAIRS}", y=96)
            debug_mosaic = make_side_by_side(ref_vis, target_vis)

            if PREVIEW:
                cv2.imshow(window_name, debug_mosaic)
                key = cv2.waitKey(1) & 0xFF
                if key == 27:
                    print("ESC -> detener scan")
                    break

            if not ok:
                if (
                    SAVE_REJECT_DEBUG
                    and reject_debug_saved < MAX_REJECT_DEBUG
                    and k % REJECT_DEBUG_EVERY_ZED == 0
                ):
                    reject_debug_saved += 1
                    reject_path = reject_debug_dir / (
                        f"reject_{reject_debug_saved:04d}_"
                        f"zed_{zed_idx:06d}_{target_label}_{target_idx:06d}.png"
                    )
                    cv2.imwrite(str(reject_path), debug_mosaic)
                k += STEP_ZED
                continue

            saved += 1
            this_dir = pair_out / f"pair_{saved:04d}"
            this_dir.mkdir(exist_ok=True)

            ref_path = this_dir / "zed_left.png"
            target_path = this_dir / f"{target_label}.png"
            cv2.imwrite(str(ref_path), ref_frame)
            cv2.imwrite(str(target_path), target_frame)
            if SAVE_ACCEPT_DEBUG:
                cv2.imwrite(str(this_dir / "debug_detection.png"), debug_mosaic)
                cv2.imwrite(str(this_dir / "zed_left_detect_input.png"), ref_work)
                cv2.imwrite(str(this_dir / f"{target_label}_detect_input.png"), target_work)

            row = {
                "pair": this_dir.name,
                "reference": {
                    "camera": "zed_left",
                    "frame": int(zed_idx),
                    "charuco": int(d_ref["n"]),
                    "markers": int(d_ref["markers"]),
                    "detection_variant": str(d_ref["variant"]),
                    "detection_summary": ref_summary,
                    "file": str(ref_path),
                },
                "target": {
                    "camera": target_label,
                    "frame": int(target_idx),
                    "charuco": int(d_target["n"]),
                    "markers": int(d_target["markers"]),
                    "detection_variant": str(d_target["variant"]),
                    "detection_summary": target_summary,
                    "file": str(target_path),
                },
            }
            if target_kind == "rpi":
                row["sync"] = {
                    "zed_sync_frame": int(ZED_SYNC_FRAME),
                    "rpi_sync_frame": int(RPI_SYNC_FRAME),
                    "fps_zed": float(fps_zed),
                    "fps_rpi": float(fps_rpi),
                }
            pairs.append(row)

            print(
                f"[SAVE] {pair_name}/{this_dir.name} | "
                f"zed_left={zed_idx} n={d_ref['n']} | "
                f"{target_label}={target_idx} n={d_target['n']}"
            )

            if saved >= MAX_PAIRS:
                break

            k += SKIP_AFTER_SAVE_ZED

    finally:
        if PREVIEW:
            cv2.destroyWindow(window_name)

    report = {
        "pair_name": pair_name,
        "reference_camera": "zed_left",
        "target_camera": target_kind,
        "zed_svo": str(ZED_SVO_PATH),
        "rpi_mp4": str(RPI_MP4_PATH) if target_kind == "rpi" else None,
        "min_charuco": int(MIN_CHARUCO),
        "min_charuco_by_camera": {
            key: int(value) for key, value in MIN_CHARUCO_BY_CAMERA.items()
        },
        "max_pairs": int(MAX_PAIRS),
        "step_zed": int(STEP_ZED),
        "skip_after_save_zed": int(SKIP_AFTER_SAVE_ZED),
        "detection_preprocess": DETECTION_PREPROCESS,
        "debug": {
            "save_accept_debug": bool(SAVE_ACCEPT_DEBUG),
            "save_reject_debug": bool(SAVE_REJECT_DEBUG),
            "reject_debug_every_zed": int(REJECT_DEBUG_EVERY_ZED),
            "reject_debug_saved": int(reject_debug_saved),
        },
        "pairs": pairs,
    }
    report_path = pair_out / "pairs_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nListo {pair_name}: guarde {len(pairs)} pares en {pair_out}")
    print("Reporte:", report_path)
    return report


try:
    for pair_name, target_kind in PAIR_SETS_TO_SCAN:
        scan_and_save_pair_set(pair_name, target_kind)
finally:
    cap_rpi.release()
    zed.close()
    if PREVIEW:
        cv2.destroyAllWindows()
