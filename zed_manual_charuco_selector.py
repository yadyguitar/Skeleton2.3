import cv2
import json
import numpy as np
from pathlib import Path

try:
    import pyzed.sl as sl
except ImportError:
    sl = None


# =========================
# CONFIG
# =========================
# Usa "SVO" para .svo/.svo2 con el SDK de ZED.
# Usa "VIDEO" para .mp4/.avi/.mov con OpenCV.
INPUT_MODE = "SVO"

SVO_PATH = r"C:\Users\yadyg\OneDrive\Documentos\PHD_Codigo\2.3\intrinsics\zed.svo2"
VIDEO_PATH = r"C:\Users\yadyg\OneDrive\Documentos\PHD_Codigo\2.2\dataset_personal\rpi.mp4"

# Cambia a "RIGHT" cuando quieras sacar frames de la camara derecha.
# Esto solo aplica cuando INPUT_MODE = "SVO".
ZED_VIEW = "RIGHT"  # "LEFT" o "RIGHT"
SHOW_STEREO_COMPARE = False

SQUARES_X = 7
SQUARES_Y = 5
squareLength = 0.0845  # m
markerLength = 0.062  # m

jump = 1
min_charuco = 10

input_tag = ZED_VIEW.lower() if INPUT_MODE.upper() == "SVO" else Path(VIDEO_PATH).stem
OUT_DIR = Path(f"manual_selected_frames_{input_tag}")
OUT_DIR.mkdir(exist_ok=True)

DICT_CANDIDATES = [
    cv2.aruco.DICT_5X5_50,
    cv2.aruco.DICT_5X5_100,
    cv2.aruco.DICT_5X5_250,
    cv2.aruco.DICT_5X5_1000,
]


def zed_view_from_name(name):
    if sl is None:
        raise RuntimeError(
            "INPUT_MODE='SVO' requiere pyzed.sl. Instala el ZED SDK o cambia INPUT_MODE='VIDEO'."
        )
    name = name.upper().strip()
    if name == "LEFT":
        return sl.VIEW.LEFT
    if name == "RIGHT":
        return sl.VIEW.RIGHT
    raise ValueError('ZED_VIEW debe ser "LEFT" o "RIGHT"')


def open_zed_svo(svo_path):
    if sl is None:
        raise RuntimeError(
            "INPUT_MODE='SVO' requiere pyzed.sl. Instala el ZED SDK o cambia INPUT_MODE='VIDEO'."
        )

    init = sl.InitParameters()
    init.set_from_svo_file(str(svo_path))
    init.svo_real_time_mode = False
    init.coordinate_units = sl.UNIT.METER

    zed = sl.Camera()
    status = zed.open(init)
    if status != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"No pude abrir SVO/SVO2: {svo_path}. Error: {status}")

    runtime = sl.RuntimeParameters()
    return zed, runtime


def read_zed_frame(zed, runtime, frame_index, view):
    zed.set_svo_position(int(frame_index))
    status = zed.grab(runtime)
    if status != sl.ERROR_CODE.SUCCESS:
        return False, None

    mat = sl.Mat()
    zed.retrieve_image(mat, view)
    return zed_mat_to_bgr(mat)


def zed_mat_to_bgr(mat):
    frame = mat.get_data()

    # ZED normalmente entrega BGRA. OpenCV trabaja comodo en BGR.
    if frame.ndim == 3 and frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    elif frame.ndim == 3 and frame.shape[2] == 3:
        frame = frame.copy()
    else:
        return False, None

    return True, frame


def read_zed_stereo_frame(zed, runtime, frame_index):
    zed.set_svo_position(int(frame_index))
    status = zed.grab(runtime)
    if status != sl.ERROR_CODE.SUCCESS:
        return False, None, None

    left_mat = sl.Mat()
    right_mat = sl.Mat()
    zed.retrieve_image(left_mat, sl.VIEW.LEFT)
    zed.retrieve_image(right_mat, sl.VIEW.RIGHT)

    ok_left, left = zed_mat_to_bgr(left_mat)
    ok_right, right = zed_mat_to_bgr(right_mat)
    if not ok_left or not ok_right:
        return False, None, None
    return True, left, right


def open_video(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"No pude abrir el video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_value = float(cap.get(cv2.CAP_PROP_FPS))
    return cap, total, fps_value


def read_video_frame(cap, frame_index):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
    ok, frame = cap.read()
    if not ok or frame is None:
        return False, None
    return True, frame


def make_stereo_compare(left, right, selected_view):
    left_vis = left.copy()
    right_vis = right.copy()

    cv2.putText(left_vis, "sl.VIEW.LEFT", (25, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(right_vis, "sl.VIEW.RIGHT", (25, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3, cv2.LINE_AA)

    if selected_view.upper() == "LEFT":
        cv2.rectangle(left_vis, (0, 0), (left_vis.shape[1] - 1, left_vis.shape[0] - 1),
                      (0, 255, 0), 6)
    else:
        cv2.rectangle(right_vis, (0, 0), (right_vis.shape[1] - 1, right_vis.shape[0] - 1),
                      (0, 255, 0), 6)

    if left_vis.shape[:2] != right_vis.shape[:2]:
        right_vis = cv2.resize(right_vis, (left_vis.shape[1], left_vis.shape[0]))
    return np.hstack([left_vis, right_vis])


def pick_dictionary(gray):
    best = None
    best_count = -1
    for d in DICT_CANDIDATES:
        dictionary = cv2.aruco.getPredefinedDictionary(d)
        params = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(dictionary, params)
        corners, ids, _ = detector.detectMarkers(gray)
        count = 0 if ids is None else len(ids)
        if count > best_count:
            best_count = count
            best = d
    return best, best_count


def put_text(img, lines, x=20, y=30, line_h=26):
    for i, text in enumerate(lines):
        cv2.putText(
            img,
            text,
            (x, y + i * line_h),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )


def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# =========================
# Open input and init
# =========================
input_mode = INPUT_MODE.upper().strip()
zed = None
runtime = None
view = None
cap = None

if input_mode == "SVO":
    input_path = Path(SVO_PATH)
    if not input_path.exists():
        raise RuntimeError(f"No existe el archivo SVO/SVO2: {input_path}")

    view = zed_view_from_name(ZED_VIEW)
    zed, runtime = open_zed_svo(input_path)

    total_frames = int(zed.get_svo_number_of_frames())
    camera_info = zed.get_camera_information()
    fps = float(camera_info.camera_configuration.fps)

    ret, frame0 = read_zed_frame(zed, runtime, 0, view)
    if not ret:
        zed.close()
        raise RuntimeError("No pude leer el primer frame del SVO/SVO2.")

elif input_mode == "VIDEO":
    input_path = Path(VIDEO_PATH)
    if not input_path.exists():
        raise RuntimeError(f"No existe el video: {input_path}")

    cap, total_frames, fps = open_video(input_path)
    ret, frame0 = read_video_frame(cap, 0)
    if not ret:
        cap.release()
        raise RuntimeError("No pude leer el primer frame del video.")

else:
    raise ValueError('INPUT_MODE debe ser "SVO" o "VIDEO"')

gray0 = cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
best_dict, mk_count = pick_dictionary(gray0)
print(f"Modo de entrada: {input_mode}")
print(f"Archivo: {input_path}")
if input_mode == "SVO":
    print(f"Vista ZED: {ZED_VIEW}")
print(f"Diccionario elegido: {best_dict} (marcadores en 1er frame: {mk_count})")

dictionary = cv2.aruco.getPredefinedDictionary(best_dict)
params = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(dictionary, params)
board = cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), squareLength, markerLength, dictionary)

selected = set()
current = 0

print("Controles:")
print("  D = adelante por jump | A = atras por jump")
print("  1 = jump 1 | 6 = jump 10 | 0 = jump 60")
if input_mode == "SVO":
    print("  B = activar/desactivar comparacion LEFT/RIGHT")
print("  S = guardar si cumple Charuco | R = remover | ESC/Q = terminar")

cv2.namedWindow("Manual Charuco Selector ZED", cv2.WINDOW_NORMAL)

while True:
    current = max(0, min(current, total_frames - 1))

    compare_vis = None
    if input_mode == "SVO" and SHOW_STEREO_COMPARE:
        ret, left_frame, right_frame = read_zed_stereo_frame(zed, runtime, current)
        if not ret:
            print(f"No pude leer frame {current}")
            break
        frame = left_frame if ZED_VIEW.upper() == "LEFT" else right_frame
        compare_vis = make_stereo_compare(left_frame, right_frame, ZED_VIEW)
    else:
        if input_mode == "SVO":
            ret, frame = read_zed_frame(zed, runtime, current, view)
        else:
            ret, frame = read_video_frame(cap, current)
        if not ret:
            print(f"No pude leer frame {current}")
            break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    markerCorners, markerIds, rejected = detector.detectMarkers(gray)
    n_markers = 0 if markerIds is None else len(markerIds)

    charuco_ok = False
    n_charuco = 0
    charucoCorners = None
    charucoIds = None

    if markerIds is not None and len(markerIds) >= 4:
        cv2.aruco.refineDetectedMarkers(gray, board, markerCorners, markerIds, rejected)
        ok, charucoCorners, charucoIds = cv2.aruco.interpolateCornersCharuco(
            markerCorners, markerIds, gray, board
        )
        if ok and charucoIds is not None:
            n_charuco = len(charucoIds)
            charuco_ok = n_charuco >= min_charuco

    vis = frame.copy()

    if markerIds is not None and len(markerIds) > 0:
        cv2.aruco.drawDetectedMarkers(vis, markerCorners, markerIds)

    if charucoIds is not None and charucoCorners is not None:
        cv2.aruco.drawDetectedCornersCharuco(vis, charucoCorners, charucoIds, (0, 255, 0))

    t_sec = current / fps if fps and fps > 0 else 0.0
    is_sel = current in selected
    shp = sharpness(gray)

    lines = [
        f"{input_mode}: {input_path.name}" + (f" | view: {ZED_VIEW}" if input_mode == "SVO" else ""),
        f"Frame: {current}/{total_frames - 1}   time: {t_sec:.2f}s   jump: {jump}",
        f"Aruco markers: {n_markers} | Charuco corners: {n_charuco} (min {min_charuco}) OK: {charuco_ok}",
        f"Sharpness(LapVar): {shp:.1f}",
        f"Selected: {is_sel}   Total selected: {len(selected)}",
        "Keys: D/A move | 1=1 | 6=10 | 0=60 | B compare | S save | R remove | ESC/Q finish"
        if input_mode == "SVO"
        else "Keys: D/A move | 1=1 | 6=10 | 0=60 | S save | R remove | ESC/Q finish",
    ]
    put_text(vis, lines)

    cv2.imshow("Manual Charuco Selector ZED", vis)
    if compare_vis is not None:
        win = "ZED LEFT / RIGHT compare"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)   # hace la ventana redimensionable
        cv2.resizeWindow(win, 900, 600)           # tamaño que quieras
        cv2.imshow(win, compare_vis)
    key = cv2.waitKey(0) & 0xFF

    if key in (27, ord("q"), ord("Q")):
        break
    elif key in (ord("d"), ord("D")):
        current += jump
    elif key in (ord("a"), ord("A")):
        current -= jump
    elif key == ord("1"):
        jump = 1
        print("[JUMP] 1")
    elif key == ord("6"):
        jump = 10
        print("[JUMP] 10")
    elif key == ord("0"):
        jump = 60
        print("[JUMP] 60")
    elif input_mode == "SVO" and key in (ord("b"), ord("B")):
        SHOW_STEREO_COMPARE = not SHOW_STEREO_COMPARE
        print(f"[COMPARE] SHOW_STEREO_COMPARE = {SHOW_STEREO_COMPARE}")
        if not SHOW_STEREO_COMPARE:
            cv2.destroyWindow("ZED LEFT / RIGHT compare")
    elif key in (ord("s"), ord("S")):
        if charuco_ok:
            selected.add(current)
            print(f"[SAVE] frame {current} (markers={n_markers}, charuco={n_charuco}, sharp={shp:.1f})")
        else:
            print(f"[NO SAVE] frame {current} no cumple (markers={n_markers}, charuco={n_charuco}, sharp={shp:.1f})")
        current += jump
    elif key in (ord("r"), ord("R")):
        if current in selected:
            selected.remove(current)
            print(f"[REMOVE] frame {current}")
        else:
            print(f"[REMOVE] frame {current} no estaba seleccionado")

cv2.destroyAllWindows()

selected_list = sorted(list(selected))
print("\n=== SELECCION FINAL ===")
print(selected_list)

saved = []
for rank, idx in enumerate(selected_list, start=1):
    if input_mode == "SVO":
        ret, frame = read_zed_frame(zed, runtime, idx, view)
    else:
        ret, frame = read_video_frame(cap, idx)
    if not ret:
        continue
    prefix = ZED_VIEW.lower() if input_mode == "SVO" else input_path.stem
    out_path = OUT_DIR / f"{prefix}_frame_{idx:06d}.png"
    cv2.imwrite(str(out_path), frame)
    saved.append({"frame_index": idx, "file": str(out_path)})

if zed is not None:
    zed.close()
if cap is not None:
    cap.release()

report = {
    "input_mode": input_mode,
    "input_file": str(input_path),
    "zed_view": ZED_VIEW if input_mode == "SVO" else None,
    "fps": fps,
    "jump": jump,
    "min_charuco": min_charuco,
    "dict_used": int(best_dict),
    "board": {
        "squaresX": SQUARES_X,
        "squaresY": SQUARES_Y,
        "squareLength_m": squareLength,
        "markerLength_m": markerLength,
    },
    "selected_frames": saved,
}

Path(OUT_DIR / "manual_selection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"\nGuarde {len(saved)} frames en {OUT_DIR}")
print(f"Reporte: {OUT_DIR / 'manual_selection.json'}")
