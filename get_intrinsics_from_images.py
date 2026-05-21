import cv2
import numpy as np
import json
from pathlib import Path

# =========================
# CONFIG
# =========================
CAMERA_NAME = "right"  # para nombrar el output, no afecta la calibración
SEL_JSON = Path(r"C:\Users\yadyg\OneDrive\Documentos\PHD_Codigo\2.3\manual_selected_frames_right\manual_selection.json")
OUTPUT_JSON = Path(r"C:\Users\yadyg\OneDrive\Documentos\PHD_Codigo\2.3\intrinsics\intrinsics_" + CAMERA_NAME + ".json")
    
# Prueba varios alpha para undistort
ALPHAS = [0.0, 0.2, 0.5, 1.0]

# Wide: modelos más flexibles
USE_RATIONAL = True
USE_THIN_PRISM = True
USE_TILTED = True

MIN_CHARUCO = 14  # si tus frames son muy buenos, sube a 12–16

DICT_CANDIDATES = [
    cv2.aruco.DICT_5X5_50,
    cv2.aruco.DICT_5X5_100,
    cv2.aruco.DICT_5X5_250,
    cv2.aruco.DICT_5X5_1000,
]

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
    return best

# =========================
# Load selection
# =========================
if not SEL_JSON.exists():
    raise RuntimeError(f"No encontré {SEL_JSON}. ¿Está bien la ruta?")

sel = json.loads(SEL_JSON.read_text(encoding="utf-8"))
board_cfg = sel["board"]

SQUARES_X = int(board_cfg["squaresX"])
SQUARES_Y = int(board_cfg["squaresY"])
squareLength = float(board_cfg["squareLength_m"])
markerLength = float(board_cfg["markerLength_m"])

frames = sel["selected_frames"]
if not frames:
    raise RuntimeError("No hay frames seleccionados en manual_selection.json")

print(f"Archivo de seleccion: {SEL_JSON}", flush=True)
print(f"Imagenes seleccionadas en JSON: {len(frames)}", flush=True)

# =========================
# Read first image
# =========================
img0 = cv2.imread(frames[0]["file"])
if img0 is None:
    raise RuntimeError(f"No pude leer la imagen: {frames[0]['file']}")
gray0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY)
img_size = (gray0.shape[1], gray0.shape[0])  # (w,h)

# Dict + detector
best_dict = pick_dictionary(gray0)
dictionary = cv2.aruco.getPredefinedDictionary(best_dict)
params = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(dictionary, params)

board = cv2.aruco.CharucoBoard((SQUARES_X, SQUARES_Y), squareLength, markerLength, dictionary)

# =========================
# Collect detections
# =========================
all_charuco_corners = []
all_charuco_ids = []
used_files = []

for i, item in enumerate(frames, start=1):
    if i == 1 or i % 10 == 0 or i == len(frames):
        print(f"[DETECT] {i}/{len(frames)}", flush=True)

    p = item["file"]
    img = cv2.imread(p)
    if img is None:
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    markerCorners, markerIds, rejected = detector.detectMarkers(gray)
    if markerIds is None or len(markerIds) < 4:
        continue

    cv2.aruco.refineDetectedMarkers(gray, board, markerCorners, markerIds, rejected)

    ok, charucoCorners, charucoIds = cv2.aruco.interpolateCornersCharuco(
        markerCorners, markerIds, gray, board
    )
    if not ok or charucoCorners is None or charucoIds is None:
        continue

    if len(charucoIds) < MIN_CHARUCO:
        continue

    all_charuco_corners.append(charucoCorners)
    all_charuco_ids.append(charucoIds)
    used_files.append(p)

print(f"Frames seleccionados: {len(frames)}", flush=True)
print(f"Frames utiles para calibrar: {len(used_files)}", flush=True)
if len(used_files) < 10:
    raise RuntimeError("Muy pocos frames útiles. Selecciona más (mejor variedad en bordes).")

# =========================
# Calibrate with stronger models
# =========================
flags = 0
if USE_RATIONAL:
    flags |= cv2.CALIB_RATIONAL_MODEL
if USE_THIN_PRISM:
    flags |= cv2.CALIB_THIN_PRISM_MODEL
if USE_TILTED:
    flags |= cv2.CALIB_TILTED_MODEL

# dist coeff length:
# - standard: 5
# - rational: 8
# - thin prism + tilted puede extender más (OpenCV manejará, pero damos un vector amplio)
dist_init = np.zeros((14, 1), dtype=np.float64)  # suficientemente grande para varios modelos
K_init = np.eye(3, dtype=np.float64)

print("[CALIB] Iniciando calibrateCameraCharuco...", flush=True)
reproj_err, K, dist, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
    charucoCorners=all_charuco_corners,
    charucoIds=all_charuco_ids,
    board=board,
    imageSize=img_size,
    cameraMatrix=K_init,
    distCoeffs=dist_init,
    flags=flags
)
print("[CALIB] Terminó calibrateCameraCharuco.", flush=True)

print("\n=== CALIBRACION ===")
print("Reprojection error:", reproj_err)
print("K:\n", K)
print("dist (raw):\n", dist.ravel())

# Guardar
out = {
    "image_size": {"width": img_size[0], "height": img_size[1]},
    "K": K.tolist(),
    "dist": dist.ravel().tolist(),
    "reprojection_error": float(reproj_err),
    "flags": {
        "rational": USE_RATIONAL,
        "thin_prism": USE_THIN_PRISM,
        "tilted": USE_TILTED,
    },
    "board": {
        "squaresX": SQUARES_X,
        "squaresY": SQUARES_Y,
        "squareLength_m": squareLength,
        "markerLength_m": markerLength,
        "dict_used": int(best_dict),
    },
    "used_images": used_files
}
OUTPUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
print(f"\nGuardado en: {OUTPUT_JSON}", flush=True)

# =========================
# Undistort previews with different alpha
# =========================
test = cv2.imread(used_files[0])
if test is None:
    raise RuntimeError("No pude cargar imagen de prueba para undistort.")

for a in ALPHAS:
    newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, img_size, a, img_size)
    und = cv2.undistort(test, K, dist, None, newK)
    cv2.imshow(f"Undistort alpha={a}", und)

cv2.imshow("Original", test)
print("Mostrando previews de undistort. Presiona cualquier tecla en una ventana para cerrar.", flush=True)
cv2.waitKey(0)
cv2.destroyAllWindows()
