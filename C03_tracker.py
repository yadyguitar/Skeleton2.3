"""
C03_tracker.py
==============
Motor de seguimiento corpóreo 3D con sistema Ox/Ax de clasificación.

Arquitectura
------------
Cada joint, en cada frame, se clasifica en dos dimensiones independientes:

  Nivel de observación (O):
    O2 — triangulado desde ≥2 cámaras (observación directa de alta calidad)
    O1 — detectado en exactamente 1 cámara (rayo 3D disponible, no profundidad)
    O0 — no detectado en ninguna cámara

  Nivel de ancla (A):
    A2 — hay un par valido de anclas O2 directas definido en ANCHOR_RULES["pairs"]
    A1 — hay una ancla O2 directa, pero no hay par A2 completo
    A0 — sin vecinos válidos

Las 6 estrategias de inferencia resultantes:

  O2·A*  → triangulación directa HS+DLT   (ya hecho en C01)
  O1·A2  → cono/rayo de observacion + circulo anatomico definido por 2 anclas;
            fallback a 1 esfera
            si no hay par definido en ANCHOR_RULES
  O1·A1  → cono de incertidumbre de proyección + esfera anatómica; se elige
            el punto factible que minimiza Kalman, dirección previa, profundidad
            y aceleración temporal
  O0·A2  → predicción Kalman + intersección de 2 esferas anatómicas
  O0·A1  → predicción Kalman + restricción suave de longitud ósea (ancla A1)
  O0·A0  → predicción Kalman pura (sin corrección geométrica)

Regla anti-circularidad (disponible, desactivada temporalmente):
  Un joint inferido (no O2 directo) NO puede ser ancla A2 para el joint del
  que depende su inferencia. Se rastrea mediante un campo `provenance` en
  JointState. El bloque de re-clasificacion posterior esta comentado/desactivado
  de momento para depurar primero las reglas explicitas de ANCHOR_RULES.

Paso 8.5 — Optimizador IK final:
  Después de inferir todas las posiciones O/A, se ajusta la pose completa con
  least_squares usando fidelidad a la observación, longitudes antropométricas,
  rangos articulares y dirección corporal aproximada. El objetivo es producir
  una pose 3D natural sin perder trazabilidad metodológica.

Uso como módulo:
    from C03_tracker import BodyTracker

Uso como script de prueba con videos reales:
    python C03_tracker.py \\
        --calib calibration.json \\
        --anthro anthropometrics.json \\
        --cams TC_S1_walking1_cam1.mp4 TC_S1_walking1_cam2.mp4 TC_S1_walking1_cam3.mp4 \\
        --cam-ids 0 1 2 \\
        --openpose C:\\openpose\\models \\
        --fps 30
"""

from __future__ import annotations

import json
import argparse
import cv2
import numpy as np
from dataclasses import dataclass, field
from enum import IntEnum
from itertools import combinations
from pathlib import Path
from typing import Optional
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares

from C00_calibration import as_opencv_distortion
from C01_anthropometrics import (
    BONES,
    NUM_JOINTS,
    JOINT_NAMES,
    build_neighbor_map,
    bone_key,
    build_openpose_wrapper,
    detect_pose,
    triangulate_joint_hs_dlt,
    compute_reprojection_error,
)
from C02_kalman_init import (
    KalmanRig,
    load_kalman_rig_from_files,
    ACTIVE_JOINTS,
    DEFAULT_MAX_SPEED_MS,
)


# =============================================================================
# Constantes globales
# =============================================================================

# Confianza minima de OpenPose para considerar un joint detectado.
DEFAULT_CONF_THRESH: float = 0.75

# Error de reproyeccion maximo para aceptar una triangulacion O2.
DEFAULT_MAX_REPROJ_PX: float = 15.0

# Tolerancia relativa para la restriccion de longitud osea post-inferencia.
# Un hueso cuya longitud actual este dentro de [L*(1-tol), L*(1+tol)] no se toca.
DEFAULT_BONE_TOL: float = 0.10   # +/-15 %

# Numero de iteraciones del paso de restriccion osea (converge en 2-3 pasadas).
BONE_ENFORCE_ITERS: int = 2

# Optimizador IK final. Ajusta la pose completa despues de las estrategias O/A.
DEFAULT_POSE_IK_ENABLED: bool = False
DEFAULT_POSE_IK_MAX_NFEV: int = 25

# Umbrales de estabilidad para O1.A2 con circulo anatomico + rayo.
O1A2_RAY_PLANE_QUALITY_MIN: float = 0.08
O1A2_SIGN_EPS: float = 1e-6
O1A2_CIRCLE_RADIUS_EPS: float = 1e-6
O1A2_LOW_CONF_R_SCALE: float = 4.0
O1A1_REPROJ_WEIGHT_PX: float = 5.0
O1A1_COST_WEIGHT_M: float = 0.03
O1A1_STABLE_WEIGHT_DECAY_PER_FRAME: float = 0.01
O1A1_BONE_TOLERANCE_M: float = 0.02
O1A1_KALMAN_UPDATE_MAX_ERROR_M: float = 0.15
O1A1_CONE_RMS_PX: float = 3.0
O1A1_CONE_SIGMA_SCALE: float = 2.0
O1A1_CONE_MIN_HALF_ANGLE_DEG: float = 0.35
O1A1_CONE_MAX_HALF_ANGLE_DEG: float = 4.0
O1A1_SPHERE_SAMPLES: int = 1800
O1A1_USE_KALMAN_ENERGY: bool = True
O1A1_USE_ACC_ENERGY: bool = False
O1A1_SIGMA_K_M: float = 0.055
O1A1_SIGMA_Z_M: float = 0.030
O1A1_SIGMA_ACC_M: float = 0.080
O1A1_TEMPORAL_QUALITY_MIN: float = 0.60
O1A1_ALPHA_Z: float = 1.0
O1A1_ALPHA_ACC: float = 0.35

# Energia O1.A1 con mascara/reproyeccion. Cada sigma normaliza unidades distintas.
SIGMA_COV: float = 0.10
SIGMA_COV_ELBOW_WRIST: float = 0.05
SIGMA_CONE_MIN_RAD: float = np.deg2rad(0.35)
SIGMA_BONE_M: float = 0.05
SIGMA_DIR: float = 0.02
SIGMA_TEMP_M: float = 0.05
SIGMA_REPROJ_PX: float = 8.0
SIGMA_LAST_EP: float = 5.0
ANGLE_FK_KALMAN_Q: float = 0.08
ANGLE_FK_KALMAN_R: float = 0.10
ANGLE_FK_ONE_EURO_MIN_CUTOFF: float = 1.6
ANGLE_FK_ONE_EURO_BETA: float = 0.12
O1A1_MAX_ACCEPTED_EP: float = 5.0
O1A1_MASK_SEGMENT_SAMPLES: int = 3
O1A1_MASK_SPHERE_SAMPLES: int = 100
O1A1_LM_STARTS: int = 10
O1A1_LM_MAX_NFEV: int = 45
O1A1_CYLINDER_MIN_RADIUS_M: float = 0.06
O1A1_CYLINDER_MIN_RADIUS_FRAC: float = 0.35

O1A1_SIGMA_ACC_BY_JOINT: dict[int, float] = {
    0: 0.060,    # Nose
    17: 0.055,   # REar
    18: 0.055,   # LEar
    2: 0.055,    # RShoulder
    5: 0.055,    # LShoulder
    9: 0.060,    # RHip
    12: 0.060,   # LHip
    3: 0.090,    # RElbow
    6: 0.090,    # LElbow
    4: 0.120,    # RWrist
    7: 0.120,    # LWrist
    10: 0.095,   # RKnee
    13: 0.095,   # LKnee
    11: 0.145,   # RAnkle
    14: 0.145,   # LAnkle
    22: 0.190,   # RBigToe
    19: 0.190,   # LBigToe
    24: 0.175,   # RHeel
    21: 0.175,   # LHeel
}

# Indices de joints activos ordenados (para iterar consistentemente).
ACTIVE_JOINTS_SORTED: list[int] = sorted(ACTIVE_JOINTS)


# =============================================================================
# Reglas de ancla explícitas por joint (para O1·A2 con dos esferas)
# =============================================================================
#
# "anchors": anclas permitidas para clasificar A1/A2
# "pairs"  : lista ordenada de pares preferidos (primero = mayor prioridad)
#
# Si un joint no aparece aqui, no recibe anclas automaticamente desde BONES.

ANCHOR_RULES: dict[int, dict] = {
    # Cabeza
    0:  {"anchors": [17, 18],       "pairs": [(17, 18)]},   # Nose
    17: {"anchors": [0,18],        "pairs": [(0, 18)]},    # REar
    18: {"anchors": [0,17],        "pairs": [(0, 17)]},    # LEar

    # Hombros
    2:  {"anchors": [5, 3],     "pairs": [(5, 3)]},     # RShoulder
    5:  {"anchors": [2, 6],    "pairs": [(2, 6)]},    # LShoulder

    # Brazos
    3:  {"anchors": [2, 4],         "pairs": [(2, 4)]},     # RElbow
    4:  {"anchors": [3],         "pairs": []},           # RWrist
    6:  {"anchors": [5, 7],         "pairs": [(5, 7)]},     # LElbow
    7:  {"anchors": [6],         "pairs": []},           # LWrist

    # Caderas
    9:  {"anchors": [ 12,10],    "pairs": [(12,10)]},   # RHip
    12: {"anchors": [ 9,13],     "pairs": [(9, 13)]},    # LHip

    # Rodillas
    10: {"anchors": [9, 11],        "pairs": [(9, 11)]},    # RKnee
    13: {"anchors": [12, 14],       "pairs": [(12, 14)]},   # LKnee

    # Tobillos
    11: {"anchors": [10, 22, 24],   "pairs": [(10, 22), (10, 24)]},  # RAnkle
    14: {"anchors": [13, 19, 21],   "pairs": [(13, 19), (13, 21)]},  # LAnkle

    # Pies
    22: {"anchors": [11],       "pairs": []},   # RBigToe
    24: {"anchors": [11],       "pairs": []},   # RHeel
    19: {"anchors": [14],       "pairs": []},   # LBigToe
    21: {"anchors": [14],       "pairs": []},   # LHeel
}

WRIST_ELBOW_ANCHORS: dict[int, int] = {
    4: 3,  # RWrist -> RElbow
    7: 6,  # LWrist -> LElbow
}


# Cadenas cinematicas activas usadas por el optimizador IK final.
# Los nodos "pelvis" y "torso" son centros virtuales calculados desde
# RHip/LHip y RShoulder/LShoulder; no se agregan joints BODY_25 nuevos.
KINEMATIC_CHAINS: dict[str, tuple[int, ...]] = {
    "right_arm": (2, 3, 4),       # RShoulder -> RElbow -> RWrist
    "left_arm":  (5, 6, 7),       # LShoulder -> LElbow -> LWrist
    "right_leg": (9, 10, 11),     # RHip -> RKnee -> RAnkle
    "left_leg":  (12, 13, 14),    # LHip -> LKnee -> LAnkle
    "right_foot": (10, 11, 22),   # RKnee -> RAnkle -> RBigToe
    "left_foot":  (13, 14, 19),   # LKnee -> LAnkle -> LBigToe
    "head": (17, 0, 18),          # REar/Nose/LEar triangle
}


# Restricciones angulares en coordenadas cartesianas.
# angle_deg es el angulo interior formado por (proximal - joint - distal).
# Para codo/rodilla: full extension ~= 180 deg; flexion alta baja el angulo.
JOINT_ANGLE_LIMITS_DEG: tuple[dict, ...] = (
    {"name": "R_elbow", "triplet": (2, 3, 4), "min": 30.0, "max": 180.0},
    {"name": "L_elbow", "triplet": (5, 6, 7), "min": 30.0, "max": 180.0},
    {"name": "R_knee",  "triplet": (9, 10, 11), "min": 35.0, "max": 180.0},
    {"name": "L_knee",  "triplet": (12, 13, 14), "min": 35.0, "max": 180.0},
    {"name": "R_hip",   "triplet": (2, 9, 10), "min": 45.0, "max": 180.0},
    {"name": "L_hip",   "triplet": (5, 12, 13), "min": 45.0, "max": 180.0},
    {"name": "R_ankle", "triplet": (10, 11, 22), "min": 65.0, "max": 140.0},
    {"name": "L_ankle", "triplet": (13, 14, 19), "min": 65.0, "max": 140.0},
)


# =============================================================================
# Enumeraciones de clasificacion
# =============================================================================

class ObsLevel(IntEnum):
    O0 = 0   # no detectado
    O1 = 1   # 1 camara (rayo disponible)
    O2 = 2   # >=2 camaras (triangulado)


class AnchorLevel(IntEnum):
    A0 = 0   # sin vecinos validos
    A1 = 1   # una ancla O2 directa
    A2 = 2   # par de anclas O2 directas


# =============================================================================
# Estado por joint
# =============================================================================

@dataclass
class JointState:
    """
    Estado de un joint para el frame actual.

    Campos computados durante process_frame():
        obs_level        : nivel de observacion (O0/O1/O2)
        anchor_level     : nivel de ancla (A0/A1/A2)
        position         : posicion 3D estimada final (m); NaN si no disponible
        obs_3d           : posicion triangulada (O2) o NaN
        ray_origin       : origen del rayo de camara (O1); None si O0/O2
        ray_dir          : direccion unitaria del rayo (O1); None si O0/O2
        obs_conf         : confianza OpenPose asociada a la observacion actual
        reproj_error     : error de reproyeccion de la triangulacion O2 (px); NaN si no O2
        provenance       : joint_id(s) del ancla usada; None, int, o (int, int)
        strategy_key     : estrategia usada para inferir/pintar este frame
        strategy_anchor  : ancla(s) usadas realmente por esa estrategia
        frames_stable    : frames consecutivos con Kalman inicializado
        last_triangulated_position: ultima posicion O2 aceptada para memoria temporal
        o1a1_temporal_position: referencia temporal actualizada por O1.A1
        o1a1_previous_position: posicion aceptada anterior para aceleracion
        o1a1_previous2_position: posicion aceptada dos frames atras
        o1a1_previous_anchor_position: ancla anterior usada por O1.A1
        frames_since_triangulated: frames transcurridos desde la ultima O2
        best_anchor      : mejor ancla O2 individual (compatibilidad y fallback)
        anchor_candidates: todos los joints O2 disponibles para este joint
        best_anchor_pair : par (a, b) de anclas strong preferido si ambas son A2
        obs_uv           : keypoint 2D observado usado para O1
        ray_camera_id    : indice/id de camara usada para O1
        ray_cone_half_angle_rad: apertura del cono de incertidumbre O1
        o1a2_sign_memory : signo estable persistente para resolver ambiguedad O1.A2
        o1a2_sign_current: signo calculado en el frame actual
        o1a2_sign_previous: signo estable disponible antes de inferir el frame
        o1a2_geometry_quality: |dot(ray_dir, normal_circulo)|, 1 = perpendicular
        o1a2_used_sign   : True si el desempate uso o1a2_sign_memory
        o1a2_used_fallback: True si no se pudo usar interseccion/signo estable
        o1a1_metrics     : diagnostico del optimizador O1.A1, si se uso
        o1a1_last_ep     : ultimo costo E(p) aceptado para modular terminos temporales
        o1a1_unreliable  : True si O1.A1 se rechazo por E(p) alto
    """
    joint_id:          int
    obs_level:         ObsLevel    = ObsLevel.O0
    anchor_level:      AnchorLevel = AnchorLevel.A0
    position:          np.ndarray  = field(default_factory=lambda: np.full(3, np.nan))
    obs_3d:            np.ndarray  = field(default_factory=lambda: np.full(3, np.nan))
    ray_origin:        Optional[np.ndarray] = None
    ray_dir:           Optional[np.ndarray] = None
    obs_conf:          float = np.nan
    reproj_error:      float = np.nan
    triangulation_angle_deg: float = np.nan
    provenance:        object = None         # None | int | (int, int)
    strategy_key:      Optional[str] = None
    strategy_anchor:   object = None
    frames_stable:     int = 0
    last_triangulated_position: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    o1a1_temporal_position: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    o1a1_previous_position: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    o1a1_previous2_position: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    o1a1_previous_anchor_position: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    o1a1_previous_quality: float = 0.0
    o1a1_previous2_quality: float = 0.0
    frames_since_triangulated: Optional[int] = None
    best_anchor:       Optional[int] = None
    anchor_candidates: list = field(default_factory=list)   # list[int] -- todos los A2
    best_anchor_pair:  Optional[tuple] = None               # (int, int) o None
    obs_uv:            np.ndarray = field(default_factory=lambda: np.full(2, np.nan))
    ray_camera_id:     Optional[int] = None
    ray_cone_half_angle_rad: float = np.nan
    o1a2_sign_memory:  Optional[int] = None
    o1a2_sign_current: Optional[int] = None
    o1a2_sign_previous: Optional[int] = None
    o1a2_geometry_quality: float = np.nan
    o1a2_used_sign: bool = False
    o1a2_used_fallback: bool = False
    o1a2_low_confidence: bool = False
    o1a2_debug_reason: str = ""
    o1a1_metrics: dict = field(default_factory=dict)
    o1a1_last_ep: float = 0.0
    o1a1_unreliable: bool = False

    def reset_frame(self):
        """Limpia campos que se recalculan en cada frame."""
        self.obs_level        = ObsLevel.O0
        self.anchor_level     = AnchorLevel.A0
        self.obs_3d           = np.full(3, np.nan)
        self.ray_origin       = None
        self.ray_dir          = None
        self.ray_camera_id    = None
        self.ray_cone_half_angle_rad = np.nan
        self.obs_conf         = np.nan
        self.reproj_error     = np.nan
        self.triangulation_angle_deg = np.nan
        self.provenance       = None
        self.strategy_key     = None
        self.strategy_anchor  = None
        self.best_anchor      = None
        self.anchor_candidates = []
        self.best_anchor_pair = None
        self.obs_uv           = np.full(2, np.nan)
        self.o1a2_sign_current = None
        self.o1a2_sign_previous = self.o1a2_sign_memory
        self.o1a2_geometry_quality = np.nan
        self.o1a2_used_sign = False
        self.o1a2_used_fallback = False
        self.o1a2_low_confidence = False
        self.o1a2_debug_reason = ""
        self.o1a1_metrics = {}
        self.o1a1_unreliable = False
        # position, frames_stable y memoria triangulada se mantienen del frame anterior
        # o1a2_sign_memory tambien se mantiene como historial estable


@dataclass
class PoseIKConfig:
    """
    Configuracion del optimizador IK final.

    Las sigmas estan en metros o grados y funcionan como tolerancias blandas:
    menor sigma = restriccion mas fuerte.
    """
    enabled: bool = DEFAULT_POSE_IK_ENABLED
    max_nfev: int = DEFAULT_POSE_IK_MAX_NFEV
    data_sigma_o2_m: float = 0.018
    data_sigma_o1_m: float = 0.045
    data_sigma_o0_m: float = 0.080
    bone_sigma_ratio: float = 0.025
    min_bone_sigma_m: float = 0.008
    angle_sigma_deg: float = 5.0
    direction_sigma_m: float = 0.035
    foot_yaw_sigma_deg: float = 5.0
    foot_max_yaw_deg: float = 50.0
    torso_sigma_deg: float = 5.0
    robust_loss: str = "soft_l1"


# =============================================================================
# Primitivas geometricas
# =============================================================================

def camera_ray(cam_P: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Calcula el rayo 3D que pasa por un pixel (u, v) de una camara.

    Parametros
    ----------
    cam_P : (3, 4) matriz de proyeccion
    uv    : (2,) coordenadas de pixel (u, v)

    Devuelve
    --------
    origin    : (3,) centro optico de la camara (en metros, sistema mundo)
    direction : (3,) vector unitario en direccion del rayo
    """
    M   = cam_P[:, :3]
    p4  = cam_P[:, 3]
    origin = -np.linalg.inv(M) @ p4

    uvh = np.array([uv[0], uv[1], 1.0])
    direction = np.linalg.inv(M) @ uvh
    direction = direction / np.linalg.norm(direction)

    return origin, direction


def point_on_ray_closest_to_sphere(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    sphere_center: np.ndarray,
    sphere_radius: float,
    prediction: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Resuelve la interseccion entre un rayo y una esfera.

    Casos:
      - 0 intersecciones validas sobre el rayo: devuelve el punto del rayo mas
        cercano a la esfera.
      - 1 interseccion valida: devuelve esa interseccion.
      - 2 intersecciones validas: devuelve la mas cercana a prediction. Si no
        hay prediction valida, usa la interseccion mas cercana al origen del rayo.

    Parametros
    ----------
    ray_origin    : (3,) origen del rayo
    ray_dir       : (3,) direccion unitaria del rayo
    sphere_center : (3,) centro de la esfera (posicion del joint ancla)
    sphere_radius : float radio de la esfera (longitud osea esperada)
    prediction    : (3,) referencia opcional para elegir entre 2 cruces

    Devuelve
    --------
    (3,) punto estimado del joint en el rayo
    """
    ro = np.asarray(ray_origin, dtype=float)
    rd = np.asarray(ray_dir, dtype=float)
    center = np.asarray(sphere_center, dtype=float)

    rd_norm = np.linalg.norm(rd)
    if rd_norm < 1e-12:
        return ro.copy()
    rd = rd / rd_norm

    # Resolver ||ro + t*rd - center||^2 = radius^2, con t >= 0.
    oc = ro - center
    b = 2.0 * np.dot(rd, oc)
    c = np.dot(oc, oc) - sphere_radius**2
    disc = b*b - 4.0*c

    EPS = 1e-9
    valid_t: list[float] = []
    if disc >= -EPS:
        if abs(disc) <= EPS:
            roots = [-0.5 * b]
        else:
            sqrt_disc = np.sqrt(disc)
            roots = [(-b - sqrt_disc) / 2.0, (-b + sqrt_disc) / 2.0]
        valid_t = sorted(t for t in roots if t >= 0.0)

    if not valid_t:
        t_closest = max(np.dot(center - ro, rd), 0.0)
        return ro + t_closest * rd

    if len(valid_t) == 1:
        return ro + valid_t[0] * rd

    points = [ro + t * rd for t in valid_t[:2]]
    if prediction is not None and np.all(np.isfinite(prediction)):
        ref = np.asarray(prediction, dtype=float)
        return min(points, key=lambda p: np.linalg.norm(p - ref))

    return points[0]


def _normalize_ray(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Normaliza defensivamente un rayo 3D."""
    ro = np.asarray(ray_origin, dtype=float).reshape(3)
    rd = np.asarray(ray_dir, dtype=float).reshape(3)
    rd_norm = float(np.linalg.norm(rd))
    if rd_norm < 1e-12:
        return ro, np.array([1.0, 0.0, 0.0]), False
    return ro, rd / rd_norm, True


def _project_to_ray(point: np.ndarray, ray_origin: np.ndarray, ray_dir: np.ndarray) -> np.ndarray:
    """Proyeccion ortogonal de un punto al rayo semi-infinito."""
    t = max(float(np.dot(point - ray_origin, ray_dir)), 0.0)
    return ray_origin + t * ray_dir


def cone_half_angle_from_camera(
    cam,
    rms_px: float = O1A1_CONE_RMS_PX,
    sigma_scale: float = O1A1_CONE_SIGMA_SCALE,
) -> float:
    """
    Convierte RMS de calibracion en apertura angular del cono O1.

    Prioridad:
      1. RMS/error guardado en la camara.
      2. rms_px recibido como fallback, normalmente el reproj promedio del
         modelo antropometrico.
      3. O1A1_CONE_RMS_PX.
    """
    cam_rms = rms_px if np.isfinite(rms_px) and rms_px > 0.0 else O1A1_CONE_RMS_PX
    for attr in (
        "calibration_rms_px",
        "rms_px",
        "mean_reprojection_error_px",
        "reprojection_error_px",
        "avg_reprojection_error_px",
        "reproj_error_px",
    ):
        val = getattr(cam, attr, None)
        if val is not None and np.isfinite(val):
            cam_rms = float(val)
            break

    K = getattr(cam, "K", None)
    if K is not None:
        focal_px = float(np.mean([K[0, 0], K[1, 1]]))
    else:
        focal_px = 1200.0
    focal_px = max(focal_px, 1.0)

    angle = float(np.arctan((sigma_scale * cam_rms) / focal_px))
    return float(np.clip(
        angle,
        np.deg2rad(O1A1_CONE_MIN_HALF_ANGLE_DEG),
        np.deg2rad(O1A1_CONE_MAX_HALF_ANGLE_DEG),
    ))


def _fibonacci_sphere_directions(n: int) -> np.ndarray:
    """Muestra deterministica y casi uniforme de direcciones unitarias."""
    n = max(int(n), 16)
    i = np.arange(n, dtype=float)
    z = 1.0 - 2.0 * (i + 0.5) / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z*z))
    theta = np.pi * (3.0 - np.sqrt(5.0)) * i
    return np.column_stack((r * np.cos(theta), r * np.sin(theta), z))


def _orthonormal_basis_from_axis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axis = np.asarray(axis, dtype=float).reshape(3)
    helper = np.array([0.0, 1.0, 0.0]) if abs(axis[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(axis, helper)
    u /= max(float(np.linalg.norm(u)), 1e-12)
    v = np.cross(axis, u)
    v /= max(float(np.linalg.norm(v)), 1e-12)
    return u, v


def _cone_directions(axis: np.ndarray, half_angle: float, n: int) -> np.ndarray:
    """Muestra direcciones dentro de un cono alrededor de axis."""
    axis = np.asarray(axis, dtype=float).reshape(3)
    axis /= max(float(np.linalg.norm(axis)), 1e-12)
    n = max(int(n), 1)
    if n == 1 or half_angle <= 1e-9:
        return axis.reshape(1, 3)

    u, v = _orthonormal_basis_from_axis(axis)
    i = np.arange(n - 1, dtype=float)
    # Disco uniforme en angulo solido aproximado: radio angular proporcional a sqrt.
    r = np.sqrt((i + 0.5) / max(n - 1, 1)) * np.tan(half_angle)
    theta = np.pi * (3.0 - np.sqrt(5.0)) * i
    dirs = axis[None, :] + (r * np.cos(theta))[:, None] * u + (r * np.sin(theta))[:, None] * v
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
    return np.vstack([axis, dirs])


def o1a1_cylinder_search_radius(
    anchor: np.ndarray,
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    bone_length: float,
    half_angle: Optional[float] = None,
) -> tuple[float, float, np.ndarray]:
    """Radio del cilindro O1.A1 con piso minimo proporcional al hueso."""
    anchor = np.asarray(anchor, dtype=float).reshape(3)
    ro, rd, ray_ok = _normalize_ray(ray_origin, ray_dir)
    if not ray_ok:
        return np.nan, 0.0, anchor.copy()

    L = float(max(bone_length, 1e-6))
    t_anchor = max(float(np.dot(anchor - ro, rd)), 0.0)
    ray_foot = ro + t_anchor * rd
    geometric_radius = float(np.linalg.norm(anchor - ray_foot))
    if half_angle is None or not np.isfinite(half_angle):
        half_angle = np.deg2rad(O1A1_CONE_MIN_HALF_ANGLE_DEG)
    cone_radius = abs(t_anchor) * np.tan(max(float(half_angle), np.deg2rad(0.35)))
    min_radius = max(
        O1A1_CYLINDER_MIN_RADIUS_M,
        O1A1_CYLINDER_MIN_RADIUS_FRAC * L,
    )
    return max(geometric_radius, cone_radius, min_radius), t_anchor, ray_foot


def cone_sphere_shell_candidates(
    anchor: np.ndarray,
    bone_length: float,
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    half_angle: float,
    n_cone_dirs: int,
    previous_position: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, str]:
    """
    Genera semillas LM sobre la superficie de la esfera anatomica dentro del
    volumen de interseccion con el cilindro del rayo.

    El cilindro tiene eje en el rayo observado y radio igual a la distancia
    minima entre el rayo y el ancla. Se proponen puntos aleatorios sobre la
    superficie de la esfera ||p-anchor||=L que caen dentro de ese cilindro.
    """
    anchor = np.asarray(anchor, dtype=float).reshape(3)
    ro, rd, ray_ok = _normalize_ray(ray_origin, ray_dir)
    if not ray_ok:
        return np.empty((0, 3), dtype=float), "invalid_ray"

    radius = float(max(bone_length, 1e-6))
    cylinder_radius, t_anchor, ray_foot = o1a1_cylinder_search_radius(
        anchor,
        ro,
        rd,
        radius,
        half_angle,
    )
    if not np.isfinite(cylinder_radius):
        return np.empty((0, 3), dtype=float), "invalid_cylinder"

    target_count = max(int(n_cone_dirs), int(O1A1_LM_STARTS) * 4, 64)
    rng = np.random.default_rng()
    points: list[np.ndarray] = []

    def accept_sphere_points(directions: np.ndarray) -> None:
        if len(directions) == 0:
            return
        sphere_points = anchor + radius * directions
        depths = (sphere_points - ro) @ rd
        closest = ro + depths[:, None] * rd
        dist_to_axis = np.linalg.norm(sphere_points - closest, axis=1)
        ok = (depths >= 0.0) & (dist_to_axis <= cylinder_radius)
        points.extend(sphere_points[ok])

    # Malla uniforme para cubrir la region aunque el azar caiga mal.
    accept_sphere_points(_fibonacci_sphere_directions(max(target_count * 2, 256)))

    # Muestras aleatorias para que las semillas den saltos dentro de la zona viable.
    max_rounds = 10
    for _ in range(max_rounds):
        if len(points) >= target_count:
            break
        vec = rng.normal(size=(max(target_count * 4, 256), 3))
        vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)
        accept_sphere_points(vec)

    source = "lm_seed_random_sphere_inside_cylinder"

    if not points:
        u, _ = _orthonormal_basis_from_axis(rd)
        base_vec = ray_foot - anchor
        base_norm = float(np.linalg.norm(base_vec))
        if base_norm < 1e-9:
            base_vec = u
            base_norm = 1.0
        points.append(anchor + radius * base_vec / base_norm)
        source = "fallback_cylinder_closest_sphere"

    candidates = np.asarray(points, dtype=float)
    _, unique_idx = np.unique(np.round(candidates, 6), axis=0, return_index=True)
    candidates = candidates[np.sort(unique_idx)]
    if len(candidates) > target_count:
        candidates = candidates[rng.choice(len(candidates), size=target_count, replace=False)]

    prev = (
        np.asarray(previous_position, dtype=float).reshape(3)
        if previous_position is not None and np.all(np.isfinite(previous_position))
        else None
    )
    if prev is not None and len(candidates) > 1:
        distances = np.linalg.norm(candidates - prev, axis=1)
        nearest_count = min(max(4, int(O1A1_LM_STARTS) // 3), len(candidates))
        nearest = np.argsort(distances)[:nearest_count]
        remaining = np.setdiff1d(np.arange(len(candidates)), nearest, assume_unique=False)
        if len(remaining):
            remaining = rng.permutation(remaining)
            order = np.concatenate([nearest, remaining])
        else:
            order = nearest
        candidates = candidates[order]
    elif len(candidates) > 1:
        candidates = candidates[rng.permutation(len(candidates))]

    return candidates, source


def _initial_guess(
    anchor_3d: np.ndarray,
    bone_length: float,
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
) -> np.ndarray:
    """
    Punto inicial para O1.A1: punto mas lejano de la sombra esfera-rayo.

    Si el rayo intersecta la esfera, se usa la interseccion con mayor
    profundidad sobre el rayo. Si no intersecta, se proyecta el ancla al rayo
    y se toma el punto de la esfera que queda mas lejos en direccion del rayo.
    """
    anchor = np.asarray(anchor_3d, dtype=float).reshape(3)
    ro, rd, ray_ok = _normalize_ray(ray_origin, ray_dir)
    L = float(max(bone_length, 1e-9))
    if not ray_ok:
        return anchor + np.array([L, 0.0, 0.0])

    oc = ro - anchor
    b = 2.0 * float(np.dot(rd, oc))
    c = float(np.dot(oc, oc) - L**2)
    disc = b*b - 4.0*c
    valid_t: list[float] = []
    if disc >= -1e-10:
        sqrt_disc = float(np.sqrt(max(disc, 0.0)))
        roots = [(-b - sqrt_disc) / 2.0, (-b + sqrt_disc) / 2.0]
        valid_t = sorted(t for t in roots if t >= 0.0)
    if valid_t:
        return ro + valid_t[-1] * rd

    q = _project_to_ray(anchor, ro, rd)
    direction = q - anchor
    direction_norm = float(np.linalg.norm(direction))
    if direction_norm < 1e-12:
        direction = rd
    else:
        direction = direction / direction_norm
    candidates = [
        anchor + L * direction,
        anchor - L * direction,
    ]
    return max(candidates, key=lambda p: float(np.dot(p - ro, rd)))


def estimate_o1a1_position(
    anchor_3d: np.ndarray,
    bone_length: float,
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    previous_position: Optional[np.ndarray] = None,
    previous2_position: Optional[np.ndarray] = None,
    previous_anchor_position: Optional[np.ndarray] = None,
    kalman_position: Optional[np.ndarray] = None,
    cone_half_angle_rad: Optional[float] = None,
    weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 0.0),
    max_nfev: int = 40,
) -> tuple[np.ndarray, dict]:
    """
    Estima una articulacion O1.A1 con cono de incertidumbre + esfera anatomica.

    El espacio factible se define como:
        p in C ∩ S
    donde S es la superficie de la esfera centrada en el ancla actual con radio
    bone_length, y C es el cono angular alrededor del rayo O1.

    La energia sobre candidatos factibles es:
        E = w1 ||p - p_kalman||^2
          + w2 ||dir(p-a) - dir(p_prev-a_prev)||^2
          + w3 (depth(p) - depth(p_prev))^2
          + w4 ||p - 2 p_prev + p_prev2||^2

    Si C ∩ S queda vacio por ruido, se escoge el minimo con penalizacion por
    exceso angular y se marca metrics["feasible"] = False.
    """
    anchor = np.asarray(anchor_3d, dtype=float).reshape(3)
    ro, rd, ray_ok = _normalize_ray(ray_origin, ray_dir)
    L = float(max(bone_length, 1e-9))
    w1, w2, w3, w4 = (max(float(w), 0.0) for w in weights)
    if not ray_ok or not np.all(np.isfinite(anchor)):
        metrics = {
            "converged": False,
            "iterations": 0,
            "cost": np.inf,
            "residuals": np.full(4, np.nan),
            "reason": "invalid_ray_or_anchor",
            "feasible": False,
        }
        return anchor.copy(), metrics

    prev_available = previous_position is not None and np.all(np.isfinite(previous_position))
    prev = np.asarray(previous_position, dtype=float).reshape(3) if prev_available else None

    prev2_available = previous2_position is not None and np.all(np.isfinite(previous2_position))
    prev2 = np.asarray(previous2_position, dtype=float).reshape(3) if prev2_available else None

    prev_anchor_available = (
        previous_anchor_position is not None
        and np.all(np.isfinite(previous_anchor_position))
    )
    prev_anchor = (
        np.asarray(previous_anchor_position, dtype=float).reshape(3)
        if prev_anchor_available else None
    )

    kalman_available = kalman_position is not None and np.all(np.isfinite(kalman_position))
    kalman_ref = np.asarray(kalman_position, dtype=float).reshape(3) if kalman_available else None
    if not kalman_available:
        w1 = 0.0
    if not (prev_available and prev_anchor_available):
        w2 = 0.0
    if not prev_available:
        w3 = 0.0
    if not (prev_available and prev2_available):
        w4 = 0.0

    if cone_half_angle_rad is None or not np.isfinite(cone_half_angle_rad):
        cone_half_angle = np.deg2rad(O1A1_CONE_MIN_HALF_ANGLE_DEG)
    else:
        cone_half_angle = float(np.clip(
            cone_half_angle_rad,
            np.deg2rad(O1A1_CONE_MIN_HALF_ANGLE_DEG),
            np.deg2rad(O1A1_CONE_MAX_HALF_ANGLE_DEG),
        ))
    cos_limit = float(np.cos(cone_half_angle))

    dirs = _fibonacci_sphere_directions(max(O1A1_SPHERE_SAMPLES, max_nfev * 32))

    # Añadir referencias importantes a la muestra para que no dependan solo del
    # muestreo uniforme.
    extra_dirs = []
    for ref in (kalman_ref, prev):
        if ref is not None:
            d = ref - anchor
            dn = np.linalg.norm(d)
            if dn > 1e-9:
                extra_dirs.append(d / dn)
    q_anchor = _project_to_ray(anchor, ro, rd)
    d_ray = q_anchor - anchor
    dn_ray = np.linalg.norm(d_ray)
    if dn_ray > 1e-9:
        extra_dirs.append(d_ray / dn_ray)
        extra_dirs.append(-d_ray / dn_ray)
    if extra_dirs:
        dirs = np.vstack([dirs, np.asarray(extra_dirs, dtype=float)])

    candidates = anchor + L * dirs
    cand_vec = candidates - ro
    cand_norm = np.linalg.norm(cand_vec, axis=1)
    valid_depth = cand_norm > 1e-9
    cos_angles = np.full(len(candidates), -1.0)
    cos_angles[valid_depth] = (cand_vec[valid_depth] @ rd) / cand_norm[valid_depth]
    depths = (candidates - ro) @ rd
    cone_violation = np.maximum(0.0, cos_limit - cos_angles)
    feasible_mask = (cos_angles >= cos_limit) & (depths >= 0.0)

    def energy_terms(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = points.shape[0]
        e_kalman = np.zeros(n)
        e_dir = np.zeros(n)
        e_z = np.zeros(n)
        e_acc = np.zeros(n)

        if kalman_ref is not None and w1 > 0.0:
            e_kalman = np.sum((points - kalman_ref) ** 2, axis=1)

        if prev is not None and prev_anchor is not None and w2 > 0.0:
            prev_dir = prev - prev_anchor
            prev_dir_norm = np.linalg.norm(prev_dir)
            if prev_dir_norm > 1e-9:
                prev_dir = prev_dir / prev_dir_norm
                cur_dir = points - anchor
                cur_dir_norm = np.linalg.norm(cur_dir, axis=1)
                ok = cur_dir_norm > 1e-9
                cur_unit = np.zeros_like(cur_dir)
                cur_unit[ok] = cur_dir[ok] / cur_dir_norm[ok, None]
                e_dir = np.sum((cur_unit - prev_dir) ** 2, axis=1)

        if prev is not None and w3 > 0.0:
            prev_depth = float(np.dot(prev - ro, rd))
            e_z = (depths - prev_depth) ** 2

        if prev is not None and prev2 is not None and w4 > 0.0:
            e_acc = np.sum((points - 2.0 * prev + prev2) ** 2, axis=1)

        return e_kalman, e_dir, e_z, e_acc

    e_kalman, e_dir, e_z, e_acc = energy_terms(candidates)
    # Fallback suave si no hay interseccion muestreada entre cono y esfera.
    cone_penalty = 1e5 * cone_violation**2
    if np.any(feasible_mask):
        total = w1 * e_kalman + w2 * e_dir + w3 * e_z + w4 * e_acc
        total = np.where(feasible_mask, total, np.inf)
        feasible = True
    else:
        total = w1 * e_kalman + w2 * e_dir + w3 * e_z + w4 * e_acc + cone_penalty
        feasible = False

    best_idx = int(np.nanargmin(total))
    estimated = np.asarray(candidates[best_idx], dtype=float)
    best_angle = float(np.degrees(np.arccos(np.clip(cos_angles[best_idx], -1.0, 1.0))))
    raw_terms = np.array([
        w1 * e_kalman[best_idx],
        w2 * e_dir[best_idx],
        w3 * e_z[best_idx],
        w4 * e_acc[best_idx],
    ], dtype=float)
    length_error = float(np.linalg.norm(estimated - anchor) - L)
    depth_residual = (
        float(np.dot(estimated - ro, rd) - np.dot(prev - ro, rd))
        if prev is not None else np.nan
    )
    best_vec = estimated - ro
    best_vec_norm = max(float(np.linalg.norm(best_vec)), 1e-9)
    best_alpha = float(np.arccos(np.clip(np.dot(best_vec, rd) / best_vec_norm, -1.0, 1.0)))

    metrics = {
        "converged": True,
        "iterations": 1,
        "cost": float(np.sum(raw_terms)),
        "residuals": raw_terms,
        "ray_residual": float(np.linalg.norm(estimated - _project_to_ray(estimated, ro, rd))),
        "cone_angle_deg": best_angle,
        "cone_half_angle_deg": float(np.degrees(cone_half_angle)),
        "cone_violation_deg": max(0.0, best_angle - float(np.degrees(cone_half_angle))),
        "feasible": feasible,
        "bone_residual": length_error,
        "bone_excess_residual": abs(length_error),
        "temporal_residual": float(np.linalg.norm(estimated - prev)) if prev_available else np.nan,
        "kalman_residual": float(np.linalg.norm(estimated - kalman_ref)) if kalman_available else np.nan,
        "depth_residual": depth_residual,
        "acc_residual": (
            float(np.linalg.norm(estimated - 2.0 * prev + prev2))
            if prev is not None and prev2 is not None else np.nan
        ),
        "weights": (w1, w2, w3, w4),
        "reason": "cone_sphere_feasible" if feasible else "cone_sphere_empty_fallback",
    }
    return estimated.astype(float), metrics


def bilinear_sample_image(image: np.ndarray, uv: np.ndarray) -> tuple[float, bool]:
    """Muestra bilineal en coordenadas pixel (u, v)."""
    if image is None:
        return np.nan, False
    h, w = image.shape[:2]
    u, v = float(uv[0]), float(uv[1])
    if not (0.0 <= u <= w - 1 and 0.0 <= v <= h - 1):
        return np.nan, False
    x0, y0 = int(np.floor(u)), int(np.floor(v))
    x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
    dx, dy = u - x0, v - y0
    value = (
        (1.0 - dx) * (1.0 - dy) * image[y0, x0]
        + dx * (1.0 - dy) * image[y0, x1]
        + (1.0 - dx) * dy * image[y1, x0]
        + dx * dy * image[y1, x1]
    )
    return float(value), True


def project_point_safe(cam, point_3d: np.ndarray) -> tuple[np.ndarray, bool]:
    if cam is None or point_3d is None or not np.all(np.isfinite(point_3d)):
        return np.full(2, np.nan), False
    try:
        uv = np.asarray(cam.project(point_3d), dtype=float).reshape(2)
    except Exception:
        return np.full(2, np.nan), False
    return uv, bool(np.all(np.isfinite(uv)))


class UndistortedCameraView:
    """
    Vista pinhole de una camara calibrada para trabajar sobre frames undistorted.

    Mantiene las extrinsecas originales, usa new_K como intrinseca y distorsion
    cero. Asi OpenPose/YOLO, triangulacion, rayos, reproyeccion y visualizacion
    viven en el mismo sistema de pixels undistorsionados.
    """

    def __init__(self, raw_cam, new_K: np.ndarray):
        self.raw_cam = raw_cam
        self.camera_id = getattr(raw_cam, "camera_id", None)
        self.name = f"{getattr(raw_cam, 'name', 'cam')}_undistorted"
        self.K = np.asarray(new_K, dtype=np.float64).reshape(3, 3)
        self.dist = np.zeros(5, dtype=np.float64)
        self.R = np.asarray(raw_cam.R, dtype=np.float64).reshape(3, 3)
        self.t = np.asarray(raw_cam.t, dtype=np.float64).reshape(3, 1)
        Rt = np.hstack([self.R, self.t])
        self.P = self.K @ Rt
        self.center = np.asarray(raw_cam.center, dtype=np.float64).reshape(3)
        self.roi = getattr(raw_cam, "roi", None)
        self.calibration_rms_px = getattr(raw_cam, "calibration_rms_px", None)
        self.reprojection_error_px = getattr(raw_cam, "reprojection_error_px", None)
        self.extrinsics_rms_px = getattr(raw_cam, "extrinsics_rms_px", None)

    def undistort_point(self, uv: np.ndarray) -> np.ndarray:
        return np.asarray(uv, dtype=np.float64).reshape(2)

    def project(self, point_3d: np.ndarray) -> np.ndarray:
        p_cam = self.R @ np.asarray(point_3d, dtype=np.float64).reshape(3, 1) + self.t
        z = float(p_cam[2, 0])
        if abs(z) < 1e-12:
            return np.full(2, np.nan, dtype=np.float64)
        x = float(p_cam[0, 0] / z)
        y = float(p_cam[1, 0] / z)
        uvw = self.K @ np.array([x, y, 1.0], dtype=np.float64)
        return uvw[:2].astype(np.float64)

    def unproject_ray(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u, v = np.asarray(uv, dtype=np.float64).reshape(2)
        x = (u - self.K[0, 2]) / self.K[0, 0]
        y = (v - self.K[1, 2]) / self.K[1, 1]
        d_cam = np.array([x, y, 1.0], dtype=np.float64)
        d_world = self.R.T @ d_cam
        d_world /= max(float(np.linalg.norm(d_world)), 1e-12)
        return self.center.copy(), d_world


def remap_keypoints_with_inverse_maps(
    keypoints: Optional[np.ndarray],
    map_x: np.ndarray,
    map_y: np.ndarray,
) -> Optional[np.ndarray]:
    """
    Convierte keypoints detectados en imagen undistorsionada a coordenadas raw.

    initUndistortRectifyMap produce mapas undistorted_pixel -> raw_pixel. Si
    OpenPose corre en la imagen undistorsionada, muestreamos esos mapas para
    volver al sistema original distorsionado que usa el resto del pipeline.
    """
    if keypoints is None:
        return None
    kp = np.asarray(keypoints, dtype=np.float32).copy()
    for jid in range(kp.shape[0]):
        if kp[jid, 2] <= 0.0:
            continue
        raw_u, ok_u = bilinear_sample_image(map_x, kp[jid, :2])
        raw_v, ok_v = bilinear_sample_image(map_y, kp[jid, :2])
        if ok_u and ok_v and np.isfinite(raw_u) and np.isfinite(raw_v):
            kp[jid, 0] = float(raw_u)
            kp[jid, 1] = float(raw_v)
        else:
            kp[jid, 2] = 0.0
    return kp


def projected_segment_coverage(
    cam,
    mask: Optional[np.ndarray],
    anchor: np.ndarray,
    point: np.ndarray,
    n_samples: int = O1A1_MASK_SEGMENT_SAMPLES,
) -> tuple[float, bool]:
    """Fraccion del segmento 3D ancla-joint cuya proyeccion cae dentro de la mascara."""
    if mask is None:
        return 0.0, False
    h, w = mask.shape[:2]
    inside = 0
    valid = 0
    for tau in np.linspace(0.0, 1.0, int(max(n_samples, 2))):
        xyz = (1.0 - tau) * anchor + tau * point
        uv, ok = project_point_safe(cam, xyz)
        if not ok:
            continue
        u, v = int(round(uv[0])), int(round(uv[1]))
        if 0 <= u < w and 0 <= v < h:
            valid += 1
            inside += int(bool(mask[v, u]))
    if valid == 0:
        return 0.0, False
    return float(inside / valid), True


def choose_mask_camera_info(
    mask_infos: Optional[list[Optional[dict]]],
    cam_objects: list,
    preferred_camera_id: int = 2,
) -> tuple[Optional[dict], Optional[object], int]:
    """Prefiere la camara lateral/RPI (id 2) para terminos de silueta."""
    if not mask_infos or not cam_objects:
        return None, None, -1
    for idx, (info, cam) in enumerate(zip(mask_infos, cam_objects)):
        if info is not None and getattr(cam, "camera_id", idx) == preferred_camera_id:
            return info, cam, idx
    for idx, (info, cam) in enumerate(zip(mask_infos, cam_objects)):
        if info is not None:
            return info, cam, idx
    return None, None, -1


def choose_observation_camera(
    state: JointState,
    cam_objects: Optional[list],
) -> tuple[Optional[object], int]:
    """Encuentra la camara que produjo el rayo/keypoint O1 del joint."""
    if not cam_objects or state.ray_camera_id is None:
        return None, -1
    for idx, cam in enumerate(cam_objects):
        if getattr(cam, "camera_id", idx) == state.ray_camera_id:
            return cam, idx
    if isinstance(state.ray_camera_id, int) and 0 <= state.ray_camera_id < len(cam_objects):
        return cam_objects[state.ray_camera_id], int(state.ray_camera_id)
    return None, -1


def sigma_cov_for_joint(joint_id: int) -> float:
    """Cobertura mas permisiva en codos y munecas, estricta en el resto."""
    if int(joint_id) in (3, 4, 6, 7):  # RElbow, RWrist, LElbow, LWrist
        return SIGMA_COV_ELBOW_WRIST
    return SIGMA_COV


def estimate_o1a1_position_mask_energy(
    state: JointState,
    anchor_state: JointState,
    anchor_3d: np.ndarray,
    bone_length: float,
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    cam_objects: list,
    mask_infos: Optional[list[Optional[dict]]] = None,
    previous_position: Optional[np.ndarray] = None,
    previous_anchor_position: Optional[np.ndarray] = None,
    kalman_position: Optional[np.ndarray] = None,
    fk_prediction_position: Optional[np.ndarray] = None,
    cone_half_angle_rad: Optional[float] = None,
) -> tuple[np.ndarray, dict]:
    """O1.A1 con energia E_cov + E_reproj + E_bone + E_pred."""
    anchor = np.asarray(anchor_3d, dtype=float).reshape(3)
    ro, rd, ray_ok = _normalize_ray(ray_origin, ray_dir)
    L = float(max(bone_length, 1e-9))
    if not ray_ok or not np.all(np.isfinite(anchor)):
        return anchor.copy(), {"converged": False, "reason": "invalid_ray_or_anchor"}

    if cone_half_angle_rad is None or not np.isfinite(cone_half_angle_rad):
        alpha_max = np.deg2rad(O1A1_CONE_MIN_HALF_ANGLE_DEG)
    else:
        alpha_max = float(np.clip(
            cone_half_angle_rad,
            np.deg2rad(O1A1_CONE_MIN_HALF_ANGLE_DEG),
            np.deg2rad(O1A1_CONE_MAX_HALF_ANGLE_DEG),
        ))

    prev = (
        np.asarray(previous_position, dtype=float).reshape(3)
        if previous_position is not None and np.all(np.isfinite(previous_position))
        else None
    )
    prev_anchor = (
        np.asarray(previous_anchor_position, dtype=float).reshape(3)
        if previous_anchor_position is not None and np.all(np.isfinite(previous_anchor_position))
        else None
    )
    kalman_ref = (
        np.asarray(kalman_position, dtype=float).reshape(3)
        if kalman_position is not None and np.all(np.isfinite(kalman_position))
        else None
    )
    fk_ref = (
        np.asarray(fk_prediction_position, dtype=float).reshape(3)
        if fk_prediction_position is not None and np.all(np.isfinite(fk_prediction_position))
        else None
    )

    seed_ref = fk_ref if fk_ref is not None else (prev if prev is not None else kalman_ref)
    seed_source = (
        "angle_fk"
        if fk_ref is not None else ("temporal" if prev is not None else ("kalman" if kalman_ref is not None else "energy"))
    )

    candidates, candidate_source = cone_sphere_shell_candidates(
        anchor=anchor,
        bone_length=L,
        ray_origin=ro,
        ray_dir=rd,
        half_angle=alpha_max,
        n_cone_dirs=O1A1_MASK_SPHERE_SAMPLES,
        previous_position=seed_ref,
    )
    if len(candidates) == 0:
        # Si por ruido no hay cruce cono-shell, caer a la esfera completa mantiene
        # continuidad, pero queda marcado en metrics para diagnostico.
        dirs = _fibonacci_sphere_directions(max(48, O1A1_MASK_SPHERE_SAMPLES))
        candidates = anchor + L * dirs
        candidate_source = "fallback_full_sphere"

    mask_info, mask_cam, mask_cam_idx = choose_mask_camera_info(mask_infos, cam_objects, 2)
    mask = mask_info.get("mask") if mask_info else None
    mask_conf = float(mask_info.get("conf", 0.0)) if mask_info else 0.0
    if mask is None:
        mask_conf = 0.0
    obs_cam, obs_cam_idx = choose_observation_camera(state, cam_objects)
    obs_uv = (
        np.asarray(state.obs_uv, dtype=float).reshape(2)
        if np.all(np.isfinite(state.obs_uv))
        else None
    )

    anchor_conf = o1a1_anchor_weight(anchor_state)
    joint_conf = _bounded_weight(state.obs_conf, default=0.75)
    sigma_cov = sigma_cov_for_joint(state.joint_id)
    last_ep = float(state.o1a1_last_ep) if np.isfinite(state.o1a1_last_ep) else 0.0
    temporal_gate = max(0.0, 1.0 - (last_ep / SIGMA_LAST_EP) ** 2)

    def energy_for_points(points: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        n = len(points)
        terms = {
            name: np.zeros(n, dtype=float)
            for name in ("cov", "reproj", "bone", "dir", "temp")
        }
        valid_cov = np.zeros(n, dtype=bool)

        if mask_conf > 0.0 and mask_cam is not None:
            for i, p in enumerate(points):
                coverage, has_cov = projected_segment_coverage(
                    mask_cam,
                    mask,
                    anchor,
                    p,
                    n_samples=O1A1_MASK_SEGMENT_SAMPLES,
                )
                if has_cov:
                    valid_cov[i] = True
                    terms["cov"][i] = (
                        anchor_conf * mask_conf
                        * ((1.0 - coverage) / sigma_cov) ** 2
                    )

        if obs_cam is not None and obs_uv is not None:
            for i, p in enumerate(points):
                uv_proj, ok = project_point_safe(obs_cam, p)
                if ok:
                    err_px = float(np.linalg.norm(uv_proj - obs_uv))
                    terms["reproj"][i] = joint_conf * (err_px / SIGMA_REPROJ_PX) ** 2
                else:
                    terms["reproj"][i] = 1e9

        bone_dists = np.linalg.norm(points - anchor, axis=1)
        terms["bone"] = anchor_conf * ((bone_dists - L) / SIGMA_BONE_M) ** 2

        if temporal_gate > 0.0 and fk_ref is not None:
            terms["temp"] = temporal_gate * np.sum(
                ((points - fk_ref) / SIGMA_TEMP_M) ** 2,
                axis=1,
            )

        total = np.zeros(n, dtype=float)
        for values in terms.values():
            total += values
        return total, terms, valid_cov

    def residual_vector(point: np.ndarray) -> np.ndarray:
        p = np.asarray(point, dtype=float).reshape(3)
        residuals: list[float] = []

        if mask_conf > 0.0 and mask_cam is not None:
            coverage, has_cov = projected_segment_coverage(
                mask_cam,
                mask,
                anchor,
                p,
                n_samples=O1A1_MASK_SEGMENT_SAMPLES,
            )
            if has_cov:
                residuals.append(
                    np.sqrt(anchor_conf * mask_conf) * (1.0 - coverage) / sigma_cov
                )

        if obs_cam is not None and obs_uv is not None:
            uv_proj, ok = project_point_safe(obs_cam, p)
            if ok:
                reproj_res = np.sqrt(joint_conf) * (uv_proj - obs_uv) / SIGMA_REPROJ_PX
                residuals.extend(reproj_res.tolist())
            else:
                residuals.extend([1e4, 1e4])

        residuals.append(
            np.sqrt(anchor_conf) * (np.linalg.norm(p - anchor) - L) / SIGMA_BONE_M
        )

        if temporal_gate > 0.0 and fk_ref is not None:
            residuals.extend(
                (np.sqrt(temporal_gate) * (p - fk_ref) / SIGMA_TEMP_M).tolist()
            )

        return np.asarray(residuals, dtype=float)

    total, terms, valid_cov = energy_for_points(candidates)

    depths = (candidates - ro) @ rd
    total = np.where(depths >= 0.0, total, np.inf)
    finite = np.isfinite(total)
    if not np.any(finite):
        total, terms, valid_cov = energy_for_points(candidates)
        finite = np.isfinite(total)
    top_count = min(max(1, int(O1A1_LM_STARTS)), int(np.sum(finite)))
    if top_count > 0:
        finite_indices = np.flatnonzero(finite)
        if seed_ref is not None:
            start_indices = finite_indices[:top_count]
        else:
            top_idx = np.argsort(total[finite])[:top_count]
            start_indices = finite_indices[top_idx]
        refined_points = []
        lm_attempts = 0
        lm_successes = 0
        lm_initial_costs = []
        lm_final_costs = []
        lm_methods = []
        for idx in start_indices:
            try:
                residual0 = residual_vector(candidates[idx])
                use_lm = residual0.size >= 3
                method = "lm" if use_lm else "trf"
                lm_attempts += 1
                lm_initial_costs.append(float(total[idx]))
                lm_methods.append(method)
                if use_lm:
                    result = least_squares(
                        residual_vector,
                        candidates[idx],
                        method="lm",
                        max_nfev=O1A1_LM_MAX_NFEV,
                        ftol=1e-4,
                        xtol=1e-4,
                        gtol=1e-4,
                    )
                else:
                    result = least_squares(
                        residual_vector,
                        candidates[idx],
                        method="trf",
                        max_nfev=O1A1_LM_MAX_NFEV,
                        x_scale=max(SIGMA_TEMP_M, 1e-3),
                        ftol=1e-4,
                        xtol=1e-4,
                        gtol=1e-4,
                    )
                if result.success and np.all(np.isfinite(result.x)):
                    refined_points.append(result.x)
                    final_total, _, _ = energy_for_points(result.x.reshape(1, 3))
                    lm_final_costs.append(float(final_total[0]))
                    lm_successes += 1
            except Exception:
                pass
        if refined_points:
            candidates = np.vstack([candidates, np.asarray(refined_points, dtype=float)])
            total, terms, valid_cov = energy_for_points(candidates)
            depths = (candidates - ro) @ rd
            total = np.where(depths >= 0.0, total, np.inf)
    else:
        lm_attempts = 0
        lm_successes = 0
        lm_initial_costs = []
        lm_final_costs = []
        lm_methods = []

    best_idx = int(np.nanargmin(total))
    estimated = np.asarray(candidates[best_idx], dtype=float)
    best_cost = float(total[best_idx])
    best_terms = {name: float(values[best_idx]) for name, values in terms.items()}
    best_valid_cov = bool(valid_cov[best_idx])
    best_vec = estimated - ro
    best_vec_norm = max(float(np.linalg.norm(best_vec)), 1e-9)
    best_alpha = float(np.arccos(np.clip(np.dot(best_vec, rd) / best_vec_norm, -1.0, 1.0)))

    metrics = {
        "converged": True,
        "iterations": 1,
        "reason": "energy_reformulated",
        "candidate_source": candidate_source,
        "seed_source": seed_source,
        "n_candidates": int(len(candidates)),
        "lm_attempts": int(lm_attempts),
        "lm_successes": int(lm_successes),
        "lm_start_limit": int(O1A1_LM_STARTS),
        "lm_max_nfev": int(O1A1_LM_MAX_NFEV),
        "lm_methods": ",".join(sorted(set(lm_methods))) if lm_methods else "",
        "lm_initial_best_cost": (
            float(np.nanmin(lm_initial_costs)) if lm_initial_costs else np.nan
        ),
        "lm_final_best_cost": (
            float(np.nanmin(lm_final_costs)) if lm_final_costs else np.nan
        ),
        "lm_improvement": (
            float(np.nanmin(lm_initial_costs) - np.nanmin(lm_final_costs))
            if lm_initial_costs and lm_final_costs else np.nan
        ),
        "cost": best_cost,
        "residuals": best_terms,
        "feasible": bool(np.isfinite(best_cost) and best_cost <= O1A1_MAX_ACCEPTED_EP),
        "mask_camera_index": int(mask_cam_idx),
        "mask_conf": float(mask_conf),
        "anchor_conf": float(anchor_conf),
        "joint_conf": float(joint_conf),
        "sigma_cov": float(sigma_cov),
        "last_ep": float(last_ep),
        "temporal_gate": float(temporal_gate),
        "max_accepted_ep": float(O1A1_MAX_ACCEPTED_EP),
        "cone_angle_deg": float(np.degrees(best_alpha)),
        "cone_half_angle_deg": float(np.degrees(alpha_max)),
        "cone_violation_deg": float(np.degrees(max(0.0, best_alpha - alpha_max))),
        "bone_residual": float(np.linalg.norm(estimated - anchor) - L),
        "depth_residual": (
            float(np.dot(estimated - ro, rd) - np.dot(prev - ro, rd))
            if prev is not None else np.nan
        ),
        "kalman_residual": (
            float(np.linalg.norm(estimated - kalman_ref))
            if kalman_ref is not None else np.nan
        ),
        "fk_prediction_residual": (
            float(np.linalg.norm(estimated - fk_ref))
            if fk_ref is not None else np.nan
        ),
        "fk_prediction_used": bool(fk_ref is not None),
        "coverage_available": best_valid_cov,
        "reproj_error_px": (
            float(np.sqrt(best_terms["reproj"] * (SIGMA_REPROJ_PX**2) / max(joint_conf, 1e-9)))
            if obs_cam is not None and obs_uv is not None else np.nan
        ),
        "unreliable": bool(best_cost > O1A1_MAX_ACCEPTED_EP),
    }
    return estimated.astype(float), metrics


def estimate_o1a2_position_mask_energy(
    state: JointState,
    anchor_a_state: JointState,
    anchor_b_state: JointState,
    anchor_a_3d: np.ndarray,
    anchor_b_3d: np.ndarray,
    radius_a: float,
    radius_b: float,
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    cam_objects: list,
    mask_infos: Optional[list[Optional[dict]]] = None,
    previous_position: Optional[np.ndarray] = None,
    kalman_position: Optional[np.ndarray] = None,
    fk_prediction_position: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, dict]:
    """O1.A2 con energia tipo O1.A1, pero con doble restriccion de hueso."""
    ca = np.asarray(anchor_a_3d, dtype=float).reshape(3)
    cb = np.asarray(anchor_b_3d, dtype=float).reshape(3)
    ro, rd, ray_ok = _normalize_ray(ray_origin, ray_dir)
    ra = float(max(radius_a, 1e-9))
    rb = float(max(radius_b, 1e-9))
    if not ray_ok or not (np.all(np.isfinite(ca)) and np.all(np.isfinite(cb))):
        return ca.copy(), {"converged": False, "reason": "invalid_ray_or_anchors"}

    prev = (
        np.asarray(previous_position, dtype=float).reshape(3)
        if previous_position is not None and np.all(np.isfinite(previous_position))
        else None
    )
    kalman_ref = (
        np.asarray(kalman_position, dtype=float).reshape(3)
        if kalman_position is not None and np.all(np.isfinite(kalman_position))
        else None
    )
    fk_ref = (
        np.asarray(fk_prediction_position, dtype=float).reshape(3)
        if fk_prediction_position is not None and np.all(np.isfinite(fk_prediction_position))
        else None
    )

    anchor_vec = cb - ca
    anchor_dist = float(np.linalg.norm(anchor_vec))
    if anchor_dist > 1e-9:
        anchor_axis = anchor_vec / anchor_dist
        extension_alpha = float(np.clip(ra / max(ra + rb, 1e-9), 0.0, 1.0))
        extended_seed = ca + extension_alpha * anchor_vec
    else:
        anchor_axis = np.array([1.0, 0.0, 0.0])
        extension_alpha = 0.5
        extended_seed = 0.5 * (ca + cb)

    # O1.A2 tiene dos anclas: la geometria extendida ordena la nube inicial,
    # pero si ya existe prediccion FK angular se usa como guia temporal.
    seed_ref = fk_ref if fk_ref is not None else extended_seed
    seed_source = "angle_fk" if fk_ref is not None else "extended_ratio"

    circle_center, circle_radius, circle_normal, circle_valid = anatomical_circle_geometry(ca, ra, cb, rb)
    rng = np.random.default_rng()
    target_count = max(O1A1_MASK_SPHERE_SAMPLES, O1A1_LM_STARTS * 4, 96)
    theta_uniform = np.linspace(0.0, 2.0 * np.pi, max(target_count, 128), endpoint=False)
    theta_random = rng.uniform(0.0, 2.0 * np.pi, size=max(target_count * 3, 256))
    theta = np.concatenate([theta_uniform, theta_random])

    if circle_radius > O1A2_CIRCLE_RADIUS_EPS:
        u, v = _orthonormal_basis_from_axis(circle_normal)
        circle_points = (
            circle_center
            + circle_radius * np.cos(theta)[:, None] * u
            + circle_radius * np.sin(theta)[:, None] * v
        )
    else:
        # Fallback degenerado: usar la esfera de la ancla A y dejar que el
        # segundo hueso penalice la zona imposible.
        dirs = _fibonacci_sphere_directions(max(target_count, 128))
        circle_points = ca + ra * dirs
        circle_valid = False

    seed_dirs = [anchor_axis]
    seed_u, seed_v = _orthonormal_basis_from_axis(anchor_axis)
    seed_dirs.extend([seed_u, -seed_u, seed_v, -seed_v])
    seed_scales = np.array([0.0, 0.25, -0.25, 0.5, -0.5], dtype=float) * min(ra, rb)
    extended_seed_points = [extended_seed]
    for direction in seed_dirs:
        for scale in seed_scales:
            if abs(scale) <= 1e-12:
                continue
            extended_seed_points.append(extended_seed + scale * direction)
    if prev is not None:
        extended_seed_points.append(prev)
    if kalman_ref is not None:
        extended_seed_points.append(kalman_ref)
    if fk_ref is not None:
        extended_seed_points.append(fk_ref)
    extended_seed_points = np.asarray(extended_seed_points, dtype=float).reshape(-1, 3)

    depths = (circle_points - ro) @ rd
    closest = ro + depths[:, None] * rd
    dist_to_ray = np.linalg.norm(circle_points - closest, axis=1)
    finite_depth = depths >= 0.0
    if np.any(finite_depth):
        min_ray_dist = float(np.min(dist_to_ray[finite_depth]))
    else:
        min_ray_dist = float(np.min(dist_to_ray))
    cyl_radius = max(
        min_ray_dist + 0.02,
        O1A1_CYLINDER_MIN_RADIUS_M,
        0.20 * min(ra, rb),
    )
    inside = finite_depth & (dist_to_ray <= cyl_radius)
    candidates = circle_points[inside]
    candidate_source = "lm_seed_o1a2_circle_inside_cylinder"
    if len(candidates) < max(8, O1A1_LM_STARTS // 2):
        candidates = circle_points[finite_depth] if np.any(finite_depth) else circle_points
        candidate_source = "fallback_o1a2_full_circle"

    if len(candidates) == 0:
        return circle_center.copy(), {"converged": False, "reason": "no_o1a2_candidates"}

    # Semillas explicitas: el punto extendido y perturbaciones cercanas se ponen
    # al frente de la lista para que LM arranque desde esa hipotesis primero.
    ext_depths = (extended_seed_points - ro) @ rd
    extended_seed_points = extended_seed_points[ext_depths >= 0.0]
    if len(extended_seed_points):
        candidates = np.vstack([extended_seed_points, candidates])

    _, unique_idx = np.unique(np.round(candidates, 6), axis=0, return_index=True)
    candidates = candidates[np.sort(unique_idx)]
    if len(candidates) > target_count:
        keep_n = min(len(extended_seed_points), len(candidates), max(1, O1A1_LM_STARTS // 3))
        if keep_n > 0:
            nearest_to_ext = np.argsort(np.linalg.norm(candidates - extended_seed, axis=1))[:keep_n]
            remaining = np.setdiff1d(np.arange(len(candidates)), nearest_to_ext, assume_unique=False)
            random_n = max(0, target_count - len(nearest_to_ext))
            if len(remaining) > random_n:
                remaining = rng.choice(remaining, size=random_n, replace=False)
            candidates = candidates[np.concatenate([nearest_to_ext, remaining])]
        else:
            candidates = candidates[rng.choice(len(candidates), size=target_count, replace=False)]
    if seed_ref is not None and len(candidates) > 1:
        distances = np.linalg.norm(candidates - seed_ref, axis=1)
        nearest_count = min(max(8, O1A1_LM_STARTS // 2), len(candidates))
        nearest = np.argsort(distances)[:nearest_count]
        remaining = np.setdiff1d(np.arange(len(candidates)), nearest, assume_unique=False)
        remaining = rng.permutation(remaining) if len(remaining) else remaining
        candidates = candidates[np.concatenate([nearest, remaining])]
    elif len(candidates) > 1:
        candidates = candidates[rng.permutation(len(candidates))]

    mask_info, mask_cam, mask_cam_idx = choose_mask_camera_info(mask_infos, cam_objects, 2)
    mask = mask_info.get("mask") if mask_info else None
    mask_conf = float(mask_info.get("conf", 0.0)) if mask_info else 0.0
    if mask is None:
        mask_conf = 0.0
    obs_cam, obs_cam_idx = choose_observation_camera(state, cam_objects)
    obs_uv = (
        np.asarray(state.obs_uv, dtype=float).reshape(2)
        if np.all(np.isfinite(state.obs_uv))
        else None
    )

    anchor_conf = min(o1a1_anchor_weight(anchor_a_state), o1a1_anchor_weight(anchor_b_state))
    joint_conf = _bounded_weight(state.obs_conf, default=0.75)
    sigma_cov = sigma_cov_for_joint(state.joint_id)
    last_ep = float(state.o1a1_last_ep) if np.isfinite(state.o1a1_last_ep) else 0.0
    temporal_gate = max(0.0, 1.0 - (last_ep / SIGMA_LAST_EP) ** 2)

    def energy_for_points(points: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        n = len(points)
        terms = {name: np.zeros(n, dtype=float) for name in ("cov", "reproj", "bone", "dir", "temp")}
        valid_cov = np.zeros(n, dtype=bool)

        if mask_conf > 0.0 and mask_cam is not None:
            for i, p in enumerate(points):
                covs = []
                for anchor in (ca, cb):
                    coverage, has_cov = projected_segment_coverage(
                        mask_cam,
                        mask,
                        anchor,
                        p,
                        n_samples=O1A1_MASK_SEGMENT_SAMPLES,
                    )
                    if has_cov:
                        covs.append(coverage)
                if covs:
                    valid_cov[i] = True
                    coverage = float(np.mean(covs))
                    terms["cov"][i] = (
                        anchor_conf * mask_conf
                        * ((1.0 - coverage) / sigma_cov) ** 2
                    )

        if obs_cam is not None and obs_uv is not None:
            for i, p in enumerate(points):
                uv_proj, ok = project_point_safe(obs_cam, p)
                if ok:
                    err_px = float(np.linalg.norm(uv_proj - obs_uv))
                    terms["reproj"][i] = joint_conf * (err_px / SIGMA_REPROJ_PX) ** 2
                else:
                    terms["reproj"][i] = 1e9

        da = np.linalg.norm(points - ca, axis=1)
        db = np.linalg.norm(points - cb, axis=1)
        terms["bone"] = anchor_conf * (
            ((da - ra) / SIGMA_BONE_M) ** 2
            + ((db - rb) / SIGMA_BONE_M) ** 2
        )

        if temporal_gate > 0.0 and fk_ref is not None:
            terms["temp"] = temporal_gate * np.sum(((points - fk_ref) / SIGMA_TEMP_M) ** 2, axis=1)

        total = np.zeros(n, dtype=float)
        for values in terms.values():
            total += values
        return total, terms, valid_cov

    def residual_vector(point: np.ndarray) -> np.ndarray:
        p = np.asarray(point, dtype=float).reshape(3)
        residuals: list[float] = []
        if mask_conf > 0.0 and mask_cam is not None:
            covs = []
            for anchor in (ca, cb):
                coverage, has_cov = projected_segment_coverage(
                    mask_cam, mask, anchor, p, n_samples=O1A1_MASK_SEGMENT_SAMPLES
                )
                if has_cov:
                    covs.append(coverage)
            if covs:
                residuals.append(np.sqrt(anchor_conf * mask_conf) * (1.0 - float(np.mean(covs))) / sigma_cov)

        if obs_cam is not None and obs_uv is not None:
            uv_proj, ok = project_point_safe(obs_cam, p)
            residuals.extend((np.sqrt(joint_conf) * (uv_proj - obs_uv) / SIGMA_REPROJ_PX).tolist() if ok else [1e4, 1e4])

        residuals.append(np.sqrt(anchor_conf) * (np.linalg.norm(p - ca) - ra) / SIGMA_BONE_M)
        residuals.append(np.sqrt(anchor_conf) * (np.linalg.norm(p - cb) - rb) / SIGMA_BONE_M)

        if temporal_gate > 0.0 and fk_ref is not None:
            residuals.extend((np.sqrt(temporal_gate) * (p - fk_ref) / SIGMA_TEMP_M).tolist())

        return np.asarray(residuals, dtype=float)

    total, terms, valid_cov = energy_for_points(candidates)
    depths = (candidates - ro) @ rd
    total = np.where(depths >= 0.0, total, np.inf)
    finite = np.isfinite(total)
    top_count = min(max(1, O1A1_LM_STARTS), int(np.sum(finite)))
    lm_attempts = 0
    lm_successes = 0
    lm_initial_costs = []
    lm_final_costs = []
    lm_methods = []
    if top_count > 0:
        finite_indices = np.flatnonzero(finite)
        if seed_ref is not None:
            start_indices = finite_indices[:top_count]
        else:
            top_idx = np.argsort(total[finite])[:top_count]
            start_indices = finite_indices[top_idx]
        refined_points = []
        for idx in start_indices:
            try:
                residual0 = residual_vector(candidates[idx])
                method = "lm" if residual0.size >= 3 else "trf"
                lm_attempts += 1
                lm_initial_costs.append(float(total[idx]))
                lm_methods.append(method)
                result = least_squares(
                    residual_vector,
                    candidates[idx],
                    method=method,
                    max_nfev=O1A1_LM_MAX_NFEV,
                    ftol=1e-4,
                    xtol=1e-4,
                    gtol=1e-4,
                )
                if result.success and np.all(np.isfinite(result.x)):
                    refined_points.append(result.x)
                    final_total, _, _ = energy_for_points(result.x.reshape(1, 3))
                    lm_final_costs.append(float(final_total[0]))
                    lm_successes += 1
            except Exception:
                pass
        if refined_points:
            candidates = np.vstack([candidates, np.asarray(refined_points, dtype=float)])
            total, terms, valid_cov = energy_for_points(candidates)
            depths = (candidates - ro) @ rd
            total = np.where(depths >= 0.0, total, np.inf)

    if not np.any(np.isfinite(total)):
        return circle_center.copy(), {"converged": False, "reason": "no_finite_o1a2_energy"}

    best_idx = int(np.nanargmin(total))
    estimated = np.asarray(candidates[best_idx], dtype=float)
    best_terms = {name: float(values[best_idx]) for name, values in terms.items()}
    best_cost = float(total[best_idx])
    metrics = {
        "converged": True,
        "reason": "o1a2_energy_reformulated",
        "candidate_source": candidate_source,
        "seed_source": seed_source,
        "extended_alpha": float(extension_alpha),
        "extended_seed_residual_m": float(np.linalg.norm(estimated - extended_seed)),
        "anchor_distance_m": float(anchor_dist),
        "n_candidates": int(len(candidates)),
        "lm_attempts": int(lm_attempts),
        "lm_successes": int(lm_successes),
        "lm_methods": ",".join(sorted(set(lm_methods))) if lm_methods else "",
        "lm_initial_best_cost": float(np.nanmin(lm_initial_costs)) if lm_initial_costs else np.nan,
        "lm_final_best_cost": float(np.nanmin(lm_final_costs)) if lm_final_costs else np.nan,
        "lm_improvement": (
            float(np.nanmin(lm_initial_costs) - np.nanmin(lm_final_costs))
            if lm_initial_costs and lm_final_costs else np.nan
        ),
        "cost": best_cost,
        "residuals": best_terms,
        "feasible": bool(np.isfinite(best_cost) and best_cost <= O1A1_MAX_ACCEPTED_EP),
        "unreliable": bool(best_cost > O1A1_MAX_ACCEPTED_EP),
        "circle_valid": bool(circle_valid),
        "cylinder_radius": float(cyl_radius),
        "mask_camera_index": int(mask_cam_idx),
        "mask_conf": float(mask_conf),
        "anchor_conf": float(anchor_conf),
        "joint_conf": float(joint_conf),
        "sigma_cov": float(sigma_cov),
        "last_ep": float(last_ep),
        "temporal_gate": float(temporal_gate),
        "fk_prediction_residual": (
            float(np.linalg.norm(estimated - fk_ref))
            if fk_ref is not None else np.nan
        ),
        "fk_prediction_used": bool(fk_ref is not None),
        "bone_residual_a": float(np.linalg.norm(estimated - ca) - ra),
        "bone_residual_b": float(np.linalg.norm(estimated - cb) - rb),
        "coverage_available": bool(valid_cov[best_idx]),
        "reproj_error_px": (
            float(np.sqrt(best_terms["reproj"] * (SIGMA_REPROJ_PX**2) / max(joint_conf, 1e-9)))
            if obs_cam is not None and obs_uv is not None else np.nan
        ),
    }
    return estimated.astype(float), metrics


def previous_joint_position(state: JointState) -> Optional[np.ndarray]:
    """Devuelve la posicion aceptada del joint en el frame anterior, si existe."""
    prev = np.asarray(state.position, dtype=float)
    if prev.shape == (3,) and np.all(np.isfinite(prev)):
        return prev.copy()
    return None


def anatomical_circle_geometry(
    center_a: np.ndarray,
    radius_a: float,
    center_b: np.ndarray,
    radius_b: float,
) -> tuple[np.ndarray, float, np.ndarray, bool]:
    """
    Calcula el circulo anatomico definido por dos anclas y dos longitudes.

    Devuelve:
      circle_center : centro del circulo en 3D
      circle_radius : radio del circulo
      normal        : normal del plano del circulo
      valid         : True si el triangulo anatomico es geometricamente valido

    Si las longitudes no permiten un triangulo real, devuelve un circulo
    degenerado estable sobre el eje de las anclas.
    """
    ca = np.asarray(center_a, dtype=float)
    cb = np.asarray(center_b, dtype=float)
    eps = 1e-9
    ra = float(max(radius_a, eps))
    rb = float(max(radius_b, eps))

    axis = cb - ca
    d = float(np.linalg.norm(axis))
    if d < 1e-12:
        return ca.copy(), max(1e-4, 1e-3 * max(ra, rb)), np.array([0.0, 1.0, 0.0]), False

    normal = axis / d
    max_reach = ra + rb
    min_reach = abs(ra - rb)
    valid = min_reach <= d <= max_reach

    if valid:
        x = (ra**2 - rb**2 + d**2) / (2.0 * d)
        h2 = ra**2 - x**2
        if h2 < 0.0 and h2 > -1e-8:
            h2 = 0.0
        circle_radius = float(np.sqrt(max(h2, 0.0)))
    elif d > max_reach:
        x = d * (ra / max(max_reach, eps))
        circle_radius = 0.0
    else:
        x = ra if ra >= rb else -ra
        circle_radius = 0.0

    circle_center = ca + x * normal
    if circle_radius < O1A2_CIRCLE_RADIUS_EPS:
        valid = False

    return circle_center, circle_radius, normal, valid


def sample_anatomical_circle(
    center_a: np.ndarray,
    radius_a: float,
    center_b: np.ndarray,
    radius_b: float,
    n_samples: int = 96,
) -> tuple[np.ndarray, bool]:
    """Muestra puntos del circulo anatomico para visualizacion."""
    circle_center, circle_radius, normal, valid = anatomical_circle_geometry(
        center_a, radius_a, center_b, radius_b
    )
    if circle_radius < O1A2_CIRCLE_RADIUS_EPS:
        return circle_center.reshape(1, 3), valid

    u = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(u, normal)) > 0.9:
        u = np.array([0.0, 1.0, 0.0])
    u = u - np.dot(u, normal) * normal
    u = u / np.linalg.norm(u)
    v = np.cross(normal, u)

    theta = np.linspace(0.0, 2.0 * np.pi, n_samples, endpoint=True)
    points = (
        circle_center
        + circle_radius * np.cos(theta)[:, None] * u
        + circle_radius * np.sin(theta)[:, None] * v
    )
    return points, valid


def _candidate_sign(
    point: np.ndarray,
    circle_center: np.ndarray,
    reference: np.ndarray,
) -> int:
    """Signo estable de un candidato respecto al centro del circulo."""
    value = float(np.dot(point - circle_center, reference))
    if abs(value) <= O1A2_SIGN_EPS:
        return 0
    return 1 if value > 0.0 else -1


def point_on_ray_closest_to_anatomical_circle_debug(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    center_a: np.ndarray,
    radius_a: float,
    center_b: np.ndarray,
    radius_b: float,
    prediction: Optional[np.ndarray] = None,
    previous_sign: Optional[int] = None,
) -> tuple[np.ndarray, bool, dict]:
    """
    Elige un punto para una O1.A2 usando el circulo anatomico y el rayo.

    Las dos anclas y sus longitudes definen el triangulo posible del joint
    oculto. En 3D, ese triangulo genera un circulo de soluciones: todos los
    puntos a distancia radius_a de center_a y radius_b de center_b.

    Despues se relaciona ese circulo con el rayo de la camara:
      - si el rayo corta el circulo en 1 punto, usa ese punto;
      - si lo corta en 2 puntos, usa el signo estable cuando esta disponible;
      - si no lo corta, proyecta el punto mas cercano del rayo al circulo.

    En casos imposibles (anclas demasiado separadas o una dentro de la otra),
    se crea un circulo degenerado estable sobre el eje de las anclas. Esto evita
    saltos bruscos y mantiene una solucion bien condicionada.

    Parametros
    ----------
    ray_origin : (3,) origen del rayo
    ray_dir    : (3,) direccion unitaria del rayo
    center_a   : (3,) posicion de la ancla A
    radius_a   : longitud osea joint->ancla A
    center_b   : (3,) posicion de la ancla B
    radius_b   : longitud osea joint->ancla B
    prediction  : (3,) prediccion temporal del filtro para fallback sin signo
    previous_sign: signo estable guardado de frames anteriores

    Devuelve
    --------
    (point (3,), anatomical_circle_valid bool, debug dict)
    """
    ro = np.asarray(ray_origin, dtype=float)
    rd = np.asarray(ray_dir, dtype=float)
    ca = np.asarray(center_a, dtype=float)
    cb = np.asarray(center_b, dtype=float)

    rd_norm = np.linalg.norm(rd)
    if rd_norm < 1e-12:
        debug = {
            "sign_current": None,
            "sign_previous": previous_sign,
            "geometry_quality": 0.0,
            "used_sign": False,
            "used_fallback": True,
            "low_confidence": True,
            "reason": "invalid_ray",
            "intersection_count": 0,
            "update_sign": False,
        }
        return ro.copy(), False, debug
    rd = rd / rd_norm

    circle_center, circle_radius, n, anatomical_circle_valid = anatomical_circle_geometry(
        ca, radius_a, cb, radius_b
    )
    geometry_quality = abs(float(np.dot(rd, n)))
    ray_almost_parallel_to_plane = geometry_quality < O1A2_RAY_PLANE_QUALITY_MIN

    sign_reference = rd - np.dot(rd, n) * n
    sign_reference_norm = float(np.linalg.norm(sign_reference))
    sign_available = sign_reference_norm > O1A2_SIGN_EPS
    if sign_available:
        sign_reference = sign_reference / sign_reference_norm

    debug = {
        "sign_current": None,
        "sign_previous": previous_sign,
        "geometry_quality": geometry_quality,
        "used_sign": False,
        "used_fallback": False,
        "low_confidence": False,
        "reason": "",
        "intersection_count": 0,
        "update_sign": False,
    }

    # Base ortonormal del plano del circulo.
    u = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(u, n)) > 0.9:
        u = np.array([0.0, 1.0, 0.0])
    u = u - np.dot(u, n) * n
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)

    def ray_point_closest_to(q: np.ndarray) -> np.ndarray:
        t = max(float(np.dot(q - ro, rd)), 0.0)
        return ro + t * rd

    if circle_radius < O1A2_CIRCLE_RADIUS_EPS:
        debug.update({
            "used_fallback": True,
            "low_confidence": True,
            "reason": "degenerate_circle",
        })
        return circle_center.copy(), anatomical_circle_valid, debug

    # Interseccion rayo-circulo. Si el rayo yace en el plano del circulo, puede
    # cortar el perimetro en 0, 1 o 2 puntos. Si cruza el plano desde fuera,
    # solo puede intersectar el circulo en un punto.
    denom = np.dot(rd, n)
    intersections: list[np.ndarray] = []
    ray_plane_offset = np.dot(ro - circle_center, n)
    circle_tol = max(1e-5, 1e-3 * circle_radius)
    if abs(denom) <= 1e-9 and abs(ray_plane_offset) <= circle_tol:
        oc = ro - circle_center
        bq = 2.0 * np.dot(rd, oc)
        cq = np.dot(oc, oc) - circle_radius**2
        disc = bq*bq - 4.0*cq
        if disc >= -(circle_tol**2):
            if abs(disc) <= circle_tol**2:
                roots = [-0.5 * bq]
            else:
                sqrt_disc = np.sqrt(max(disc, 0.0))
                roots = [(-bq - sqrt_disc) / 2.0, (-bq + sqrt_disc) / 2.0]
            intersections = [ro + t * rd for t in sorted(roots) if t >= 0.0]
    elif abs(denom) > 1e-9:
        t_plane = np.dot(circle_center - ro, n) / denom
        if t_plane >= 0.0:
            p_plane = ro + t_plane * rd
            rel = p_plane - circle_center
            plane_dist = np.linalg.norm(rel - np.dot(rel, n) * n)
            if abs(plane_dist - circle_radius) <= circle_tol:
                intersections.append(p_plane)

    if len(intersections) == 1:
        selected = intersections[0]
        sign_current = (
            _candidate_sign(selected, circle_center, sign_reference)
            if sign_available else 0
        )
        update_sign = (
            anatomical_circle_valid
            and not ray_almost_parallel_to_plane
            and sign_current != 0
        )
        debug.update({
            "sign_current": sign_current if sign_current != 0 else None,
            "intersection_count": 1,
            "low_confidence": not update_sign,
            "reason": "tangent" if update_sign else "tangent_low_confidence",
            "update_sign": update_sign,
        })
        return selected, anatomical_circle_valid, debug

    if len(intersections) >= 2:
        candidates = intersections[:2]
        candidate_signs = [
            _candidate_sign(p, circle_center, sign_reference)
            if sign_available else 0
            for p in candidates
        ]
        sign_selectable = (
            anatomical_circle_valid
            and sign_available
            and all(s != 0 for s in candidate_signs)
        )

        selected = None
        used_sign = False
        used_fallback = False
        reason = "two_intersections"
        if previous_sign in (-1, 1) and sign_selectable:
            matching = [p for p, s in zip(candidates, candidate_signs) if s == previous_sign]
            if matching:
                selected = matching[0]
                used_sign = True
                reason = "sign_match_low_quality" if ray_almost_parallel_to_plane else "sign_match"

        if selected is None:
            used_fallback = True
            reason = "fallback_prediction"
            if prediction is not None and np.all(np.isfinite(prediction)):
                pred = np.asarray(prediction, dtype=float)
                selected = min(candidates, key=lambda p: np.linalg.norm(p - pred))
            else:
                selected = candidates[0]
                reason = "fallback_first_candidate"

        sign_current = (
            _candidate_sign(selected, circle_center, sign_reference)
            if sign_available else 0
        )
        update_sign = sign_selectable and not ray_almost_parallel_to_plane and sign_current != 0
        debug.update({
            "sign_current": sign_current if sign_current != 0 else None,
            "intersection_count": len(candidates),
            "used_sign": used_sign,
            "used_fallback": used_fallback,
            "low_confidence": ray_almost_parallel_to_plane or not update_sign,
            "reason": reason,
            "update_sign": update_sign,
        })
        return selected, anatomical_circle_valid, debug

    # Sin interseccion exacta: buscar el par circulo-rayo de menor distancia y
    # devolver el punto del circulo mas cercano como medicion de baja confianza.
    def circle_point(theta: float) -> np.ndarray:
        return circle_center + circle_radius * (np.cos(theta) * u + np.sin(theta) * v)

    def closest_pair(theta: float) -> tuple[float, np.ndarray, np.ndarray]:
        q = circle_point(theta)
        t = max(float(np.dot(q - ro, rd)), 0.0)
        p = ro + t * rd
        return float(np.dot(q - p, q - p)), p, q

    def ray_distance2(theta: float) -> float:
        return closest_pair(theta)[0]

    N = 180
    grid = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    grid_costs = np.array([ray_distance2(t) for t in grid])
    candidate_indices = np.argsort(grid_costs)[:6]
    step = 2.0 * np.pi / N

    refined: list[tuple[float, np.ndarray, np.ndarray]] = []
    for idx in candidate_indices:
        best_theta = float(grid[int(idx)])
        lo = best_theta - step
        hi = best_theta + step
        for _ in range(50):
            m1 = lo + (hi - lo) / 3.0
            m2 = hi - (hi - lo) / 3.0
            if ray_distance2(m1) < ray_distance2(m2):
                hi = m2
            else:
                lo = m1
        refined.append(closest_pair(0.5 * (lo + hi)))

    min_dist2 = min(item[0] for item in refined)
    near_best = [item for item in refined if item[0] <= min_dist2 + max(1e-8, 1e-3 * min_dist2)]
    if prediction is not None and np.all(np.isfinite(prediction)):
        pred = np.asarray(prediction, dtype=float)
        _, _, best_circle_point = min(near_best, key=lambda item: np.linalg.norm(item[2] - pred))
    else:
        _, _, best_circle_point = min(refined, key=lambda item: item[0])

    sign_current = (
        _candidate_sign(best_circle_point, circle_center, sign_reference)
        if sign_available else 0
    )
    debug.update({
        "sign_current": sign_current if sign_current != 0 else None,
        "intersection_count": 0,
        "used_fallback": True,
        "low_confidence": True,
        "reason": "closest_circle_projection",
        "update_sign": False,
    })
    return best_circle_point, anatomical_circle_valid, debug


def point_on_ray_closest_to_anatomical_circle(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    center_a: np.ndarray,
    radius_a: float,
    center_b: np.ndarray,
    radius_b: float,
    prediction: Optional[np.ndarray] = None,
    tie_break_position: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, bool]:
    """Version compatible: devuelve solo punto y validez geometrica."""
    point, valid, _ = point_on_ray_closest_to_anatomical_circle_debug(
        ray_origin=ray_origin,
        ray_dir=ray_dir,
        center_a=center_a,
        radius_a=radius_a,
        center_b=center_b,
        radius_b=radius_b,
        prediction=prediction if prediction is not None else tie_break_position,
        previous_sign=None,
    )
    return point, valid


def point_on_ray_closest_to_two_spheres(
    ray_origin: np.ndarray,
    ray_dir: np.ndarray,
    center_a: np.ndarray,
    radius_a: float,
    center_b: np.ndarray,
    radius_b: float,
    prediction: Optional[np.ndarray] = None,
    tie_break_position: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, bool]:
    """Alias historico: ahora usa circulo anatomico + rayo."""
    return point_on_ray_closest_to_anatomical_circle(
        ray_origin=ray_origin,
        ray_dir=ray_dir,
        center_a=center_a,
        radius_a=radius_a,
        center_b=center_b,
        radius_b=radius_b,
        prediction=prediction,
        tie_break_position=tie_break_position,
    )


def point_on_two_sphere_intersection_closest_to_prediction(
    prediction: np.ndarray,
    center_a: np.ndarray,
    radius_a: float,
    center_b: np.ndarray,
    radius_b: float,
) -> tuple[np.ndarray, bool]:
    """
    Para O0·A2: elige el punto anatomicamente plausible cuando no hay rayo.

    Matematica
    ----------
    Dos esferas con centros c_a, c_b y radios r_a, r_b se intersectan en un
    circulo cuando |r_a - r_b| <= d <= r_a + r_b  (d = ||c_b - c_a||).

    El circulo de interseccion esta caracterizado por:
      ex = (c_b - c_a) / d          # eje entre centros
      x  = (r_a^2 - r_b^2 + d^2) / (2d)  # posicion sobre ex desde c_a
      h  = sqrt(max(r_a^2 - x^2, 0))     # radio del circulo
      circle_center = c_a + x * ex  # centro del circulo

    Para elegir el punto del circulo mas cercano a `prediction`:
      - Proyectar prediction al plano del circulo (perp. a ex).
      - La direccion en el plano es (proj - circle_center).
      - Si esa direccion es casi cero, elegir cualquier eje perpendicular a ex.
      - El punto elegido es circle_center + h * normalize(dir).

    Casos degenerados:
      - d == 0: esferas concentricas -> no hay circulo. Usar snap de r_a.
      - esferas no intersectan: calcular igual x y h^2 (h^2 puede ser negativo).
        En ese caso proyectar prediction al plano x (el mas cercano posible a
        ambas esferas) y devolver two_sphere_valid=False.

    Parametros
    ----------
    prediction : (3,) prediccion temporal del Kalman para este joint
    center_a   : (3,) posicion del ancla A
    radius_a   : float longitud osea joint->ancla A
    center_b   : (3,) posicion del ancla B
    radius_b   : float longitud osea joint->ancla B

    Devuelve
    --------
    (point (3,), two_sphere_valid bool)
    """
    d = np.linalg.norm(center_b - center_a)

    # Caso degenerado: esferas concentricas
    if d < 1e-9:
        return snap_to_bone_sphere(prediction, center_a, radius_a), False

    ex = (center_b - center_a) / d

    # Posicion del plano de interseccion a lo largo de ex (desde center_a)
    x = (radius_a**2 - radius_b**2 + d**2) / (2.0 * d)

    # Centro del circulo de interseccion
    circle_center = center_a + x * ex

    # Radio al cuadrado del circulo
    h2 = radius_a**2 - x**2
    two_sphere_valid = h2 >= 0.0 and (abs(radius_a - radius_b) <= d <= radius_a + radius_b)
    h = np.sqrt(max(h2, 0.0))   # si h2<0, esferas no intersectan -> h=0

    # Proyectar prediction al plano del circulo
    # projection = prediction - dot(prediction - circle_center, ex) * ex
    proj = prediction - np.dot(prediction - circle_center, ex) * ex

    # Direccion en el plano del circulo
    direction = proj - circle_center
    dir_norm = np.linalg.norm(direction)

    if dir_norm < 1e-9:
        # La prediccion cae exactamente en el eje -> elegir eje perpendicular estable
        perp = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(perp, ex)) > 0.9:
            perp = np.array([0.0, 1.0, 0.0])
        direction = perp - np.dot(perp, ex) * ex
        dir_norm  = np.linalg.norm(direction)

    direction = direction / dir_norm

    point = circle_center + h * direction
    return point, two_sphere_valid


def snap_to_bone_sphere(
    position_estimate: np.ndarray,
    anchor_pos: np.ndarray,
    bone_length: float,
) -> np.ndarray:
    """
    Desplaza position_estimate al punto de la esfera de longitud osea
    mas cercano a position_estimate.

    Mantiene la direccion desde anchor_pos hacia position_estimate,
    pero fuerza la distancia a bone_length.

    Parametros
    ----------
    position_estimate : (3,) posicion estimada del joint
    anchor_pos        : (3,) posicion del joint ancla
    bone_length       : float longitud osea esperada (radio de la esfera)

    Devuelve
    --------
    (3,) posicion corregida sobre la esfera
    """
    direction = position_estimate - anchor_pos
    dist = np.linalg.norm(direction)
    if dist < 1e-9:
        direction = np.array([0.0, 1.0, 0.0])
        dist = 1.0
    return anchor_pos + bone_length * direction / dist


def soft_bone_pull(
    position_estimate: np.ndarray,
    anchor_pos: np.ndarray,
    bone_length: float,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Restriccion suave de longitud osea: mueve position_estimate a medio camino
    entre su posicion actual y el punto en la esfera mas cercano.

    Parametros
    ----------
    alpha : 0 = sin correccion, 1 = snap completo a la esfera
    """
    snapped = snap_to_bone_sphere(position_estimate, anchor_pos, bone_length)
    return (1.0 - alpha) * position_estimate + alpha * snapped


# =============================================================================
# Clasificador Ox/Ax
# =============================================================================

def classify_obs_level(
    joint_id: int,
    keypoints_per_cam: list[Optional[np.ndarray]],
    triangulated_3d: np.ndarray,
    conf_thresh: float,
    mask_infos: Optional[list[Optional[dict]]] = None,
    mask_gate_margin_px: float = np.inf,
) -> ObsLevel:
    """
    Clasifica el nivel de observacion de un joint en el frame actual.

    Parametros
    ----------
    keypoints_per_cam : lista de (25,3) o None por cada camara activa
    triangulated_3d   : (25,3) posiciones trianguladas; NaN donde fallo
    conf_thresh       : umbral de confianza OpenPose

    Devuelve
    --------
    ObsLevel.O2 si triangulado, O1 si visible en >=1 camara, O0 si no visible
    """
    if np.all(np.isfinite(triangulated_3d[joint_id])):
        return ObsLevel.O2

    for ci, kp in enumerate(keypoints_per_cam):
        if kp is not None and joint_id < kp.shape[0]:
            if kp[joint_id, 2] >= conf_thresh:
                if not keypoint_passes_mask_gate(
                    kp[joint_id, :2],
                    mask_infos[ci] if mask_infos and ci < len(mask_infos) else None,
                    mask_gate_margin_px,
                ):
                    continue
                return ObsLevel.O1

    return ObsLevel.O0


def keypoint_passes_mask_gate(
    uv: np.ndarray,
    mask_info: Optional[dict],
    margin_px: float,
) -> bool:
    """Acepta un keypoint O1 solo si cae dentro/cerca de la mascara YOLO."""
    if mask_info is None or not np.isfinite(margin_px):
        return True
    sdt = mask_info.get("sdt")
    if sdt is None:
        return True
    value, ok = bilinear_sample_image(sdt, uv)
    if not ok:
        return False
    return bool(value <= float(margin_px))


def _is_anchor_a2(ns: JointState) -> bool:
    """True si un vecino es una ancla observada 3D en el frame actual."""
    return ns.obs_level == ObsLevel.O2


def _anchor_score(ns: JointState) -> float:
    """Score de calidad de ancla O2 actual (mayor = mejor)."""
    return 1000.0 - (ns.reproj_error if np.isfinite(ns.reproj_error) else 999.0)


def classify_anchor_level(
    joint_id: int,
    states: dict[int, JointState],
    provenance_used: object,
) -> tuple[AnchorLevel, Optional[int], list[int], Optional[tuple]]:
    """
    Clasifica el nivel de ancla de un joint y devuelve candidatos y par preferido.

    Logica:
      1. Reunir candidatos O2 actuales desde ANCHOR_RULES["anchors"].
      2. Aplicar anti-circularidad: excluir los joints que aparecen en provenance_used.
      3. Buscar best_anchor_pair: primer par en ANCHOR_RULES["pairs"] cuyos dos
         miembros esten disponibles como anclas O2 actuales.
      4. A2 solo si existe best_anchor_pair. Si hay una sola ancla O2, es A1.

    Parametros
    ----------
    joint_id        : joint a clasificar
    states          : estados actuales de todos los joints
    provenance_used : None | int | (int, int) -- joints a excluir por anti-circularidad

    Devuelve
    --------
    (AnchorLevel, best_anchor, anchor_candidates, best_anchor_pair)
    """
    excluded: set[int] = set()
    if provenance_used is not None:
        if isinstance(provenance_used, (tuple, list)):
            excluded.update(provenance_used)
        else:
            excluded.add(int(provenance_used))

    rule = ANCHOR_RULES.get(joint_id)
    candidate_pool: list[int] = list(rule.get("anchors", [])) if rule else []

    if not candidate_pool:
        return AnchorLevel.A0, None, [], None

    current_candidates: list[int] = []

    for nid in candidate_pool:
        ns = states.get(nid)
        if ns is None:
            continue
        if nid in excluded:
            continue
        if _is_anchor_a2(ns):
            current_candidates.append(nid)

    best_anchor: Optional[int] = None
    if current_candidates:
        best_anchor = max(current_candidates, key=lambda n: _anchor_score(states[n]))

    best_pair: Optional[tuple] = None
    if rule and len(current_candidates) >= 2:
        current_set = set(current_candidates)
        for pa, pb in rule.get("pairs", []):
            if pa in current_set and pb in current_set:
                best_pair = (pa, pb)
                break

    if best_pair is not None:
        return AnchorLevel.A2, best_anchor, current_candidates, best_pair

    if current_candidates:
        return AnchorLevel.A1, best_anchor, current_candidates, None

    return AnchorLevel.A0, None, [], None


def find_current_single_anchor(
    joint_id: int,
    states: dict[int, JointState],
) -> Optional[int]:
    """Busca un ancla ya resuelta en este frame para una inferencia secuencial O1.A1."""
    rule = ANCHOR_RULES.get(joint_id)
    if not rule:
        return None

    candidates = []
    for nid in rule.get("anchors", []):
        ns = states.get(nid)
        if ns is None:
            continue
        if ns.strategy_key is None:
            continue
        if np.all(np.isfinite(ns.position)):
            candidates.append(nid)

    if not candidates:
        return None

    return max(candidates, key=lambda n: o1a1_anchor_weight(states[n]))


# =============================================================================
# Las 6 estrategias de inferencia
# =============================================================================

def infer_O2(
    state: JointState,
    kalman: KalmanRig,
    direct_blend: float = 0.0,
) -> np.ndarray:
    """
    O2·A* -- Triangulacion directa. Actualiza el Kalman con la observacion.
    Devuelve la posicion filtrada.
    """
    z = state.obs_3d
    R_obs = None
    if np.isfinite(state.reproj_error):
        sigma = state.reproj_error * 0.003
        R_obs = (sigma**2) * np.eye(3)

    kf = kalman[state.joint_id]
    if not kf.initialized:
        kf.x[:3] = z
        kf.initialized = True

    updated = kf.update(z, R_obs)

    blend = float(np.clip(direct_blend, 0.0, 1.0))
    if blend > 0.0:
        updated = updated + blend * (z - updated)
        updated = kf.force_state(updated, max_speed=None)

    return updated


def _bounded_weight(value: float, default: float = 0.1) -> float:
    if not np.isfinite(value):
        return default
    return float(np.clip(value, 0.0, 1.0))


def o1a1_anchor_weight(anchor_state: JointState) -> float:
    """Peso normalizado para el ancla usada por O1.A1."""
    if anchor_state.obs_level == ObsLevel.O2:
        conf = _bounded_weight(anchor_state.obs_conf, default=0.75)
        reproj = anchor_state.reproj_error if np.isfinite(anchor_state.reproj_error) else O1A1_REPROJ_WEIGHT_PX
        reproj_weight = 1.0 / (1.0 + (float(reproj) / O1A1_REPROJ_WEIGHT_PX)**2)
        return _bounded_weight(conf * reproj_weight, default=0.3)

    metrics = anchor_state.o1a1_metrics
    if metrics and "cone_violation_deg" in metrics:
        cone_half = max(float(metrics.get("cone_half_angle_deg", 1.0)), 1e-6)
        violation = max(float(metrics.get("cone_violation_deg", 0.0)), 0.0)
        feasible_scale = 1.0 if bool(metrics.get("feasible", False)) else 0.35
        cone_scale = 1.0 / (1.0 + (violation / cone_half) ** 2)
        kalman_res = float(metrics.get("kalman_residual", np.nan))
        kalman_scale = 1.0 if not np.isfinite(kalman_res) else 1.0 / (1.0 + (kalman_res / 0.12) ** 2)
        return _bounded_weight(feasible_scale * cone_scale * kalman_scale, default=0.2)

    cost = float(metrics.get("cost", np.inf)) if metrics else np.inf
    if np.isfinite(cost):
        return _bounded_weight(1.0 / (1.0 + cost / (O1A1_COST_WEIGHT_M**2)), default=0.2)

    return 0.2 if np.all(np.isfinite(anchor_state.position)) else 0.0


def stable_triangulation_reference(state: JointState) -> tuple[Optional[np.ndarray], float]:
    """
    Referencia temporal inicializada por la ultima triangulacion O2 aceptada.

    La posicion se actualiza despues de cada O1.A1, pero el peso sigue
    decayendo desde la ultima O2: 1.0, 0.95, 0.90, ...
    """
    if state.frames_since_triangulated is None:
        return None, 0.0
    if not np.all(np.isfinite(state.o1a1_temporal_position)):
        return None, 0.0
    age = int(max(state.frames_since_triangulated, 0))
    weight = max(1.0 - O1A1_STABLE_WEIGHT_DECAY_PER_FRAME * age, 0.0)
    return state.o1a1_temporal_position.copy(), float(weight)


def o1a1_sigma_acc_for_joint(joint_id: int) -> float:
    """Tolerancia de segunda diferencia por joint para E_acc."""
    return float(O1A1_SIGMA_ACC_BY_JOINT.get(joint_id, O1A1_SIGMA_ACC_M))


def o2_temporal_quality(state: JointState) -> float:
    """Calidad normalizada para aceptar una posicion O2 como memoria temporal."""
    conf = _bounded_weight(state.obs_conf, default=0.75)
    if np.isfinite(state.reproj_error):
        reproj_quality = 1.0 / (1.0 + (float(state.reproj_error) / O1A1_REPROJ_WEIGHT_PX) ** 2)
    else:
        reproj_quality = 1.0
    return _bounded_weight(conf * reproj_quality, default=0.0)


def o1a1_temporal_quality(metrics: dict) -> float:
    """
    Calidad [0,1] de una solucion O1.A1 para usarla como p_prev/p_prev2.

    No usamos 1-E porque E no esta acotada. Convertimos errores interpretables
    a factores suaves y penalizamos fuerte si no hubo interseccion cono-esfera.
    """
    if not metrics:
        return 0.0
    feasible_scale = 1.0 if bool(metrics.get("feasible", False)) else 0.35
    cone_half = max(float(metrics.get("cone_half_angle_deg", 1.0)), 1e-6)
    cone_violation = max(float(metrics.get("cone_violation_deg", 0.0)), 0.0)
    cone_quality = 1.0 / (1.0 + (cone_violation / cone_half) ** 2)

    kalman_res = float(metrics.get("kalman_residual", np.nan))
    kalman_quality = 1.0 if not np.isfinite(kalman_res) else 1.0 / (1.0 + (kalman_res / 0.12) ** 2)

    depth_res = float(metrics.get("depth_residual", np.nan))
    depth_quality = 1.0 if not np.isfinite(depth_res) else 1.0 / (1.0 + (abs(depth_res) / 0.08) ** 2)

    return _bounded_weight(feasible_scale * cone_quality * kalman_quality * depth_quality, default=0.0)


def update_o1a1_temporal_reference(
    state: JointState,
    position: np.ndarray,
    anchor_position: Optional[np.ndarray] = None,
    quality: float = 1.0,
) -> None:
    """Actualiza la referencia temporal sin resetear la edad desde la ultima O2."""
    quality = _bounded_weight(quality, default=0.0)
    if quality < O1A1_TEMPORAL_QUALITY_MIN:
        return
    if np.all(np.isfinite(position)):
        if np.all(np.isfinite(state.o1a1_previous_position)):
            state.o1a1_previous2_position = state.o1a1_previous_position.copy()
            state.o1a1_previous2_quality = state.o1a1_previous_quality
        state.o1a1_previous_position = np.asarray(position, dtype=float).copy()
        state.o1a1_previous_quality = quality
        state.o1a1_temporal_position = np.asarray(position, dtype=float).copy()
    if anchor_position is not None and np.all(np.isfinite(anchor_position)):
        state.o1a1_previous_anchor_position = np.asarray(anchor_position, dtype=float).copy()


def kalman_prediction_error(kf) -> float:
    """Error escalar de prediccion Kalman usando la desviacion estandar de posicion."""
    if not kf.initialized:
        return np.inf
    std = getattr(kf, "position_std", None)
    if std is None or not np.all(np.isfinite(std)):
        return np.inf
    return float(np.mean(std))


def accept_o1a1_into_kalman(kf, estimated: np.ndarray, kalman_error: float) -> bool:
    """Actualiza Kalman con O1.A1 solo si su error de prediccion no es alto."""
    if not np.all(np.isfinite(estimated)):
        return False
    if (not kf.initialized) or kalman_error <= O1A1_KALMAN_UPDATE_MAX_ERROR_M:
        kf.x[:3] = estimated
        kf.initialized = True
        return True
    return False


def infer_O1_A2(
    state: JointState,
    states: dict[int, JointState],
    bone_lengths: dict[str, float],
    kalman: KalmanRig,
    cam_objects: Optional[list] = None,
    mask_infos: Optional[list[Optional[dict]]] = None,
    fk_prediction: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    O1·A2 -- Observacion O1 + circulo anatomico (si hay par strong disponible),
    o una esfera (fallback a best_anchor).

    Modo circulo anatomico (preferido):
      Usa state.best_anchor_pair = (a, b). Las dos longitudes oseas y la
      distancia entre anclas definen un circulo de posiciones posibles; el rayo
      O1 decide el punto, y el signo estable guardado resuelve dobles
      soluciones. Si no hay signo estable, usa la prediccion temporal.

    Modo una esfera (fallback):
      Usa state.best_anchor e intersecta el rayo con esa esfera.
    """
    ro = state.ray_origin
    rd = state.ray_dir
    kf = kalman[state.joint_id]
    temporal_prediction = kf.position if kf.initialized else previous_joint_position(state)

    if state.best_anchor_pair is not None:
        anc_a_id, anc_b_id = state.best_anchor_pair
        anc_a = states[anc_a_id]
        anc_b = states[anc_b_id]

        bk_a = bone_key(state.joint_id, anc_a_id)
        bk_b = bone_key(state.joint_id, anc_b_id)
        ra   = bone_lengths.get(bk_a, 0.3)
        rb   = bone_lengths.get(bk_b, 0.3)

        use_energy = bool(cam_objects) and mask_infos is not None
        if use_energy:
            estimated, metrics = estimate_o1a2_position_mask_energy(
                state=state,
                anchor_a_state=anc_a,
                anchor_b_state=anc_b,
                anchor_a_3d=anc_a.position,
                anchor_b_3d=anc_b.position,
                radius_a=ra,
                radius_b=rb,
                ray_origin=ro,
                ray_dir=rd,
                cam_objects=cam_objects,
                mask_infos=mask_infos,
                previous_position=previous_joint_position(state),
                kalman_position=temporal_prediction,
                fk_prediction_position=fk_prediction,
            )
            state.o1a1_metrics = metrics
            state.o1a1_last_ep = (
                float(metrics.get("cost", 0.0))
                if np.isfinite(metrics.get("cost", 0.0)) else 0.0
            )
            circle_valid = bool(metrics.get("circle_valid", False))
            state.o1a2_sign_previous = state.o1a2_sign_memory
            state.o1a2_sign_current = None
            state.o1a2_geometry_quality = 1.0 if circle_valid else 0.0
            state.o1a2_used_sign = False
            state.o1a2_used_fallback = not bool(metrics.get("converged", False))
            state.o1a2_low_confidence = (
                state.o1a2_used_fallback
                or bool(metrics.get("unreliable", False))
                or not circle_valid
            )
            state.o1a2_debug_reason = (
                f"E={float(metrics.get('cost', np.nan)):.2f} "
                f"LM={int(metrics.get('lm_successes', 0))}/{int(metrics.get('lm_attempts', 0))} "
                f"{metrics.get('candidate_source', '')}"
            )
            if (not bool(metrics.get("converged", False))) or (
                    state.o1a2_low_confidence and bool(metrics.get("unreliable", False))):
                return np.full(3, np.nan)
        else:
            estimated, circle_valid, debug = point_on_ray_closest_to_anatomical_circle_debug(
                ray_origin = ro,
                ray_dir    = rd,
                center_a   = anc_a.position,
                radius_a   = ra,
                center_b   = anc_b.position,
                radius_b   = rb,
                prediction  = temporal_prediction,
                previous_sign = state.o1a2_sign_memory,
            )
            state.o1a2_sign_previous = debug["sign_previous"]
            state.o1a2_sign_current = debug["sign_current"]
            state.o1a2_geometry_quality = debug["geometry_quality"]
            state.o1a2_used_sign = debug["used_sign"]
            state.o1a2_used_fallback = debug["used_fallback"]
            state.o1a2_low_confidence = debug["low_confidence"] or (not circle_valid)
            state.o1a2_debug_reason = debug["reason"]
            if debug["update_sign"] and debug["sign_current"] in (-1, 1):
                state.o1a2_sign_memory = debug["sign_current"]

        best_reproj = min(
            anc_a.reproj_error if np.isfinite(anc_a.reproj_error) else 5.0,
            anc_b.reproj_error if np.isfinite(anc_b.reproj_error) else 5.0,
        )
        sigma = best_reproj * 0.003
        R_obs = (sigma**2) * np.eye(3)
        if state.o1a2_low_confidence:
            R_obs = R_obs * O1A2_LOW_CONF_R_SCALE

    else:
        anc_id  = state.best_anchor
        anc_s   = states[anc_id]
        bk      = bone_key(state.joint_id, anc_id)
        bone_len = bone_lengths.get(bk, 0.3)

        estimated = point_on_ray_closest_to_sphere(
            ray_origin    = ro,
            ray_dir       = rd,
            sphere_center = anc_s.position,
            sphere_radius = bone_len,
            prediction    = temporal_prediction,
        )
        reproj = anc_s.reproj_error if np.isfinite(anc_s.reproj_error) else 5.0
        sigma  = reproj * 0.003
        R_obs  = (sigma**2) * np.eye(3)

    if not kf.initialized:
        kf.x[:3] = estimated
        kf.initialized = True

    return kf.update(estimated, R_obs)


def infer_O1_A1(
    state: JointState,
    anchor_state: JointState,
    bone_lengths: dict[str, float],
    kalman: KalmanRig,
    cam_objects: Optional[list] = None,
    mask_infos: Optional[list[Optional[dict]]] = None,
    fk_prediction: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    O1·A1 -- Optimizacion cono + esfera anatomica + continuidad temporal.

    Reemplaza la interseccion rigida rayo-esfera por estimate_o1a1_position(),
    que maneja de forma uniforme 0, 1 o 2 cruces geometricos.
    """
    bk = bone_key(state.joint_id, anchor_state.joint_id)
    bone_len = bone_lengths.get(bk, 0.3)

    kf = kalman[state.joint_id]
    previous_position, temporal_weight = stable_triangulation_reference(state)
    acc_history_quality = min(state.o1a1_previous_quality, state.o1a1_previous2_quality)
    acc_sigma = o1a1_sigma_acc_for_joint(state.joint_id)
    kalman_error = kalman_prediction_error(kf)
    kalman_ref = (
        kf.position
        if O1A1_USE_KALMAN_ENERGY and kf.initialized and np.isfinite(kalman_error)
        else None
    )
    sigma_k = max(kalman_error, O1A1_SIGMA_K_M) if np.isfinite(kalman_error) else O1A1_SIGMA_K_M
    weights = (
        (1.0 / (sigma_k**2)) if O1A1_USE_KALMAN_ENERGY else 0.0,
        _bounded_weight(state.obs_conf, default=0.75) * o1a1_anchor_weight(anchor_state),
        temporal_weight * O1A1_ALPHA_Z / (O1A1_SIGMA_Z_M**2),
        (
            temporal_weight * acc_history_quality * O1A1_ALPHA_ACC / (acc_sigma**2)
            if O1A1_USE_ACC_ENERGY else 0.0
        ),
    )

    use_mask_energy = bool(cam_objects) and mask_infos is not None
    if use_mask_energy:
        estimated, metrics = estimate_o1a1_position_mask_energy(
            state=state,
            anchor_state=anchor_state,
            anchor_3d=anchor_state.position,
            bone_length=bone_len,
            ray_origin=state.ray_origin,
            ray_dir=state.ray_dir,
            cam_objects=cam_objects,
            mask_infos=mask_infos,
            previous_position=previous_position,
            previous_anchor_position=state.o1a1_previous_anchor_position,
            kalman_position=kalman_ref,
            fk_prediction_position=fk_prediction,
            cone_half_angle_rad=state.ray_cone_half_angle_rad,
        )
    else:
        estimated, metrics = estimate_o1a1_position(
            anchor_3d         = anchor_state.position,
            bone_length       = bone_len,
            ray_origin        = state.ray_origin,
            ray_dir           = state.ray_dir,
            previous_position = previous_position,
            previous2_position = state.o1a1_previous2_position,
            previous_anchor_position = state.o1a1_previous_anchor_position,
            kalman_position   = kalman_ref,
            cone_half_angle_rad = state.ray_cone_half_angle_rad,
            weights           = weights,
        )
    metrics["kalman_prediction_error"] = kalman_error
    metrics["temporal_quality"] = o1a1_temporal_quality(metrics)
    metrics["acc_sigma_m"] = acc_sigma
    metrics["acc_history_quality"] = acc_history_quality
    state.o1a1_metrics = metrics
    state.o1a1_last_ep = float(metrics.get("cost", 0.0)) if np.isfinite(metrics.get("cost", 0.0)) else 0.0
    state.o1a1_unreliable = bool(metrics.get("unreliable", False))
    if state.o1a1_unreliable:
        metrics["kalman_updated"] = False
        return np.full(3, np.nan)
    update_o1a1_temporal_reference(
        state,
        estimated,
        anchor_state.position,
        quality=metrics["temporal_quality"],
    )

    metrics["kalman_updated"] = accept_o1a1_into_kalman(kf, estimated, kalman_error)

    return estimated


def infer_O1_A1_wrist_from_elbow_nearest_camera(
    state: JointState,
    elbow_state: JointState,
    bone_lengths: dict[str, float],
    kalman: KalmanRig,
    cam_objects: Optional[list] = None,
    mask_infos: Optional[list[Optional[dict]]] = None,
    fk_prediction: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    O1.A1 especial para munecas: optimizacion con esfera centrada en el codo actual.

    No se usa Kalman para resolver ni suavizar la posicion final de este frame.
    El punto inicial cae en la interseccion mas cercana a la camara cuando hay
    dos cruces rayo-esfera.
    """
    bk = bone_key(state.joint_id, elbow_state.joint_id)
    bone_len = bone_lengths.get(bk, 0.3)

    kf = kalman[state.joint_id]
    previous_position, temporal_weight = stable_triangulation_reference(state)
    acc_history_quality = min(state.o1a1_previous_quality, state.o1a1_previous2_quality)
    acc_sigma = o1a1_sigma_acc_for_joint(state.joint_id)
    kalman_error = kalman_prediction_error(kf)
    kalman_ref = (
        kf.position
        if O1A1_USE_KALMAN_ENERGY and kf.initialized and np.isfinite(kalman_error)
        else None
    )
    sigma_k = max(kalman_error, O1A1_SIGMA_K_M) if np.isfinite(kalman_error) else O1A1_SIGMA_K_M
    weights = (
        (1.0 / (sigma_k**2)) if O1A1_USE_KALMAN_ENERGY else 0.0,
        _bounded_weight(state.obs_conf, default=0.75) * o1a1_anchor_weight(elbow_state),
        temporal_weight * O1A1_ALPHA_Z / (O1A1_SIGMA_Z_M**2),
        (
            temporal_weight * acc_history_quality * O1A1_ALPHA_ACC / (acc_sigma**2)
            if O1A1_USE_ACC_ENERGY else 0.0
        ),
    )
    if cam_objects and mask_infos is not None:
        estimated, metrics = estimate_o1a1_position_mask_energy(
            state=state,
            anchor_state=elbow_state,
            anchor_3d=elbow_state.position,
            bone_length=bone_len,
            ray_origin=state.ray_origin,
            ray_dir=state.ray_dir,
            cam_objects=cam_objects,
            mask_infos=mask_infos,
            previous_position=previous_position,
            previous_anchor_position=state.o1a1_previous_anchor_position,
            kalman_position=kalman_ref,
            fk_prediction_position=fk_prediction,
            cone_half_angle_rad=state.ray_cone_half_angle_rad,
        )
    else:
        estimated, metrics = estimate_o1a1_position(
            anchor_3d         = elbow_state.position,
            bone_length       = bone_len,
            ray_origin        = state.ray_origin,
            ray_dir           = state.ray_dir,
            previous_position = previous_position,
            previous2_position = state.o1a1_previous2_position,
            previous_anchor_position = state.o1a1_previous_anchor_position,
            kalman_position   = kalman_ref,
            cone_half_angle_rad = state.ray_cone_half_angle_rad,
            weights           = weights,
        )
    metrics["kalman_prediction_error"] = kalman_error
    metrics["temporal_quality"] = o1a1_temporal_quality(metrics)
    metrics["acc_sigma_m"] = acc_sigma
    metrics["acc_history_quality"] = acc_history_quality
    state.o1a1_metrics = metrics
    state.o1a1_last_ep = float(metrics.get("cost", 0.0)) if np.isfinite(metrics.get("cost", 0.0)) else 0.0
    state.o1a1_unreliable = bool(metrics.get("unreliable", False))
    if state.o1a1_unreliable:
        metrics["kalman_updated"] = False
        return np.full(3, np.nan)
    update_o1a1_temporal_reference(
        state,
        estimated,
        elbow_state.position,
        quality=metrics["temporal_quality"],
    )

    metrics["kalman_updated"] = accept_o1a1_into_kalman(kf, estimated, kalman_error)
    return estimated


def infer_O0_A2(
    state: JointState,
    states: dict[int, JointState],
    bone_lengths: dict[str, float],
    kalman: KalmanRig,
) -> np.ndarray:
    """
    O0·A2 -- Prediccion Kalman + interseccion de dos esferas anatomicas.

    No hay rayo (el joint no se ve en ninguna camara). La prediccion temporal
    del Kalman reemplaza al rayo como criterio para elegir el punto anatomico:

    Modo dos esferas (preferido, si state.best_anchor_pair esta disponible):
      - Cada ancla define una esfera de radio = longitud osea joint->ancla.
      - La interseccion de ambas esferas es un circulo.
      - Se elige el punto de ese circulo mas cercano a la prediccion Kalman.
      - Si las esferas no intersectan exactamente (por ruido en las anclas),
        se usa una aproximacion robusta en el plano de interseccion optimo.

    Modo una esfera (fallback, si no hay par):
      - snap_to_bone_sphere: proyectar la prediccion exactamente a la esfera
        del ancla unica.

    El Kalman se actualiza con la posicion corregida como pseudo-observacion.
    """
    kf = kalman[state.joint_id]

    # Si el filtro no esta inicializado, arrancar desde la mejor ancla disponible
    anc_id = state.best_anchor
    if not kf.initialized:
        if anc_id is not None and anc_id in states:
            anc_pos = states[anc_id].position
            bk = bone_key(state.joint_id, anc_id)
            bone_len = bone_lengths.get(bk, 0.3)
            init_pos = anc_pos + bone_len * np.array([0.0, 1.0, 0.0])
        else:
            init_pos = np.full(3, np.nan)
        if np.all(np.isfinite(init_pos)):
            kf.x[:3] = init_pos
            kf.initialized = True
        return init_pos

    predicted = kf.position

    # ── Modo dos esferas ──────────────────────────────────────────────────────
    if state.best_anchor_pair is not None:
        anc_a_id, anc_b_id = state.best_anchor_pair
        anc_a = states.get(anc_a_id)
        anc_b = states.get(anc_b_id)

        if (anc_a is not None and anc_b is not None
                and np.all(np.isfinite(anc_a.position))
                and np.all(np.isfinite(anc_b.position))):

            bk_a = bone_key(state.joint_id, anc_a_id)
            bk_b = bone_key(state.joint_id, anc_b_id)
            ra   = bone_lengths.get(bk_a, 0.3)
            rb   = bone_lengths.get(bk_b, 0.3)

            corrected, _ = point_on_two_sphere_intersection_closest_to_prediction(
                prediction = predicted,
                center_a   = anc_a.position,
                radius_a   = ra,
                center_b   = anc_b.position,
                radius_b   = rb,
            )
            avg_len = 0.5 * (ra + rb)
            R_pseudo = (avg_len * 0.1)**2 * np.eye(3)
            return kf.update(corrected, R_obs=R_pseudo)

    # ── Fallback: una sola ancla ──────────────────────────────────────────────
    if anc_id is not None and anc_id in states:
        anc_s = states[anc_id]
        if np.all(np.isfinite(anc_s.position)):
            bk = bone_key(state.joint_id, anc_id)
            bone_len = bone_lengths.get(bk, 0.3)
            corrected = snap_to_bone_sphere(predicted, anc_s.position, bone_len)
            R_pseudo = (bone_len * 0.1)**2 * np.eye(3)
            return kf.update(corrected, R_obs=R_pseudo)

    # Sin anclas validas: Kalman puro
    return predicted


def infer_O0_A1(
    state: JointState,
    anchor_state: JointState,
    bone_lengths: dict[str, float],
    kalman: KalmanRig,
) -> np.ndarray:
    """
    O0·A1 -- Prediccion Kalman + snap exacto a la esfera de una ancla.

    Solo hay una ancla disponible (A1), cuya confianza es menor que A2.
    El joint debe vivir sobre la esfera definida por esa ancla:
      - centro = posicion del ancla
      - radio  = longitud osea joint->ancla

    La prediccion Kalman elige el punto de la esfera anatomicamente mas
    plausible: se proyecta directamente a la superficie de la esfera
    (snap exacto, no soft pull).

    La R_pseudo es mayor que en A2 para reflejar la menor confianza del ancla,
    pero la posicion corregida ya esta exactamente sobre la esfera.
    """
    kf = kalman[state.joint_id]
    if not kf.initialized:
        return np.full(3, np.nan)

    predicted = kf.position

    bk = bone_key(state.joint_id, anchor_state.joint_id)
    bone_len = bone_lengths.get(bk, 0.3)

    corrected = snap_to_bone_sphere(predicted, anchor_state.position, bone_len)

    # R mayor que A2 para reflejar menor confianza del ancla
    R_pseudo = (bone_len * 0.2)**2 * np.eye(3)
    return kf.update(corrected, R_obs=R_pseudo)


def infer_O0_A0(state: JointState, kalman: KalmanRig) -> np.ndarray:
    """
    O0·A0 -- Prediccion Kalman pura.
    No hay observacion ni ancla. Simplemente devolver la prediccion.
    El Kalman ya fue avanzado por predict_all(); no hay update().
    """
    kf = kalman[state.joint_id]
    if not kf.initialized:
        return np.full(3, np.nan)
    return kf.position


# =============================================================================
# Restriccion de longitud osea post-inferencia
# =============================================================================

def enforce_bone_lengths(
    states: dict[int, JointState],
    kalman: KalmanRig,
    bone_lengths: dict[str, float],
    tol: float = DEFAULT_BONE_TOL,
    n_iters: int = BONE_ENFORCE_ITERS,
) -> None:
    """
    Corrige in-place solo huesos cuyos dos extremos vienen de O2.direct y cuya
    longitud actual esta fuera de la tolerancia relativa +/-tol.

    Por cada hueso (ja, jb):
      1. Si la distancia actual cae en [L*(1-tol), L*(1+tol)], no se toca.
      2. Si alguno de los extremos no viene de triangulacion directa O2, no se
         toca. Esto evita deformar soluciones O1.A1/O1.A2 calculadas por E(p).
      3. Entre los dos O2, se mantiene fijo el joint con mayor frames_stable.
      4. El joint movil se proyecta sobre la esfera de radio L centrada en
         el joint fijo (snap_to_bone_sphere), manteniendo la direccion relativa
         actual.
      5. Se actualiza tambien la posicion interna del filtro Kalman del joint
         movil (kf.x[:3]) para que el estado del filtro permanezca consistente.

    Se itera n_iters veces sobre todos los BONES para que las correcciones
    de un hueso propaguen correctamente a los huesos adyacentes.

    Parametros
    ----------
    states       : dict joint_id -> JointState (modificado in-place)
    kalman       : KalmanRig -- los kf.x[:3] de joints corregidos se actualizan
    bone_lengths : {nombre_hueso: longitud_m} desde anthropometrics.json
    tol          : tolerancia relativa (default 0.15 -> +/-15 %)
    n_iters      : numero de pasadas sobre todos los huesos
    """
    for _ in range(n_iters):
        for ja, jb, name in BONES:
            sa = states.get(ja)
            sb = states.get(jb)
            if sa is None or sb is None:
                continue
            if not (np.all(np.isfinite(sa.position))
                    and np.all(np.isfinite(sb.position))):
                continue
            if sa.strategy_key != "O2.direct" or sb.strategy_key != "O2.direct":
                continue

            L = bone_lengths.get(name)
            if L is None or L < 1e-6:
                continue

            dist = np.linalg.norm(sa.position - sb.position)
            if L * (1.0 - tol) <= dist <= L * (1.0 + tol):
                continue   # dentro de tolerancia: no tocar

            # Decidir que joint O2 se mueve: mayor estabilidad queda fijo.
            score_a = sa.frames_stable
            score_b = sb.frames_stable

            if score_a >= score_b:
                # b se mueve; a es el ancla fija
                new_pos = snap_to_bone_sphere(sb.position, sa.position, L)
                sb.position = new_pos
                kf_b = kalman[jb]
                if kf_b.initialized:
                    kf_b.x[:3] = new_pos
            else:
                # a se mueve; b es el ancla fija
                new_pos = snap_to_bone_sphere(sa.position, sb.position, L)
                sa.position = new_pos
                kf_a = kalman[ja]
                if kf_a.initialized:
                    kf_a.x[:3] = new_pos


# =============================================================================
# Optimizador IK final con restricciones biomecanicas suaves
# =============================================================================

def _is_finite_point(p: np.ndarray) -> bool:
    return np.asarray(p).shape == (3,) and bool(np.all(np.isfinite(p)))


def _unit(v: np.ndarray) -> Optional[np.ndarray]:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        return None
    return v / n


def _angle_between_deg(v1: np.ndarray, v2: np.ndarray) -> Optional[float]:
    u1 = _unit(v1)
    u2 = _unit(v2)
    if u1 is None or u2 is None:
        return None
    c = float(np.clip(np.dot(u1, u2), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def _horizontal_angle_from_axis_deg(
    vector: np.ndarray,
    axis: np.ndarray,
    vertical: np.ndarray,
) -> Optional[float]:
    """Angulo de un vector proyectado al plano horizontal respecto a un eje."""
    v = np.asarray(vector, dtype=float)
    up = _unit(vertical)
    if up is None:
        return None
    v_h = v - np.dot(v, up) * up
    axis_h = np.asarray(axis, dtype=float) - np.dot(axis, up) * up
    return _angle_between_deg(v_h, axis_h)


def _joint_angle_deg(points: dict[int, np.ndarray], a: int, b: int, c: int) -> Optional[float]:
    if a not in points or b not in points or c not in points:
        return None
    return _angle_between_deg(points[a] - points[b], points[c] - points[b])


def _mean_point(points: dict[int, np.ndarray], ids: tuple[int, ...]) -> Optional[np.ndarray]:
    vals = [points[jid] for jid in ids if jid in points and _is_finite_point(points[jid])]
    if not vals:
        return None
    return np.mean(vals, axis=0)


def _body_reference_axes(points: dict[int, np.ndarray]) -> Optional[dict[str, np.ndarray]]:
    """
    Ejes corporales aproximados desde los cuatro puntos proximales.

    lateral: izquierda -> derecha del sujeto.
    vertical: pelvis -> hombros.
    forward: producto vertical x lateral, con signo corregido por nariz/pies.
    """
    shoulder_center = _mean_point(points, (2, 5))
    pelvis_center = _mean_point(points, (9, 12))
    if shoulder_center is None or pelvis_center is None:
        return None

    lateral_samples = []
    if 2 in points and 5 in points:
        lateral_samples.append(points[2] - points[5])
    if 9 in points and 12 in points:
        lateral_samples.append(points[9] - points[12])
    if not lateral_samples:
        return None

    lateral = _unit(np.mean(lateral_samples, axis=0))
    vertical = _unit(shoulder_center - pelvis_center)
    if lateral is None or vertical is None:
        return None

    forward = _unit(np.cross(vertical, lateral))
    if forward is None:
        return None

    sign_refs = []
    ear_center = _mean_point(points, (17, 18))
    if ear_center is not None and 0 in points:
        sign_refs.append(points[0] - ear_center)
    for heel_id, toe_id in ((24, 22), (21, 19)):
        if heel_id in points and toe_id in points:
            sign_refs.append(points[toe_id] - points[heel_id])

    if sign_refs:
        sign_score = sum(float(np.dot(forward, ref)) for ref in sign_refs)
        if sign_score < 0.0:
            forward = -forward

    return {
        "lateral": lateral,
        "vertical": vertical,
        "forward": forward,
        "shoulder_center": shoulder_center,
        "pelvis_center": pelvis_center,
    }


def _pose_ik_data_sigma(state: JointState, cfg: PoseIKConfig) -> float:
    if state.obs_level == ObsLevel.O2:
        if np.isfinite(state.reproj_error):
            reproj_sigma = float(np.clip(state.reproj_error * 0.003, 0.0, 0.080))
            return max(cfg.data_sigma_o2_m, reproj_sigma)
        return cfg.data_sigma_o2_m
    if state.obs_level == ObsLevel.O1:
        return cfg.data_sigma_o1_m
    return cfg.data_sigma_o0_m


def optimize_body_pose_ik(
    states: dict[int, JointState],
    kalman: KalmanRig,
    bone_lengths: dict[str, float],
    config: Optional[PoseIKConfig] = None,
) -> dict:
    """
    Ajusta la pose completa con IK cartesiano por minimos cuadrados.

    Terminos de costo:
      - fidelidad a la pose O/A+Kalman del frame;
      - longitudes oseas antropometricas;
      - rangos articulares de codos, rodillas, caderas y tobillos;
      - direccion natural de rodillas, pies y nariz respecto al torso.

    Devuelve un dict de diagnostico y actualiza states/kalman in-place.
    """
    cfg = config or PoseIKConfig()
    report = {
        "enabled": bool(cfg.enabled),
        "success": False,
        "skipped": False,
        "reason": "",
        "n_joints": 0,
        "nfev": 0,
        "cost": np.nan,
    }
    if not cfg.enabled:
        report["skipped"] = True
        report["reason"] = "disabled"
        return report

    valid_jids = [
        jid for jid in ACTIVE_JOINTS_SORTED
        if jid in states and _is_finite_point(states[jid].position)
    ]
    report["n_joints"] = len(valid_jids)
    if len(valid_jids) < 3:
        report["skipped"] = True
        report["reason"] = "not_enough_joints"
        return report

    jid_to_idx = {jid: i for i, jid in enumerate(valid_jids)}
    targets = {
        jid: np.asarray(states[jid].position, dtype=float).copy()
        for jid in valid_jids
    }
    data_terms = [
        (jid, _pose_ik_data_sigma(states[jid], cfg))
        for jid in valid_jids
    ]

    bone_terms = []
    for ja, jb, name in BONES:
        if ja not in jid_to_idx or jb not in jid_to_idx:
            continue
        L = bone_lengths.get(name)
        if L is None or L < 1e-6:
            continue
        sigma = max(cfg.min_bone_sigma_m, cfg.bone_sigma_ratio * float(L))
        bone_terms.append((ja, jb, float(L), sigma))

    angle_terms = []
    for item in JOINT_ANGLE_LIMITS_DEG:
        a, b, c = item["triplet"]
        if a in jid_to_idx and b in jid_to_idx and c in jid_to_idx:
            angle_terms.append((a, b, c, float(item["min"]), float(item["max"])))

    direction_terms = []
    for hip_id, knee_id, ankle_id in ((9, 10, 11), (12, 13, 14)):
        if all(j in jid_to_idx for j in (hip_id, knee_id, ankle_id, 2, 5, 9, 12)):
            direction_terms.append(("knee_forward", hip_id, knee_id, ankle_id))
    for ankle_id, toe_id in ((11, 22), (14, 19)):
        if all(j in jid_to_idx for j in (ankle_id, toe_id, 2, 5, 9, 12)):
            direction_terms.append(("ankle_toe_forward", ankle_id, toe_id, None))
            direction_terms.append(("ankle_toe_yaw", ankle_id, toe_id, None))
    for ankle_id, heel_id in ((11, 24), (14, 21)):
        if all(j in jid_to_idx for j in (ankle_id, heel_id, 2, 5, 9, 12)):
            direction_terms.append(("ankle_heel_backward", ankle_id, heel_id, None))
    for heel_id, toe_id in ((24, 22), (21, 19)):
        if all(j in jid_to_idx for j in (heel_id, toe_id, 2, 5, 9, 12)):
            direction_terms.append(("foot_forward", heel_id, toe_id, None))
            direction_terms.append(("foot_yaw", heel_id, toe_id, None))
    if all(j in jid_to_idx for j in (0, 17, 18, 2, 5, 9, 12)):
        direction_terms.append(("nose_forward", 17, 18, 0))
        direction_terms.append(("head_above_torso", 17, 18, 0))

    def unpack(x: np.ndarray) -> dict[int, np.ndarray]:
        arr = np.asarray(x, dtype=float).reshape((-1, 3))
        return {jid: arr[i] for jid, i in jid_to_idx.items()}

    def residuals(x: np.ndarray) -> np.ndarray:
        points = unpack(x)
        res: list[float] = []

        for jid, sigma in data_terms:
            res.extend(((points[jid] - targets[jid]) / sigma).tolist())

        for ja, jb, L, sigma in bone_terms:
            dist = float(np.linalg.norm(points[ja] - points[jb]))
            res.append((dist - L) / sigma)

        for a, b, c, min_deg, max_deg in angle_terms:
            angle = _joint_angle_deg(points, a, b, c)
            if angle is None:
                res.extend([0.0, 0.0])
            else:
                res.append(max(0.0, min_deg - angle) / cfg.angle_sigma_deg)
                res.append(max(0.0, angle - max_deg) / cfg.angle_sigma_deg)

        axes = _body_reference_axes(points)
        for kind, a, b, c in direction_terms:
            if axes is None:
                res.append(0.0)
                continue
            forward = axes["forward"]
            vertical = axes["vertical"]
            if kind == "knee_forward":
                hip_id, knee_id, ankle_id = a, b, c
                bend = points[knee_id] - 0.5 * (points[hip_id] + points[ankle_id])
                bend_forward_m = float(np.dot(bend, forward))
                knee_angle = _joint_angle_deg(points, hip_id, knee_id, ankle_id)
                flexion_gate = 0.0 if knee_angle is None else np.clip((170.0 - knee_angle) / 60.0, 0.0, 1.0)
                res.append(flexion_gate * max(0.0, -bend_forward_m) / cfg.direction_sigma_m)
            elif kind == "ankle_toe_forward":
                ankle_id, toe_id = a, b
                toe_forward_m = float(np.dot(points[toe_id] - points[ankle_id], forward))
                res.append(max(0.0, -toe_forward_m) / cfg.direction_sigma_m)
            elif kind == "ankle_toe_yaw":
                ankle_id, toe_id = a, b
                yaw = _horizontal_angle_from_axis_deg(
                    points[toe_id] - points[ankle_id],
                    forward,
                    vertical,
                )
                res.append(0.0 if yaw is None else max(0.0, yaw - cfg.foot_max_yaw_deg) / cfg.foot_yaw_sigma_deg)
            elif kind == "ankle_heel_backward":
                ankle_id, heel_id = a, b
                heel_forward_m = float(np.dot(points[heel_id] - points[ankle_id], forward))
                res.append(max(0.0, heel_forward_m) / cfg.direction_sigma_m)
            elif kind == "foot_forward":
                heel_id, toe_id = a, b
                foot_forward_m = float(np.dot(points[toe_id] - points[heel_id], forward))
                res.append(max(0.0, -foot_forward_m) / cfg.direction_sigma_m)
            elif kind == "foot_yaw":
                heel_id, toe_id = a, b
                yaw = _horizontal_angle_from_axis_deg(
                    points[toe_id] - points[heel_id],
                    forward,
                    vertical,
                )
                res.append(0.0 if yaw is None else max(0.0, yaw - cfg.foot_max_yaw_deg) / cfg.foot_yaw_sigma_deg)
            elif kind == "nose_forward":
                ear_center = 0.5 * (points[a] + points[b])
                nose_forward_m = float(np.dot(points[c] - ear_center, forward))
                res.append(max(0.0, -nose_forward_m) / cfg.direction_sigma_m)
            elif kind == "head_above_torso":
                ear_center = 0.5 * (points[a] + points[b])
                head_vec = ear_center - axes["shoulder_center"]
                head_angle = _angle_between_deg(axes["vertical"], head_vec)
                if head_angle is None:
                    res.append(0.0)
                else:
                    res.append(max(0.0, head_angle - 65.0) / cfg.torso_sigma_deg)

        return np.asarray(res, dtype=float)

    x0 = np.concatenate([targets[jid] for jid in valid_jids])
    try:
        result = least_squares(
            residuals,
            x0,
            max_nfev=int(cfg.max_nfev),
            loss=cfg.robust_loss,
            f_scale=1.0,
        )
    except Exception as exc:
        report["reason"] = f"optimizer_error: {exc}"
        return report

    optimized = unpack(result.x)
    for jid, pos in optimized.items():
        states[jid].position = pos
        kf = kalman[jid]
        if kf.initialized:
            kf.x[:3] = pos

    report.update({
        "success": bool(result.success),
        "reason": str(result.message),
        "nfev": int(result.nfev),
        "cost": float(result.cost),
        "optimality": float(result.optimality),
        "n_bone_terms": len(bone_terms),
        "n_angle_terms": len(angle_terms),
        "n_direction_terms": len(direction_terms),
    })
    return report


# =============================================================================
# Predictor angular Kalman -> One Euro -> FK
# =============================================================================

def _wrap_angle(angle: float) -> float:
    """Normaliza un angulo a [-pi, pi]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def _unwrap_near(angle: float, reference: float) -> float:
    """Mueve angle al equivalente mas cercano a reference."""
    return float(reference + _wrap_angle(angle - reference))


def _direction_to_yaw_pitch(direction: np.ndarray) -> tuple[float, float]:
    d = np.asarray(direction, dtype=float).reshape(3)
    n = float(np.linalg.norm(d))
    if n <= 1e-9:
        return 0.0, 0.0
    d = d / n
    yaw = float(np.arctan2(d[1], d[0]))
    pitch = float(np.arctan2(d[2], max(np.linalg.norm(d[:2]), 1e-9)))
    return yaw, pitch


def _yaw_pitch_to_direction(yaw: float, pitch: float) -> np.ndarray:
    cp = float(np.cos(pitch))
    return np.array([
        cp * np.cos(yaw),
        cp * np.sin(yaw),
        np.sin(pitch),
    ], dtype=float)


class AngleKalman1D:
    """Kalman 1D de angulo con velocidad angular constante."""

    def __init__(self, dt: float, q: float = ANGLE_FK_KALMAN_Q, r: float = ANGLE_FK_KALMAN_R):
        self.dt = float(max(dt, 1e-6))
        self.q = float(max(q, 1e-9))
        self.r = float(max(r, 1e-9))
        self.x = np.zeros(2, dtype=float)  # theta, theta_dot
        self.P = np.eye(2, dtype=float)
        self.initialized = False

    def predict(self) -> float:
        if not self.initialized:
            return float(self.x[0])
        F = np.array([[1.0, self.dt], [0.0, 1.0]], dtype=float)
        q = self.q
        dt = self.dt
        Q = q * np.array([[0.25 * dt**4, 0.5 * dt**3], [0.5 * dt**3, dt**2]], dtype=float)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return float(self.x[0])

    def update(self, measurement: float) -> float:
        z = float(measurement)
        if not self.initialized:
            self.x[:] = [z, 0.0]
            self.P = np.eye(2, dtype=float) * 0.1
            self.initialized = True
            return z
        z = _unwrap_near(z, float(self.x[0]))
        H = np.array([[1.0, 0.0]], dtype=float)
        y = np.array([z - float(H @ self.x)], dtype=float)
        S = H @ self.P @ H.T + self.r
        K = self.P @ H.T / float(S[0, 0])
        self.x = self.x + (K[:, 0] * y[0])
        self.P = (np.eye(2) - K @ H) @ self.P
        return float(self.x[0])


class OneEuroFilter1D:
    """Suavizador One Euro para limpiar jitter con poca latencia."""

    def __init__(
        self,
        dt: float,
        min_cutoff: float,
        beta: float,
        d_cutoff: float = 1.0,
        wrap_angle: bool = True,
    ):
        self.dt = float(max(dt, 1e-6))
        self.min_cutoff = float(max(min_cutoff, 1e-6))
        self.beta = float(max(beta, 0.0))
        self.d_cutoff = float(max(d_cutoff, 1e-6))
        self.wrap_angle = bool(wrap_angle)
        self.x_prev: Optional[float] = None
        self.dx_prev: float = 0.0

    def _alpha(self, cutoff: float) -> float:
        tau = 1.0 / (2.0 * np.pi * max(cutoff, 1e-6))
        return float(1.0 / (1.0 + tau / self.dt))

    def filter(self, value: float) -> float:
        x = float(value)
        if self.x_prev is None:
            self.x_prev = x
            self.dx_prev = 0.0
            return x
        if self.wrap_angle:
            x = _unwrap_near(x, self.x_prev)
        dx = (x - self.x_prev) / self.dt
        a_d = self._alpha(self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = float(x_hat)
        self.dx_prev = float(dx_hat)
        return float(x_hat)


class OneEuroFKPredictor:
    """
    Predice posiciones desde O2 confiables:
    O2 -> direcciones crudas -> One Euro en angulos -> FK.
    """

    def __init__(self, parents: dict, bone_lengths: dict, fps: float):
        self.parents = dict(parents or {})
        self.bone_lengths = dict(bone_lengths or {})
        self.dt = 1.0 / max(float(fps), 1e-6)
        self.filters: dict[int, dict[str, object]] = {}
        self.root_filters: dict[int, list[OneEuroFilter1D]] = {}
        self.root_offset_filters: dict[int, list[OneEuroFilter1D]] = {}
        self.torso_filter: list[OneEuroFilter1D] = [
            OneEuroFilter1D(
                self.dt,
                ANGLE_FK_ONE_EURO_MIN_CUTOFF,
                ANGLE_FK_ONE_EURO_BETA,
                wrap_angle=False,
            )
            for _ in range(3)
        ]
        self.torso_joint_ids: tuple[int, ...] = (2, 5, 9, 12)
        self.last_virtual_torso = np.full(3, np.nan)
        self.last_prediction = np.full((NUM_JOINTS, 3), np.nan)

    def _joint_filter(self, jid: int) -> dict[str, object]:
        if jid not in self.filters:
            self.filters[jid] = {
                "yaw_e": OneEuroFilter1D(
                    self.dt,
                    ANGLE_FK_ONE_EURO_MIN_CUTOFF,
                    ANGLE_FK_ONE_EURO_BETA,
                ),
                "pitch_e": OneEuroFilter1D(
                    self.dt,
                    ANGLE_FK_ONE_EURO_MIN_CUTOFF,
                    ANGLE_FK_ONE_EURO_BETA,
                ),
                "initialized": False,
            }
        return self.filters[jid]

    def _root_filter(self, jid: int) -> list[OneEuroFilter1D]:
        if jid not in self.root_filters:
            self.root_filters[jid] = [
                OneEuroFilter1D(
                    self.dt,
                    ANGLE_FK_ONE_EURO_MIN_CUTOFF,
                    ANGLE_FK_ONE_EURO_BETA,
                    wrap_angle=False,
                )
                for _ in range(3)
            ]
        return self.root_filters[jid]

    def _root_offset_filter(self, jid: int) -> list[OneEuroFilter1D]:
        if jid not in self.root_offset_filters:
            self.root_offset_filters[jid] = [
                OneEuroFilter1D(
                    self.dt,
                    ANGLE_FK_ONE_EURO_MIN_CUTOFF,
                    ANGLE_FK_ONE_EURO_BETA,
                    wrap_angle=False,
                )
                for _ in range(3)
            ]
        return self.root_offset_filters[jid]

    def _update_virtual_torso(self, o2_pose: np.ndarray, o2_mask: np.ndarray) -> Optional[np.ndarray]:
        pts = [
            o2_pose[jid]
            for jid in self.torso_joint_ids
            if jid < len(o2_mask) and o2_mask[jid] and np.all(np.isfinite(o2_pose[jid]))
        ]
        if not pts:
            return (
                self.last_virtual_torso.copy()
                if np.all(np.isfinite(self.last_virtual_torso))
                else None
            )
        raw_torso = np.mean(np.vstack(pts), axis=0)
        torso = np.array(
            [self.torso_filter[axis].filter(float(raw_torso[axis])) for axis in range(3)],
            dtype=float,
        )
        self.last_virtual_torso = torso.copy()
        return torso

    def update_from_o2(self, o2_pose: np.ndarray, o2_mask: np.ndarray) -> None:
        """Actualiza raices y direcciones crudas usando solo joints O2 confiables."""
        o2_pose = np.asarray(o2_pose, dtype=float)
        o2_mask = np.asarray(o2_mask, dtype=bool)
        if o2_pose.shape != (NUM_JOINTS, 3) or o2_mask.shape[0] < NUM_JOINTS:
            return
        torso = self._update_virtual_torso(o2_pose, o2_mask)
        for jid in ACTIVE_JOINTS_SORTED:
            parent = self.parents.get(jid)
            if parent is None:
                if o2_mask[jid] and np.all(np.isfinite(o2_pose[jid])):
                    root_filters = self._root_filter(jid)
                    for axis in range(3):
                        root_filters[axis].filter(float(o2_pose[jid, axis]))
                    if torso is not None and np.all(np.isfinite(torso)):
                        offset = o2_pose[jid] - torso
                        offset_filters = self._root_offset_filter(jid)
                        for axis in range(3):
                            offset_filters[axis].filter(float(offset[axis]))
                continue
            if not (0 <= int(parent) < NUM_JOINTS):
                continue
            if not (o2_mask[jid] and o2_mask[parent]):
                continue
            if not (np.all(np.isfinite(o2_pose[jid])) and np.all(np.isfinite(o2_pose[parent]))):
                continue
            vec = o2_pose[jid] - o2_pose[parent]
            if float(np.linalg.norm(vec)) <= 1e-9:
                continue
            yaw, pitch = _direction_to_yaw_pitch(vec)
            filt = self._joint_filter(jid)
            filt["yaw_e"].filter(yaw)
            filt["pitch_e"].filter(pitch)
            filt["initialized"] = True

    def predict(self, o2_pose: np.ndarray, o2_mask: np.ndarray) -> np.ndarray:
        """Reconstruye una pose FK anclada en O2 actuales y raices suavizadas."""
        o2_pose = np.asarray(o2_pose, dtype=float)
        o2_mask = np.asarray(o2_mask, dtype=bool)
        out = np.full((NUM_JOINTS, 3), np.nan)
        torso = (
            self.last_virtual_torso.copy()
            if np.all(np.isfinite(self.last_virtual_torso))
            else None
        )
        if o2_pose.shape == (NUM_JOINTS, 3) and o2_mask.shape[0] >= NUM_JOINTS:
            for jid in ACTIVE_JOINTS_SORTED:
                if o2_mask[jid] and np.all(np.isfinite(o2_pose[jid])):
                    out[jid] = o2_pose[jid]
                    continue
                parent = self.parents.get(jid)
                if parent is None:
                    if torso is not None and jid in self.root_offset_filters:
                        offset_filters = self.root_offset_filters[jid]
                        if all(offset_filters[axis].x_prev is not None for axis in range(3)):
                            offset = np.array(
                                [float(offset_filters[axis].x_prev) for axis in range(3)],
                                dtype=float,
                            )
                            out[jid] = torso + offset
                            continue
                    if jid in self.root_filters:
                        root_filters = self.root_filters[jid]
                        if all(root_filters[axis].x_prev is not None for axis in range(3)):
                            out[jid] = np.array(
                                [float(root_filters[axis].x_prev) for axis in range(3)],
                                dtype=float,
                            )

        for jid in ACTIVE_JOINTS_SORTED:
            parent = self.parents.get(jid)
            L = self.bone_lengths.get(jid)
            if parent is None or parent not in range(NUM_JOINTS) or L is None or L <= 0.0:
                continue
            if np.all(np.isfinite(out[jid])):
                continue
            if not np.all(np.isfinite(out[parent])):
                continue
            filt = self.filters.get(jid)
            if filt is None or not bool(filt.get("initialized", False)):
                continue
            yaw = float(filt["yaw_e"].x_prev)
            pitch = float(filt["pitch_e"].x_prev)
            out[jid] = out[parent] + float(L) * _yaw_pitch_to_direction(yaw, pitch)

        self.last_prediction = out.copy()
        return out


# =============================================================================
# BodyTracker -- motor principal
# =============================================================================

class BodyTracker:
    """
    Motor de seguimiento corporeo 3D.

    Encapsula:
      - KalmanRig (un filtro por joint)
      - Estado por joint (JointState) con clasificacion Ox/Ax
      - Pipeline de 8 pasos por frame (+ paso 8.5 de restriccion osea)

    Parametros
    ----------
    kalman         : KalmanRig inicializado desde C02_kalman_init
    bone_lengths   : dict {nombre_hueso: longitud_m} desde anthropometrics.json
    neighbors      : grafo de vecinos del esqueleto (desde build_neighbor_map())
    conf_thresh    : confianza minima OpenPose
    max_reproj_px  : maximo error de reproyeccion para aceptar triangulacion O2
    pose_ik_config : configuracion del optimizador IK final
    """

    def __init__(
        self,
        kalman: KalmanRig,
        bone_lengths: dict[str, float],
        neighbors: dict[int, list[int]],
        conf_thresh: float = DEFAULT_CONF_THRESH,
        max_reproj_px: float = DEFAULT_MAX_REPROJ_PX,
        pose_ik_config: Optional[PoseIKConfig] = None,
        projection_rms_px: float = O1A1_CONE_RMS_PX,
        enforce_bone_lengths_enabled: bool = True,
        bone_enforce_tol: float = DEFAULT_BONE_TOL,
        bone_enforce_iters: int = BONE_ENFORCE_ITERS,
        kalman_direct_blend: float = 0.0,
        o1_mask_gate_enabled: bool = True,
        o1_mask_gate_margin_px: float = 12.0,
    ):
        self.kalman        = kalman
        self.bone_lengths  = bone_lengths
        self.neighbors     = neighbors
        self.conf_thresh   = conf_thresh
        self.max_reproj_px = max_reproj_px
        self.pose_ik_config = pose_ik_config or PoseIKConfig()
        self.enforce_bone_lengths_enabled = bool(enforce_bone_lengths_enabled)
        self.bone_enforce_tol = float(bone_enforce_tol)
        self.bone_enforce_iters = int(bone_enforce_iters)
        self.kalman_direct_blend = float(np.clip(kalman_direct_blend, 0.0, 1.0))
        self.o1_mask_gate_enabled = bool(o1_mask_gate_enabled)
        self.o1_mask_gate_margin_px = float(o1_mask_gate_margin_px)
        self.projection_rms_px = (
            float(projection_rms_px)
            if np.isfinite(projection_rms_px) and projection_rms_px > 0.0
            else O1A1_CONE_RMS_PX
        )
        self.last_pose_ik_report: dict = {}
        self.angle_fk_predictor = OneEuroFKPredictor(
            parents=getattr(kalman, "parents", {}),
            bone_lengths=getattr(kalman, "bone_lengths", {}),
            fps=getattr(kalman, "fps", 30.0),
        )
        self.angle_fk_prediction = np.full((NUM_JOINTS, 3), np.nan)

        self.states: dict[int, JointState] = {
            jid: JointState(joint_id=jid)
            for jid in ACTIVE_JOINTS_SORTED
        }

        self.frame_idx: int = 0

    # -------------------------------------------------------------------------
    # API publica
    # -------------------------------------------------------------------------

    def process_frame(
        self,
        keypoints_per_cam: list[Optional[np.ndarray]],
        Ps: list[np.ndarray],
        cam_objects: list,
        triangulated_3d: np.ndarray,
        reproj_errors: dict[int, float],
        triangulation_angles: dict[int, float],
        mask_o2: np.ndarray,
        mask_infos: Optional[list[Optional[dict]]] = None,
    ) -> np.ndarray:
        """
        Procesa un frame completo y devuelve la pose 3D estimada.

        Parametros
        ----------
        keypoints_per_cam : lista de (25,3) o None por cada camara activa
        Ps                : matrices de proyeccion de las camaras activas
        cam_objects       : objetos Camera de las camaras activas
        triangulated_3d   : (25,3) resultado de triangulacion HS+DLT para este frame;
                            NaN donde fallo
        reproj_errors     : {joint_id: error_px} para joints triangulados
        triangulation_angles: {joint_id: angulo maximo entre rayos, en grados}
        mask_o2           : (25,) bool, True donde la triangulacion fue aceptada

        Devuelve
        --------
        pose (25, 3) -- NaN para joints no activos o sin estimacion posible
        """
        # Paso 1: Limpiar estados del frame anterior
        for s in self.states.values():
            s.reset_frame()

        # Paso 2: Kalman predict (avanza todos los filtros)
        self.kalman.predict_all()

        # Paso 3: Clasificar nivel de observacion (O)
        # Tambien calcula los rayos para los joints O1.
        for jid in ACTIVE_JOINTS_SORTED:
            s = self.states[jid]
            gate_infos = mask_infos if (self.o1_mask_gate_enabled and mask_infos is not None) else None
            gate_margin = self.o1_mask_gate_margin_px if gate_infos is not None else np.inf
            obs_lv = classify_obs_level(
                jid,
                keypoints_per_cam,
                triangulated_3d,
                self.conf_thresh,
                gate_infos,
                gate_margin,
            )
            s.obs_level = obs_lv

            if obs_lv == ObsLevel.O2:
                s.obs_3d = triangulated_3d[jid].copy()
                s.reproj_error = reproj_errors.get(jid, np.nan)
                s.triangulation_angle_deg = triangulation_angles.get(jid, np.nan)
                s.last_triangulated_position = s.obs_3d.copy()
                s.frames_since_triangulated = 0
                s.o1a1_last_ep = 0.0
                s.o1a1_unreliable = False
                confs = [
                    float(kp[jid, 2])
                    for kp in keypoints_per_cam
                    if kp is not None
                    and jid < kp.shape[0]
                    and kp[jid, 2] >= self.conf_thresh
                ]
                if confs:
                    s.obs_conf = float(np.mean(confs))
                update_o1a1_temporal_reference(
                    s,
                    s.obs_3d,
                    quality=o2_temporal_quality(s),
                )

            if obs_lv == ObsLevel.O1:
                best_conf = -1.0
                best_cam_idx = -1
                for ci, kp in enumerate(keypoints_per_cam):
                    if kp is None or jid >= kp.shape[0]:
                        continue
                    conf = kp[jid, 2]
                    if not keypoint_passes_mask_gate(
                        kp[jid, :2],
                        gate_infos[ci] if gate_infos and ci < len(gate_infos) else None,
                        gate_margin,
                    ):
                        continue
                    if conf >= self.conf_thresh and conf > best_conf:
                        best_conf = conf
                        best_cam_idx = ci

                if best_cam_idx >= 0:
                    s.obs_conf = float(best_conf)
                    kp = keypoints_per_cam[best_cam_idx]
                    uv = kp[jid, :2]
                    s.obs_uv = np.asarray(uv, dtype=float).reshape(2).copy()
                    cam = cam_objects[best_cam_idx]
                    if hasattr(cam, 'unproject_ray'):
                        origin, direction = cam.unproject_ray(uv)
                    else:
                        if hasattr(cam, 'undistort_point'):
                            uv = cam.undistort_point(uv)
                        origin, direction = camera_ray(Ps[best_cam_idx], uv)
                    s.ray_origin = origin
                    s.ray_dir    = direction
                    s.ray_camera_id = getattr(cam, "camera_id", best_cam_idx)
                    s.ray_cone_half_angle_rad = cone_half_angle_from_camera(
                        cam,
                        rms_px=self.projection_rms_px,
                    )

        # Paso 4: Clasificar nivel de ancla (A)
        for jid in ACTIVE_JOINTS_SORTED:
            s = self.states[jid]
            a_lv, best_anc, candidates, best_pair = classify_anchor_level(
                jid, self.states, provenance_used=None
            )
            s.anchor_level      = a_lv
            s.best_anchor       = best_anc
            s.anchor_candidates = candidates
            s.best_anchor_pair  = best_pair

        o2_pose_for_fk = np.full((NUM_JOINTS, 3), np.nan)
        o2_mask_for_fk = np.zeros(NUM_JOINTS, dtype=bool)
        for jid, s in self.states.items():
            if s.obs_level == ObsLevel.O2 and np.all(np.isfinite(s.obs_3d)):
                o2_pose_for_fk[jid] = s.obs_3d
                o2_mask_for_fk[jid] = True
        self.angle_fk_predictor.update_from_o2(o2_pose_for_fk, o2_mask_for_fk)
        self.angle_fk_prediction = self.angle_fk_predictor.predict(o2_pose_for_fk, o2_mask_for_fk)

        # Paso 5: Inferencia por joint
        # Orden: O2 primero, luego O1, luego O0.
        inference_order = sorted(
            ACTIVE_JOINTS_SORTED,
            key=lambda jid: -int(self.states[jid].obs_level)
        )

        for jid in inference_order:
            s = self.states[jid]
            anc_id = s.best_anchor
            anc_s  = self.states[anc_id] if anc_id is not None else None

            if s.obs_level == ObsLevel.O2:
                pos = infer_O2(s, self.kalman, self.kalman_direct_blend)
                s.provenance = None
                s.strategy_key = "O2.direct"
                s.strategy_anchor = None

            elif s.obs_level == ObsLevel.O1:
                if s.anchor_level == AnchorLevel.A2 and anc_id is not None:
                    pos = infer_O1_A2(
                        s,
                        self.states,
                        self.bone_lengths,
                        self.kalman,
                        cam_objects=cam_objects,
                        mask_infos=mask_infos,
                        fk_prediction=self.angle_fk_prediction[jid],
                    )
                    s.provenance = s.best_anchor_pair if s.best_anchor_pair else anc_id
                    s.strategy_key = "O1.A2"
                    s.strategy_anchor = s.provenance
                elif jid in WRIST_ELBOW_ANCHORS:
                    elbow_id = WRIST_ELBOW_ANCHORS[jid]
                    elbow_s = self.states.get(elbow_id)
                    if (elbow_s is not None
                            and elbow_s.strategy_key is not None
                            and np.all(np.isfinite(elbow_s.position))):
                        pos = infer_O1_A1_wrist_from_elbow_nearest_camera(
                            s, elbow_s, self.bone_lengths, self.kalman,
                            cam_objects=cam_objects,
                            mask_infos=mask_infos,
                            fk_prediction=self.angle_fk_prediction[jid],
                        )
                        s.anchor_level = AnchorLevel.A1
                        s.best_anchor = elbow_id
                        s.anchor_candidates = [elbow_id]
                        s.best_anchor_pair = None
                        s.provenance = elbow_id
                        s.strategy_key = "O1.A1"
                        s.strategy_anchor = elbow_id
                    else:
                        kf = self.kalman[jid]
                        if kf.initialized:
                            pred = kf.position
                            t    = max(np.dot(pred - s.ray_origin, s.ray_dir), 0.0)
                            pos  = s.ray_origin + t * s.ray_dir
                            pos  = kf.update(pos)
                        else:
                            pos = np.full(3, np.nan)
                        s.provenance = None
                        s.strategy_key = "O1.A0"
                        s.strategy_anchor = None
                elif s.anchor_level == AnchorLevel.A1 and anc_s is not None:
                    pos = infer_O1_A1(
                        s, anc_s, self.bone_lengths, self.kalman,
                        cam_objects=cam_objects,
                        mask_infos=mask_infos,
                        fk_prediction=self.angle_fk_prediction[jid],
                    )
                    s.provenance = anc_id
                    s.strategy_key = "O1.A1"
                    s.strategy_anchor = anc_id
                else:
                    seq_anchor_id = find_current_single_anchor(jid, self.states)
                    seq_anchor = self.states[seq_anchor_id] if seq_anchor_id is not None else None
                    if seq_anchor is not None:
                        pos = infer_O1_A1(
                            s, seq_anchor, self.bone_lengths, self.kalman,
                            cam_objects=cam_objects,
                            mask_infos=mask_infos,
                            fk_prediction=self.angle_fk_prediction[jid],
                        )
                        s.anchor_level = AnchorLevel.A1
                        s.best_anchor = seq_anchor_id
                        s.anchor_candidates = [seq_anchor_id]
                        s.best_anchor_pair = None
                        s.provenance = seq_anchor_id
                        s.strategy_key = "O1.A1"
                        s.strategy_anchor = seq_anchor_id
                    else:
                        kf = self.kalman[jid]
                        if kf.initialized:
                            pred = kf.position
                            t    = max(np.dot(pred - s.ray_origin, s.ray_dir), 0.0)
                            pos  = s.ray_origin + t * s.ray_dir
                            pos  = kf.update(pos)
                        else:
                            pos = np.full(3, np.nan)
                        s.provenance = None
                        s.strategy_key = "O1.A0"
                        s.strategy_anchor = None

            else:  # O0
                if s.anchor_level == AnchorLevel.A2 and anc_id is not None:
                    pos = infer_O0_A2(s, self.states, self.bone_lengths, self.kalman)
                    s.provenance = s.best_anchor_pair if s.best_anchor_pair else anc_id
                    s.strategy_key = "O0.A2"
                    s.strategy_anchor = s.provenance
                elif s.anchor_level == AnchorLevel.A1 and anc_s is not None:
                    pos = infer_O0_A1(s, anc_s, self.bone_lengths, self.kalman)
                    s.provenance = anc_id
                    s.strategy_key = "O0.A1"
                    s.strategy_anchor = anc_id
                else:
                    pos = infer_O0_A0(s, self.kalman)
                    s.provenance = None
                    s.strategy_key = "O0.A0"
                    s.strategy_anchor = None

            s.position = pos if pos is not None else np.full(3, np.nan)

        # Envejecer la confianza temporal despues de inferir, para que la
        # primera prediccion posterior a una O2 use w3=1.0 y actualice su punto.
        for s in self.states.values():
            if s.obs_level != ObsLevel.O2 and s.frames_since_triangulated is not None:
                s.frames_since_triangulated += 1

        # Paso 6: Re-clasificar anclas con provenance (anti-circularidad)
        # DESACTIVADO TEMPORALMENTE:
        # Mantener el bloque aqui para retomarlo despues, pero por ahora no
        # excluimos anclas usadas. Esto evita que el diagnostico cambie despues
        # de inferir el joint y simplifica la lectura de ANCHOR_RULES.
        if False:
            for jid in ACTIVE_JOINTS_SORTED:
                s = self.states[jid]
                a_lv, best_anc, candidates, best_pair = classify_anchor_level(
                    jid, self.states, provenance_used=s.provenance
                )
                s.anchor_level      = a_lv
                s.best_anchor       = best_anc
                s.anchor_candidates = candidates
                s.best_anchor_pair  = best_pair

        # Paso 7: Actualizar frames_stable
        for jid in ACTIVE_JOINTS_SORTED:
            s  = self.states[jid]
            kf = self.kalman[jid]
            if kf.initialized and np.all(np.isfinite(s.position)):
                s.frames_stable += 1
            else:
                s.frames_stable = 0
        '''
        # Paso 8: Restriccion de longitudes oseas.
        if self.enforce_bone_lengths_enabled:
            enforce_bone_lengths(
                self.states,
                self.kalman,
                self.bone_lengths,
                tol=self.bone_enforce_tol,
                n_iters=self.bone_enforce_iters,
            )'''

        # Paso 8.5: Optimizador IK final (desactivado temporalmente)
        # Ajusta toda la pose con longitudes oseas, rangos articulares y
        # direccion corporal aproximada. Sustituye al snap global de longitudes:
        # enforce_bone_lengths queda disponible como fallback/debug.
        
        #self.last_pose_ik_report = optimize_body_pose_ik(
         #   self.states,
         #   self.kalman,
        #    self.bone_lengths,
        #    self.pose_ik_config,
        #)

        # Paso 8: Construir matriz de pose final
        pose = np.full((NUM_JOINTS, 3), np.nan)
        for jid, s in self.states.items():
            if np.all(np.isfinite(s.position)):
                pose[jid] = s.position

        self.frame_idx += 1
        return pose

    # -------------------------------------------------------------------------
    # Utilidades de inspeccion
    # -------------------------------------------------------------------------

    @classmethod
    def _strategy_label(cls, state: JointState) -> str:
        key = state.strategy_key or f"O{int(state.obs_level)}.A{int(state.anchor_level)}"
        if key == "O2.direct":
            return key
        return key

    def classification_summary(self) -> str:
        """Tabla de clasificacion Ox/Ax para el frame actual."""
        lines = [
            f"Frame {self.frame_idx}  --  clasificacion Ox/Ax",
            f"{'Joint':>12}  {'O':>2}  {'A':>2}  {'stbl':>4}  "
            f"{'reproj':>7}  {'anclas usadas':<22}  {'posicion'}",
            "-" * 84,
        ]
        for jid in ACTIVE_JOINTS_SORTED:
            s    = self.states[jid]
            name = JOINT_NAMES.get(jid, f"J{jid}")
            obs  = f"O{int(s.obs_level)}"
            anc  = f"A{int(s.anchor_level)}"
            strat = self._strategy_label(s)
            rp   = f"{s.reproj_error:6.2f}" if np.isfinite(s.reproj_error) else "   ---"

            if isinstance(s.strategy_anchor, (tuple, list)):
                na = JOINT_NAMES.get(s.strategy_anchor[0], str(s.strategy_anchor[0]))
                nb = JOINT_NAMES.get(s.strategy_anchor[1], str(s.strategy_anchor[1]))
                anc_str = f"({na},{nb})"
            elif s.strategy_anchor is not None:
                anc_str = JOINT_NAMES.get(s.strategy_anchor, str(s.strategy_anchor))
            else:
                anc_str = "---"

            if np.all(np.isfinite(s.position)):
                pos_str = f"({s.position[0]:6.3f},{s.position[1]:6.3f},{s.position[2]:6.3f})"
            else:
                pos_str = "NaN"
            lines.append(
                f"{name:>12}  {obs:>2}  {anc:>2}  {s.frames_stable:4d}  "
                f"{rp:>7}  {anc_str:<22}  {strat:<5}  {pos_str}"
            )
        return "\n".join(lines)

    def strategy_counts(self) -> dict[str, int]:
        """Cuenta cuantos joints usaron cada estrategia en este frame."""
        counts: dict[str, int] = {}
        for jid in ACTIVE_JOINTS_SORTED:
            s   = self.states[jid]
            key = self._strategy_label(s)
            counts[key] = counts.get(key, 0) + 1
        return counts

    def pose_ik_summary(self) -> str:
        """Resumen breve del optimizador IK final del ultimo frame."""
        r = self.last_pose_ik_report or {}
        if not r.get("enabled", False):
            return "IK final: desactivado"
        if r.get("skipped", False):
            return f"IK final: omitido ({r.get('reason', 'sin razon')})"
        status = "OK" if r.get("success", False) else "WARN"
        return (
            f"IK final: {status} | joints={r.get('n_joints', 0)} | "
            f"nfev={r.get('nfev', 0)} | cost={r.get('cost', np.nan):.3f} | "
            f"bones={r.get('n_bone_terms', 0)} angles={r.get('n_angle_terms', 0)}"
        )


# =============================================================================
# Helper: preparar frame completo para BodyTracker
# =============================================================================

def max_ray_pair_angle_deg(
    joint_id: int,
    keypoints_list: list[Optional[np.ndarray]],
    cam_objects: list,
    conf_thresh: float,
) -> float:
    """Mayor angulo entre rayos disponibles para un joint."""
    rays = []
    for kp, cam in zip(keypoints_list, cam_objects):
        if kp is None or joint_id >= kp.shape[0]:
            continue
        if float(kp[joint_id, 2]) < conf_thresh:
            continue
        if not hasattr(cam, "unproject_ray"):
            continue
        _, direction = cam.unproject_ray(kp[joint_id, :2])
        direction = np.asarray(direction, dtype=np.float64).reshape(3)
        n = np.linalg.norm(direction)
        if n < 1e-12:
            continue
        rays.append(direction / n)

    if len(rays) < 2:
        return np.nan

    max_angle = 0.0
    for a, b in combinations(rays, 2):
        cosang = float(np.clip(np.dot(a, b), -1.0, 1.0))
        max_angle = max(max_angle, float(np.degrees(np.arccos(cosang))))
    return max_angle


def prepare_frame_observations(
    keypoints_per_cam_all: list[Optional[np.ndarray]],
    Ps_all: list[np.ndarray],
    cam_objects_all: list,
    conf_thresh: float = DEFAULT_CONF_THRESH,
    max_reproj_px: float = DEFAULT_MAX_REPROJ_PX,
    min_triangulation_angle_deg: float = 0.0,
) -> tuple[
    list[Optional[np.ndarray]],
    list[np.ndarray],
    list,
    np.ndarray,
    dict[int, float],
    dict[int, float],
    np.ndarray,
]:
    """
    Dado el output de OpenPose para todas las camaras, filtra las camaras activas
    y ejecuta la triangulacion O2 para todos los joints activos.

    Devuelve las estructuras listas para pasar a BodyTracker.process_frame().
    """
    active_kps, active_Ps, active_cams = [], [], []
    for kp, P, cam in zip(keypoints_per_cam_all, Ps_all, cam_objects_all):
        if kp is not None:
            active_kps.append(kp)
            active_Ps.append(P)
            active_cams.append(cam)

    triangulated_3d = np.full((NUM_JOINTS, 3), np.nan)
    reproj_errors:  dict[int, float] = {}
    triangulation_angles: dict[int, float] = {}
    mask_o2 = np.zeros(NUM_JOINTS, dtype=bool)

    if len(active_kps) >= 2:
        for jid in ACTIVE_JOINTS_SORTED:
            angle_deg = max_ray_pair_angle_deg(
                jid,
                active_kps,
                active_cams,
                conf_thresh,
            )
            if (
                np.isfinite(angle_deg)
                and angle_deg < float(min_triangulation_angle_deg)
            ):
                continue

            X, n_cams = triangulate_joint_hs_dlt(
                joint_id      = jid,
                keypoints_list= active_kps,
                Ps            = active_Ps,
                cam_objects   = active_cams,
                conf_thresh   = conf_thresh,
            )
            if not np.all(np.isfinite(X)):
                continue

            reproj = compute_reprojection_error(
                point_3d      = X,
                joint_id      = jid,
                keypoints_list= active_kps,
                Ps            = active_Ps,
                cam_objects   = active_cams,
                conf_thresh   = conf_thresh,
            )
            if reproj > max_reproj_px:
                continue

            triangulated_3d[jid] = X
            reproj_errors[jid]   = float(reproj)
            triangulation_angles[jid] = float(angle_deg)
            mask_o2[jid]         = True

    return (
        active_kps,
        active_Ps,
        active_cams,
        triangulated_3d,
        reproj_errors,
        triangulation_angles,
        mask_o2,
    )


# =============================================================================
# Bloque __main__ -- test con videos reales + Matplotlib
# =============================================================================

if __name__ == "__main__":
    import cv2
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import proj3d

    from C00_calibration import CameraRig, as_opencv_distortion

    parser = argparse.ArgumentParser(
        description="Test del BodyTracker con videos reales y visualizacion Matplotlib"
    )
    parser.add_argument("--calib",      type=Path, required=True)
    parser.add_argument("--anthro",     type=Path, required=True)
    parser.add_argument("--cams",       type=Path, nargs="+", required=True)
    parser.add_argument("--cam-ids",    type=int,  nargs="+", required=True)
    parser.add_argument("--cam-frame-offsets", type=int, nargs="+", default=None,
                        help="Offset por video, en frames: lee cam_i en frame_idx + offset_i")
    parser.add_argument("--openpose",   type=Path, default=Path(r"C:\openpose\models"))
    parser.add_argument("--undistort-images-alpha", type=float, default=None,
                        help="Trabaja todo el pipeline 2D en frames undistorsionados con este alpha; 1 conserva FOV")
    parser.add_argument("--openpose-undistort-alpha", type=float, default=None,
                        help="Si se define, OpenPose corre en frames undistorsionados con este alpha; 1 conserva FOV")
    parser.add_argument("--fps",        type=float, default=30.0)
    parser.add_argument("--start-frame",type=int,   default=0)
    parser.add_argument("--conf-thresh",type=float, default=DEFAULT_CONF_THRESH)
    parser.add_argument("--max-reproj", type=float, default=DEFAULT_MAX_REPROJ_PX)
    parser.add_argument("--min-triangulation-angle", type=float, default=0.0,
                        help="Angulo minimo entre rayos para aceptar O2, en grados")
    parser.add_argument("--no-bone-enforce", action="store_true",
                        help="Desactiva la correccion post-frame de longitudes oseas")
    parser.add_argument("--bone-tol", type=float, default=DEFAULT_BONE_TOL,
                        help="Tolerancia relativa de longitudes oseas post-frame")
    parser.add_argument("--bone-iters", type=int, default=BONE_ENFORCE_ITERS,
                        help="Pasadas de correccion de longitudes oseas")
    parser.add_argument("--kalman-q-scale", type=float, default=1.0,
                        help="Escala de Q: <1 suaviza la prediccion, >1 la hace mas reactiva")
    parser.add_argument("--kalman-r-scale", type=float, default=1.0,
                        help="Escala de R: >1 desconfia mas de observaciones ruidosas")
    parser.add_argument("--kalman-fast", action="store_true",
                        help="Preset reactivo para sujeto con movimiento rapido")
    parser.add_argument("--kalman-direct-blend", type=float, default=0.0,
                        help="0..1: cuanto acerca una O2 directa al punto triangulado despues del update")
    parser.add_argument("--kalman-max-speed-scale", type=float, default=1.0,
                        help="Multiplica velocidades maximas internas del Kalman")
    parser.add_argument("--kalman-body-velocity-blend", type=float, default=0.25,
                        help="Peso del prior de velocidad global; baja esto si el filtro se queda atras")
    parser.add_argument("--kalman-stale-body-velocity-blend", type=float, default=1.0,
                        help="Peso de velocidad global cuando un joint lleva varios frames sin observarse")
    parser.add_argument("--no-pose-optimizer", action="store_true",
                        help="Desactiva el optimizador IK final")
    parser.add_argument("--pose-opt-max-nfev", type=int, default=DEFAULT_POSE_IK_MAX_NFEV,
                        help="Evaluaciones maximas de least_squares para el IK final")
    parser.add_argument("--viz-up", choices=["opencv", "y", "z", "minus-z", "x", "minus-x"],
                        default="opencv",
                        help="Eje vertical de la vista 3D. 'opencv' usa -Y como arriba.")
    parser.add_argument("--viz-min-radius", type=float, default=0.9,
                        help="Radio minimo de la caja 3D en metros")
    parser.add_argument("--viz-max-radius", type=float, default=3.0,
                        help="Radio maximo de la caja 3D en metros")
    parser.add_argument("--viz-follow-alpha", type=float, default=0.25,
                        help="Suavizado del centro/radio 3D: 1 sigue instantaneo, 0 congela")
    parser.add_argument("--viz-include-debug-limits", action="store_true",
                        help="Incluye cilindros/esferas debug al calcular limites 3D")
    parser.add_argument("--viz-camera-tilt-deg", type=float, default=0.0,
                        help="Correccion visual fija de pitch de la ZED en grados; prueba 20 o -20")
    parser.add_argument("--show-yolo-seg", action="store_true",
                        help="Dibuja segmentacion YOLO de persona sobre cada camara")
    parser.add_argument("--yolo-seg-model", type=str, default="yolo11n-seg.pt",
                        help="Modelo YOLO segmentacion, por ejemplo yolo11n-seg.pt o yolov8n-seg.pt")
    parser.add_argument("--yolo-seg-conf", type=float, default=0.35,
                        help="Confianza minima YOLO para mascara de persona")
    parser.add_argument("--yolo-seg-imgsz", type=int, default=416,
                        help="Tamano de inferencia YOLO")
    parser.add_argument("--yolo-seg-alpha", type=float, default=0.32,
                        help="Opacidad de la mascara YOLO dibujada")
    parser.add_argument("--yolo-seg-every", type=int, default=1,
                        help="Corre YOLO cada N frames y reutiliza la ultima mascara entre medias")
    parser.add_argument("--yolo-seg-device", type=str, default=None,
                        help="Dispositivo YOLO opcional: 0, cpu, cuda, etc.")
    parser.add_argument("--yolo-seg-half", action="store_true",
                        help="Usa FP16 en YOLO-seg cuando corre en GPU")
    parser.add_argument("--yolo-seg-workers", type=int, default=0,
                        help="Hilos para postproceso de mascaras; 0 usa numero de camaras")
    parser.add_argument("--o1a1-mask-samples", type=int, default=O1A1_MASK_SPHERE_SAMPLES,
                        help="Candidatos por radio para energia O1.A1 con mascara")
    parser.add_argument("--o1a1-cov-samples", type=int, default=O1A1_MASK_SEGMENT_SAMPLES,
                        help="Muestras del segmento ancla-joint para coverage O1.A1")
    parser.add_argument("--o1a1-lm-starts", type=int, default=O1A1_LM_STARTS,
                        help="Semillas iniciales que LM intenta refinar por joint O1.A1")
    parser.add_argument("--o1a1-lm-max-nfev", type=int, default=O1A1_LM_MAX_NFEV,
                        help="Evaluaciones maximas de LM por semilla O1.A1")
    parser.add_argument("--no-o1-mask-gate", action="store_true",
                        help="No filtra observaciones O1 con la mascara YOLO")
    parser.add_argument("--o1-mask-gate-margin-px", type=float, default=12.0,
                        help="Margen permitido fuera de la mascara para aceptar keypoint O1")
    parser.add_argument("--auto-play", action="store_true",
                        help="No espera tecla: avanza frames automaticamente")
    parser.add_argument("--display-every", type=int, default=1,
                        help="Redibuja Matplotlib cada N frames en auto-play")
    parser.add_argument("--step",       type=int,   default=1)
    args = parser.parse_args()

    O1A1_MASK_SPHERE_SAMPLES = max(32, int(args.o1a1_mask_samples))
    O1A1_MASK_SEGMENT_SAMPLES = max(3, int(args.o1a1_cov_samples))
    O1A1_LM_STARTS = max(1, int(args.o1a1_lm_starts))
    O1A1_LM_MAX_NFEV = max(5, int(args.o1a1_lm_max_nfev))

    if len(args.cams) != len(args.cam_ids):
        raise ValueError("--cams y --cam-ids deben tener el mismo numero de elementos.")
    if len(args.cams) < 2:
        raise ValueError("Necesitas al menos 2 camaras para triangular.")
    if args.cam_frame_offsets is None:
        args.cam_frame_offsets = [0] * len(args.cams)
    if len(args.cam_frame_offsets) != len(args.cams):
        raise ValueError("--cam-frame-offsets debe tener un valor por cada video en --cams.")
    args.yolo_seg_every = max(1, int(args.yolo_seg_every))
    args.yolo_seg_alpha = float(np.clip(args.yolo_seg_alpha, 0.0, 1.0))
    args.yolo_seg_workers = max(0, int(args.yolo_seg_workers))
    if args.undistort_images_alpha is not None:
        args.undistort_images_alpha = float(np.clip(args.undistort_images_alpha, 0.0, 1.0))
    if args.openpose_undistort_alpha is not None:
        args.openpose_undistort_alpha = float(np.clip(args.openpose_undistort_alpha, 0.0, 1.0))
    args.display_every = max(1, int(args.display_every))
    if args.kalman_fast:
        if args.kalman_q_scale == 1.0:
            args.kalman_q_scale = 10.0
        if args.kalman_r_scale == 1.0:
            args.kalman_r_scale = 0.35
        if args.kalman_direct_blend == 0.0:
            args.kalman_direct_blend = 0.55
        if args.kalman_max_speed_scale == 1.0:
            args.kalman_max_speed_scale = 2.5
        if args.kalman_body_velocity_blend == 0.25:
            args.kalman_body_velocity_blend = 0.05
        if args.kalman_stale_body_velocity_blend == 1.0:
            args.kalman_stale_body_velocity_blend = 0.35

    kalman_max_speeds = {
        name: float(speed) * args.kalman_max_speed_scale
        for name, speed in DEFAULT_MAX_SPEED_MS.items()
    }

    # 1. Calibracion
    print("\n[1] Cargando calibracion...")
    rig = CameraRig.load_json(args.calib)
    cam_objects_all, Ps_all = [], []
    for cam_id in args.cam_ids:
        cam = rig[cam_id]
        cam_objects_all.append(cam)
        Ps_all.append(np.asarray(cam.P, dtype=np.float64))
        print(f"    Cam {cam_id}: OK")

    # 2. Videos
    print("\n[2] Abriendo videos...")
    caps = []
    n_frames_by_cam = []
    frame_sizes_by_cam = []
    for path, cam_id in zip(args.cams, args.cam_ids):
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"No pude abrir: {path}")
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"    Cam {cam_id}: {path.name} | {n_frames} frames | {frame_w}x{frame_h}")
        caps.append(cap)
        n_frames_by_cam.append(n_frames)
        frame_sizes_by_cam.append((frame_w, frame_h))

    image_undistort_maps = None
    if args.undistort_images_alpha is not None:
        image_undistort_maps = []
        cam_objects_undistorted = []
        Ps_undistorted = []
        print(
            "\n[2.5] Todo el pipeline 2D usara frames undistorsionados "
            f"(alpha={args.undistort_images_alpha:g})."
        )
        for cam, (frame_w, frame_h) in zip(cam_objects_all, frame_sizes_by_cam):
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
            cam_objects_undistorted.append(undist_cam)
            Ps_undistorted.append(np.asarray(undist_cam.P, dtype=np.float64))
            print(
                f"    Cam {cam.camera_id}: newK fx={new_K[0,0]:.1f} "
                f"fy={new_K[1,1]:.1f} | dist=0"
            )
        cam_objects_all = cam_objects_undistorted
        Ps_all = Ps_undistorted

    openpose_undistort_maps = None
    if args.openpose_undistort_alpha is not None and image_undistort_maps is None:
        openpose_undistort_maps = []
        print(
            "\n[2.5] OpenPose usara frames undistorsionados "
            f"(alpha={args.openpose_undistort_alpha:g}) y remapeara keypoints a raw."
        )
        for cam, (frame_w, frame_h) in zip(cam_objects_all, frame_sizes_by_cam):
            new_K, _ = cv2.getOptimalNewCameraMatrix(
                cam.K,
                as_opencv_distortion(cam.dist),
                (frame_w, frame_h),
                args.openpose_undistort_alpha,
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
            openpose_undistort_maps.append((map_x, map_y))
            print(f"    Cam {cam.camera_id}: newK fx={new_K[0,0]:.1f} fy={new_K[1,1]:.1f}")

    first_valid_frame = max(0, max(-off for off in args.cam_frame_offsets))
    total_frames = min(
        n_frames - off
        for n_frames, off in zip(n_frames_by_cam, args.cam_frame_offsets)
    )
    if total_frames <= first_valid_frame:
        raise ValueError(
            "Los offsets dejan el rango de frames vacio. Revisa --cam-frame-offsets."
        )
    if any(off != 0 for off in args.cam_frame_offsets):
        offset_txt = ", ".join(
            f"cam{cam_id}:{off:+d}"
            for cam_id, off in zip(args.cam_ids, args.cam_frame_offsets)
        )
        print(f"    Offsets de video: {offset_txt}")
        print(
            "    Nota: offset positivo lee ese video mas adelante "
            "(frame_idx + offset)."
        )

    # 3. YOLO segmentacion opcional
    # Importar PyTorch/YOLO antes de OpenPose evita conflictos de DLL CUDA en Windows.
    yolo_seg_model = None
    if args.show_yolo_seg:
        print("\n[3] Inicializando YOLO-seg...")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "No encontre ultralytics. Instala YOLO con: "
                "py -3.10 -m pip install ultralytics"
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                "Ultralytics intento importar torch, pero PyTorch no pudo cargar "
                "sus DLLs CUDA. Revisa que estes usando el Python correcto y reinstala "
                "torch/torchvision/torchaudio para una misma version CUDA. Diagnostico:\n"
                "  py -3.10 check_yolo_env.py\n"
                "Reparacion tipica para tu Python 3.10:\n"
                "  py -3.10 -m pip uninstall -y torch torchvision torchaudio\n"
                "  py -3.10 -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118\n"
            ) from exc
        yolo_seg_model = YOLO(args.yolo_seg_model)
        print(
            f"    Modelo: {args.yolo_seg_model} | conf={args.yolo_seg_conf:g} "
            f"| imgsz={args.yolo_seg_imgsz} | cada {args.yolo_seg_every} frame(s) "
            f"| half={'on' if args.yolo_seg_half else 'off'} "
            f"| post_workers={args.yolo_seg_workers or len(args.cams)}"
        )
        print(
            "    O1.A1 mask energy: "
            f"samples={O1A1_MASK_SPHERE_SAMPLES}, "
            f"coverage_samples={O1A1_MASK_SEGMENT_SAMPLES}, "
            f"lm_starts={O1A1_LM_STARTS}, "
            f"lm_max_nfev={O1A1_LM_MAX_NFEV}"
        )
        print(
            "    O1 mask gate: "
            f"{'off' if args.no_o1_mask_gate else 'on'} "
            f"| margin={args.o1_mask_gate_margin_px:g}px"
        )

    # 3.5 OpenPose
    print("\n[3.5] Inicializando OpenPose...")
    wrapper = build_openpose_wrapper(str(args.openpose))

    # 4. Kalman + BodyTracker
    print("\n[4] Inicializando BodyTracker...")
    kalman = load_kalman_rig_from_files(
        str(args.anthro),
        fps=args.fps,
        max_speeds=kalman_max_speeds,
        process_noise_scale=args.kalman_q_scale,
        measurement_noise_scale=args.kalman_r_scale,
        body_velocity_blend=args.kalman_body_velocity_blend,
        stale_body_velocity_blend=args.kalman_stale_body_velocity_blend,
    )
    print(
        "    Kalman tuning: "
        f"Qx{args.kalman_q_scale:g}, Rx{args.kalman_r_scale:g}, "
        f"direct_blend={args.kalman_direct_blend:g}, "
        f"speedx{args.kalman_max_speed_scale:g}, "
        f"body_vel_blend={args.kalman_body_velocity_blend:g}"
    )

    with open(args.anthro) as f:
        anthr = json.load(f)
    bone_lengths = anthr.get("bone_lengths", {})
    neighbors    = build_neighbor_map()
    bone_reproj_values = [
        float(v) for v in anthr.get("bone_reproj_error", {}).values()
        if np.isfinite(float(v))
    ]
    projection_rms_px = (
        float(np.mean(bone_reproj_values))
        if bone_reproj_values else O1A1_CONE_RMS_PX
    )
    print(f"    RMS/error base para cono O1: {projection_rms_px:.2f} px")

    tracker = BodyTracker(
        kalman        = kalman,
        bone_lengths  = bone_lengths,
        neighbors     = neighbors,
        conf_thresh   = args.conf_thresh,
        max_reproj_px = args.max_reproj,
        pose_ik_config= PoseIKConfig(
            enabled  = not args.no_pose_optimizer,
            max_nfev = args.pose_opt_max_nfev,
        ),
        projection_rms_px = projection_rms_px,
        enforce_bone_lengths_enabled = not args.no_bone_enforce,
        bone_enforce_tol = args.bone_tol,
        bone_enforce_iters = args.bone_iters,
        kalman_direct_blend = args.kalman_direct_blend,
        o1_mask_gate_enabled = args.show_yolo_seg and not args.no_o1_mask_gate,
        o1_mask_gate_margin_px = args.o1_mask_gate_margin_px,
    )

    if args.cam_ids == [0, 1] or args.cam_ids == [1, 0]:
        print(
            "\n[AVISO] Estas usando solo el par estereo ZED (cam 0/1). "
            "La profundidad de OpenPose sera muy sensible al error 2D por el baseline pequeno. "
            "Para mejor Z usa tambien la RPI (cam 2) o sube --min-triangulation-angle.\n"
        )

    ACTIVE_LINES = [(ja, jb) for ja, jb, _ in BONES]

    # 5. Setup Matplotlib
    n_cams = len(args.cams)
    fig_h = max(9.5, 2.35 * n_cams + 2.4)

    fig = plt.figure(figsize=(18.5, fig_h))
    outer = fig.add_gridspec(
        1,
        2,
        width_ratios=[0.78, 2.35],
        wspace=0.05,
        left=0.025,
        right=0.985,
        top=0.965,
        bottom=0.045,
    )
    vgrid = outer[0, 0].subgridspec(n_cams, 1, hspace=0.08)

    video_axes = []
    for i in range(n_cams):
        ax = fig.add_subplot(vgrid[i, 0])
        ax.axis("off")
        video_axes.append(ax)

    right_grid = outer[0, 1].subgridspec(
        2,
        1,
        height_ratios=[3.9, 1.55],
        hspace=0.06,
    )
    ax3d = fig.add_subplot(right_grid[0, 0], projection="3d")
    bottom_grid = right_grid[1, 0].subgridspec(
        1,
        2,
        width_ratios=[1.35, 1.0],
        wspace=0.04,
    )
    ax_txt = fig.add_subplot(bottom_grid[0, 0])
    ax_legend = fig.add_subplot(bottom_grid[0, 1])
    ax_txt.axis("off")
    ax_legend.axis("off")

    last_key = [None]
    closed   = [False]
    view_center_3d = [None]
    view_radius_3d = [None]
    selected_joint = [None]
    current_pose_display = [None]
    current_valid_mask = [None]

    def on_key(ev):   last_key[0] = ev.key
    def on_close(ev): closed[0] = True
    def on_click(ev):
        if ev.inaxes is not ax3d or ev.x is None or ev.y is None:
            return
        pose_disp = current_pose_display[0]
        valid = current_valid_mask[0]
        if pose_disp is None or valid is None:
            return

        candidates = []
        proj = ax3d.get_proj()
        for jid in ACTIVE_JOINTS_SORTED:
            if jid >= len(valid) or not valid[jid]:
                continue
            x2, y2, _ = proj3d.proj_transform(
                pose_disp[jid, 0],
                pose_disp[jid, 1],
                pose_disp[jid, 2],
                proj,
            )
            sx, sy = ax3d.transData.transform((x2, y2))
            dist_px = float(np.hypot(sx - ev.x, sy - ev.y))
            candidates.append((dist_px, jid))

        if not candidates:
            return

        dist_px, jid = min(candidates, key=lambda item: item[0])
        if dist_px <= 28.0:
            selected_joint[0] = None if selected_joint[0] == jid else jid
            last_key[0] = "__redraw__"

    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("close_event",     on_close)
    fig.canvas.mpl_connect("button_press_event", on_click)

    plt.ion()
    plt.show(block=False)

    # 6. Color por estrategia Ox/Ax
    STRATEGY_COLOR = {
        "O2.direct": "#2ecc71",
        "O2.A0": "#2ecc71",
        "O2.A1": "#2ecc71",
        "O2.A2": "#2ecc71",
        "O1.A2": "#3498db",
        "O1.A1": "#85c1e9",
        "O1.A0": "#aab7b8",
        "O0.A2": "#e67e22",
        "O0.A1": "#f0b27a",
        "O0.A0": "#e74c3c",
    }

    def pick_person_yolo_mask(result, frame_shape, kp=None):
        """Elige una mascara de persona, prefiriendo la que cubre keypoints."""
        if result is None or result.masks is None or result.boxes is None:
            return None

        h, w = frame_shape[:2]
        polygons = result.masks.xy
        classes = result.boxes.cls.detach().cpu().numpy().astype(int)
        confs = result.boxes.conf.detach().cpu().numpy()

        valid_uv = []
        if kp is not None:
            for jid in ACTIVE_JOINTS_SORTED:
                if jid < kp.shape[0] and kp[jid, 2] >= args.conf_thresh:
                    u = int(round(kp[jid, 0]))
                    v = int(round(kp[jid, 1]))
                    if 0 <= u < w and 0 <= v < h:
                        valid_uv.append((u, v))

        best_score = -np.inf
        best_mask = None
        for poly_xy, cls_id, conf in zip(polygons, classes, confs):
            if cls_id != 0 or float(conf) < args.yolo_seg_conf:
                continue

            if poly_xy is None or len(poly_xy) < 3:
                continue

            poly = np.asarray(poly_xy, dtype=np.float32)
            poly[:, 0] = np.clip(poly[:, 0], 0, w - 1)
            poly[:, 1] = np.clip(poly[:, 1], 0, h - 1)

            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 1)
            mask = mask.astype(bool)

            area = float(np.count_nonzero(mask))
            if area <= 0.0:
                continue

            covered = 0
            if valid_uv:
                covered = sum(1 for u, v in valid_uv if mask[v, u])
                score = covered * 100000.0 + float(conf) * 1000.0 + area / max(h * w, 1)
            else:
                score = float(conf) * 1000.0 + area / max(h * w, 1)

            if score > best_score:
                best_score = score
                best_mask = {
                    "mask": mask,
                    "conf": float(conf),
                    "sdt": (
                        distance_transform_edt(~mask)
                        - distance_transform_edt(mask)
                    ).astype(np.float32),
                }

        return best_mask

    def run_yolo_segmentation(frames, keypoints_all):
        if yolo_seg_model is None:
            return [None] * len(frames)

        predict_kwargs = {
            "conf": args.yolo_seg_conf,
            "imgsz": args.yolo_seg_imgsz,
            "classes": [0],
            "verbose": False,
        }
        if args.yolo_seg_device:
            predict_kwargs["device"] = args.yolo_seg_device
        if args.yolo_seg_half:
            predict_kwargs["half"] = True

        results = yolo_seg_model.predict(frames, **predict_kwargs)
        work_items = list(zip(results, frames, keypoints_all))
        workers = args.yolo_seg_workers or len(work_items)
        workers = max(1, min(int(workers), len(work_items)))
        if workers == 1:
            return [
                pick_person_yolo_mask(result, frame.shape, kp)
                for result, frame, kp in work_items
            ]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(
                lambda item: pick_person_yolo_mask(item[0], item[1].shape, item[2]),
                work_items,
            ))

    def draw_yolo_mask_overlay(img, mask, color=(255, 80, 0)):
        if isinstance(mask, dict):
            mask = mask.get("mask")
        if mask is None:
            return img
        overlay = img.copy()
        overlay[mask] = color
        out = cv2.addWeighted(overlay, args.yolo_seg_alpha, img, 1.0 - args.yolo_seg_alpha, 0)

        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(out, contours, -1, color, 2)
        return out

    def base_strategy_key(key):
        """Devuelve la llave base de color para una estrategia."""
        if key == "O2.direct":
            return key
        parts = str(key).split(".")
        return ".".join(parts[:2]) if len(parts) >= 2 else str(key)

    def apply_display_camera_tilt(pts_disp):
        """Aplica solo en visualizacion un pitch fijo alrededor del eje X lateral."""
        tilt_deg = float(args.viz_camera_tilt_deg)
        if abs(tilt_deg) < 1e-9:
            return pts_disp

        theta = np.deg2rad(tilt_deg)
        c, s = np.cos(theta), np.sin(theta)
        rot_x = np.array([
            [1.0, 0.0, 0.0],
            [0.0, c, -s],
            [0.0, s, c],
        ], dtype=float)
        return np.asarray(pts_disp, dtype=float) @ rot_x.T

    def xyz_to_display(pose_xyz):
        """Convierte coords mundo/camara a una vista Matplotlib legible."""
        xyz = np.asarray(pose_xyz, dtype=float)
        out = np.empty_like(xyz, dtype=float)

        if args.viz_up == "opencv":
            # OpenCV/camara: X derecha, Y abajo, Z profundidad.
            # Para visualizar cuerpo erguido usamos -Y como alto.
            out[..., 0] = xyz[..., 0]
            out[..., 1] = xyz[..., 2]
            out[..., 2] = -xyz[..., 1]
        elif args.viz_up == "y":
            out[..., 0] = xyz[..., 0]
            out[..., 1] = xyz[..., 2]
            out[..., 2] = xyz[..., 1]
        elif args.viz_up == "z":
            out[..., 0] = xyz[..., 0]
            out[..., 1] = xyz[..., 1]
            out[..., 2] = xyz[..., 2]
        elif args.viz_up == "minus-z":
            out[..., 0] = xyz[..., 0]
            out[..., 1] = xyz[..., 1]
            out[..., 2] = -xyz[..., 2]
        elif args.viz_up == "x":
            out[..., 0] = xyz[..., 2]
            out[..., 1] = xyz[..., 1]
            out[..., 2] = xyz[..., 0]
        elif args.viz_up == "minus-x":
            out[..., 0] = xyz[..., 2]
            out[..., 1] = xyz[..., 1]
            out[..., 2] = -xyz[..., 0]
        else:
            raise ValueError(f"viz_up no soportado: {args.viz_up}")

        return apply_display_camera_tilt(out)

    def display_axis_labels():
        if args.viz_up == "opencv":
            return ("X lateral (m)", "Z profundidad (m)", "-Y alto (m)")
        if args.viz_up == "y":
            return ("X lateral (m)", "Z profundidad (m)", "Y alto (m)")
        if args.viz_up == "z":
            return ("X (m)", "Y (m)", "Z alto (m)")
        if args.viz_up == "minus-z":
            return ("X (m)", "Y (m)", "-Z alto (m)")
        if args.viz_up == "x":
            return ("Z (m)", "Y (m)", "X alto (m)")
        return ("Z (m)", "Y (m)", "-X alto (m)")

    def set_stable_y_up_axes(ax, pts_xyz):
        pts_disp = xyz_to_display(pts_xyz)
        pts_disp = pts_disp[np.all(np.isfinite(pts_disp), axis=1)]
        if len(pts_disp) == 0:
            return

        lo = np.percentile(pts_disp, 8, axis=0)
        hi = np.percentile(pts_disp, 92, axis=0)
        target_center = (lo + hi) / 2.0
        target_radius = max(float(np.max(hi - lo) / 2.0) * 1.35, args.viz_min_radius)
        target_radius = min(target_radius, args.viz_max_radius)

        alpha = float(np.clip(args.viz_follow_alpha, 0.0, 1.0))
        if view_center_3d[0] is None:
            view_center_3d[0] = target_center
            view_radius_3d[0] = target_radius
        else:
            view_center_3d[0] = (
                (1.0 - alpha) * view_center_3d[0]
                + alpha * target_center
            )
            view_radius_3d[0] = (
                (1.0 - alpha) * view_radius_3d[0]
                + alpha * target_radius
            )

        center = view_center_3d[0]
        radius = view_radius_3d[0]
        ax.set_xlim(center[0] - radius, center[0] + radius)
        ax.set_ylim(center[1] - radius, center[1] + radius)
        ax.set_zlim(center[2] - radius, center[2] + radius)
        ax.set_box_aspect((1, 1, 1))

    def draw_local_uncertainty_cone(
        ax,
        state: JointState,
        color: str,
        label: str,
        length: float = 0.45,
        rings: int = 5,
        segments: int = 32,
    ) -> list[np.ndarray]:
        """Dibuja el cono O1 alrededor del punto estimado, sin abrir hasta la camara."""
        if state is None or state.obs_level != ObsLevel.O1:
            return []
        if state.ray_origin is None or state.ray_dir is None:
            return []

        ro = np.asarray(state.ray_origin, dtype=float)
        rd = np.asarray(state.ray_dir, dtype=float)
        rd_norm = np.linalg.norm(rd)
        if rd_norm < 1e-12:
            return []
        axis = rd / rd_norm

        if np.all(np.isfinite(state.position)):
            center_t = max(float(np.dot(state.position - ro, axis)), 0.0)
        else:
            center_t = 1.0

        half_angle = state.ray_cone_half_angle_rad
        if not np.isfinite(half_angle):
            half_angle = np.deg2rad(O1A1_CONE_MIN_HALF_ANGLE_DEG)
        half_angle = float(np.clip(
            half_angle,
            np.deg2rad(O1A1_CONE_MIN_HALF_ANGLE_DEG),
            np.deg2rad(O1A1_CONE_MAX_HALF_ANGLE_DEG),
        ))

        start_t = max(center_t - 0.5 * length, 0.0)
        end_t = center_t + 0.5 * length
        t_vals = np.linspace(start_t, end_t, rings)
        theta = np.linspace(0.0, 2.0 * np.pi, segments)

        basis_a = np.cross(axis, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(basis_a) < 1e-9:
            basis_a = np.cross(axis, np.array([0.0, 1.0, 0.0]))
        basis_a = basis_a / np.linalg.norm(basis_a)
        basis_b = np.cross(axis, basis_a)

        cone_xyz = np.empty((rings, segments, 3), dtype=float)
        for i, t in enumerate(t_vals):
            ring_center = ro + t * axis
            radius = max(t, 0.0) * np.tan(half_angle)
            cone_xyz[i] = (
                ring_center
                + radius * np.cos(theta)[:, None] * basis_a
                + radius * np.sin(theta)[:, None] * basis_b
            )

        cone_disp = xyz_to_display(cone_xyz)
        ax.plot_wireframe(
            cone_disp[:, :, 0],
            cone_disp[:, :, 1],
            cone_disp[:, :, 2],
            color=color,
            linewidth=0.65,
            alpha=0.55,
            rstride=1,
            cstride=4,
            zorder=2,
        )

        axis_xyz = np.vstack([ro + start_t * axis, ro + end_t * axis])
        axis_disp = xyz_to_display(axis_xyz)
        ax.plot(
            axis_disp[:, 0],
            axis_disp[:, 1],
            axis_disp[:, 2],
            color=color,
            linestyle=":",
            linewidth=1.2,
            alpha=0.45,
            zorder=3,
        )

        if np.all(np.isfinite(state.position)):
            ax.scatter(*xyz_to_display(state.position), color=color, s=28, marker="x", zorder=7)

        text_anchor = cone_disp[-1, 0]
        ax.text(
            text_anchor[0],
            text_anchor[1],
            text_anchor[2],
            f"{label} cone {np.degrees(half_angle):.2f}deg",
            color=color,
            fontsize=8,
        )
        return [cone_xyz.reshape(-1, 3), axis_xyz]

    def draw_o1a1_search_cylinders(ax) -> list[np.ndarray]:
        """Dibuja cilindros de busqueda O1.A1: eje=rayo, radio=distancia rayo-ancla."""
        cylinder_points = []
        styles = {
            3: ("RElbow", "#00d1ff"),
            4: ("RWrist", "#00a6ff"),
            6: ("LElbow", "#ff4fd8"),
            7: ("LWrist", "#ff7bd8"),
            10: ("RHip", "#9b59b6"),
            13: ("LHip", "#b565d9"),
        }

        for jid in ACTIVE_JOINTS_SORTED:
            s = tracker.states.get(jid)
            if s is None or s.strategy_key != "O1.A1":
                continue
            if s.ray_origin is None or s.ray_dir is None:
                continue

            anchor_id = s.strategy_anchor if isinstance(s.strategy_anchor, int) else s.best_anchor
            anchor_s = tracker.states.get(anchor_id) if anchor_id is not None else None
            if anchor_s is None or not np.all(np.isfinite(anchor_s.position)):
                continue

            L = bone_lengths.get(bone_key(jid, anchor_id))
            if L is None or L <= 0.0:
                continue

            ro = np.asarray(s.ray_origin, dtype=float).reshape(3)
            rd = np.asarray(s.ray_dir, dtype=float).reshape(3)
            rd_norm = float(np.linalg.norm(rd))
            if rd_norm < 1e-12:
                continue
            rd = rd / rd_norm
            anchor = np.asarray(anchor_s.position, dtype=float).reshape(3)
            cyl_radius, t_anchor, _ = o1a1_cylinder_search_radius(
                anchor,
                ro,
                rd,
                L,
                s.ray_cone_half_angle_rad,
            )
            if not np.isfinite(cyl_radius):
                continue

            u, v = _orthonormal_basis_from_axis(rd)
            t0 = max(t_anchor - L, 0.0)
            t1 = t_anchor + L
            t_vals = np.linspace(t0, t1, 18)
            theta = np.linspace(0.0, 2.0 * np.pi, 36)
            cyl_xyz = np.empty((len(t_vals), len(theta), 3), dtype=float)
            for i, t in enumerate(t_vals):
                center = ro + t * rd
                cyl_xyz[i] = (
                    center
                    + cyl_radius * np.cos(theta)[:, None] * u
                    + cyl_radius * np.sin(theta)[:, None] * v
                )

            color = styles.get(jid, (JOINT_NAMES.get(jid, f"J{jid}"), "#85c1e9"))[1]
            label = styles.get(jid, (JOINT_NAMES.get(jid, f"J{jid}"), color))[0]
            cyl_disp = xyz_to_display(cyl_xyz)
            ax.plot_wireframe(
                cyl_disp[:, :, 0],
                cyl_disp[:, :, 1],
                cyl_disp[:, :, 2],
                color=color,
                linewidth=0.55,
                alpha=0.38,
                rstride=2,
                cstride=5,
                zorder=1,
            )
            axis_xyz = np.vstack([ro + t0 * rd, ro + t1 * rd])
            axis_disp = xyz_to_display(axis_xyz)
            ax.plot(
                axis_disp[:, 0],
                axis_disp[:, 1],
                axis_disp[:, 2],
                color=color,
                linestyle=":",
                linewidth=1.2,
                alpha=0.55,
                zorder=2,
            )
            text_anchor = cyl_disp[-1, 0]
            ax.text(
                text_anchor[0],
                text_anchor[1],
                text_anchor[2],
                f"{label} cyl",
                color=color,
                fontsize=8,
            )
            cylinder_points.append(cyl_xyz.reshape(-1, 3))
            cylinder_points.append(axis_xyz)

        return cylinder_points

    def draw_elbow_anatomical_circles(ax) -> list[np.ndarray]:
        """Dibuja los circulos anatomicos de codos cuando sus dos anclas existen."""
        circle_points_xyz = []
        elbow_styles = {
            3: ("RElbow", "#00d1ff"),
            6: ("LElbow", "#ff4fd8"),
        }

        for jid, (label, color) in elbow_styles.items():
            s = tracker.states.get(jid)
            if s is None:
                continue

            pair = s.best_anchor_pair
            if pair is None:
                rule_pairs = ANCHOR_RULES.get(jid, {}).get("pairs", [])
                pair = rule_pairs[0] if rule_pairs else None
            if pair is None:
                continue

            anc_a_id, anc_b_id = pair
            anc_a = tracker.states.get(anc_a_id)
            anc_b = tracker.states.get(anc_b_id)
            if anc_a is None or anc_b is None:
                continue
            if not (np.all(np.isfinite(anc_a.position))
                    and np.all(np.isfinite(anc_b.position))):
                continue

            ra = bone_lengths.get(bone_key(jid, anc_a_id))
            rb = bone_lengths.get(bone_key(jid, anc_b_id))
            if ra is None or rb is None:
                continue

            circle_xyz, valid_circle = sample_anatomical_circle(
                anc_a.position,
                ra,
                anc_b.position,
                rb,
                n_samples=128,
            )
            circle_points_xyz.append(circle_xyz)

            circle_disp = xyz_to_display(circle_xyz)
            linestyle = "-" if valid_circle else "--"
            alpha = 0.95 if valid_circle else 0.65
            ax.plot(
                circle_disp[:, 0],
                circle_disp[:, 1],
                circle_disp[:, 2],
                color=color,
                linestyle=linestyle,
                linewidth=2.2,
                alpha=alpha,
                zorder=3,
            )

            # Marcar el centro del circulo para que sea facil leer el plano.
            center_xyz, _, _, _ = anatomical_circle_geometry(
                anc_a.position, ra, anc_b.position, rb
            )
            center_disp = xyz_to_display(center_xyz)
            ax.scatter(*center_disp, color=color, s=18, marker="x", alpha=alpha, zorder=4)

            if s.obs_level == ObsLevel.O1:
                cone_len = max(float(ra + rb), 0.25)
                circle_points_xyz.extend(
                    draw_local_uncertainty_cone(
                        ax,
                        s,
                        color=color,
                        label=label,
                        length=cone_len,
                    )
                )

            text_anchor = circle_disp[0]
            ax.text(
                text_anchor[0],
                text_anchor[1],
                text_anchor[2],
                label,
                color=color,
                fontsize=8,
            )

        return circle_points_xyz

    def draw_right_elbow_observation_cone(ax) -> list[np.ndarray]:
        """Dibuja el cono O1 local del codo derecho."""
        s = tracker.states.get(3)  # RElbow
        return draw_local_uncertainty_cone(
            ax,
            s,
            color="#00d1ff",
            label="RElbow",
            length=0.45,
        )

    def draw_right_shoulder_elbow_sphere(ax) -> list[np.ndarray]:
        """Dibuja la esfera centrada en RShoulder con radio RShoulder-RElbow."""
        shoulder = tracker.states.get(2)  # RShoulder
        if shoulder is None or not np.all(np.isfinite(shoulder.position)):
            return []

        radius = bone_lengths.get(bone_key(2, 3))
        if radius is None or radius <= 0.0:
            return []

        u = np.linspace(0.0, 2.0 * np.pi, 28)
        v = np.linspace(0.0, np.pi, 14)
        x = shoulder.position[0] + radius * np.outer(np.cos(u), np.sin(v))
        y = shoulder.position[1] + radius * np.outer(np.sin(u), np.sin(v))
        z = shoulder.position[2] + radius * np.outer(np.ones_like(u), np.cos(v))
        sphere_xyz = np.stack([x, y, z], axis=-1)
        sphere_disp = xyz_to_display(sphere_xyz)

        ax.plot_wireframe(
            sphere_disp[:, :, 0],
            sphere_disp[:, :, 1],
            sphere_disp[:, :, 2],
            color="#7f8c8d",
            linewidth=0.45,
            alpha=0.32,
            rstride=2,
            cstride=2,
            zorder=1,
        )
        return [sphere_xyz.reshape(-1, 3)]

    def draw_left_bigtoe_observation_cone(ax) -> list[np.ndarray]:
        """Dibuja el cono O1 local del dedo gordo izquierdo."""
        s = tracker.states.get(19)  # LBigToe
        return draw_local_uncertainty_cone(
            ax,
            s,
            color="#9b59b6",
            label="LBigToe",
            length=0.35,
        )

    def draw_left_ankle_bigtoe_sphere(ax) -> list[np.ndarray]:
        """Dibuja la esfera centrada en LAnkle con radio LAnkle-LBigToe."""
        ankle = tracker.states.get(14)  # LAnkle
        if ankle is None or not np.all(np.isfinite(ankle.position)):
            return []

        radius = bone_lengths.get(bone_key(14, 19))
        if radius is None or radius <= 0.0:
            return []

        u = np.linspace(0.0, 2.0 * np.pi, 30)
        v = np.linspace(0.0, np.pi, 15)
        x = ankle.position[0] + radius * np.outer(np.cos(u), np.sin(v))
        y = ankle.position[1] + radius * np.outer(np.sin(u), np.sin(v))
        z = ankle.position[2] + radius * np.outer(np.ones_like(u), np.cos(v))
        sphere_xyz = np.stack([x, y, z], axis=-1)
        sphere_disp = xyz_to_display(sphere_xyz)

        ax.plot_wireframe(
            sphere_disp[:, :, 0],
            sphere_disp[:, :, 1],
            sphere_disp[:, :, 2],
            color="#9b59b6",
            linewidth=0.55,
            alpha=0.42,
            rstride=2,
            cstride=2,
            zorder=1,
        )
        ankle_disp = xyz_to_display(ankle.position)
        ax.scatter(*ankle_disp, color="#9b59b6", s=28, marker="o", zorder=6)
        ax.text(
            sphere_disp[0, 0, 0],
            sphere_disp[0, 0, 1],
            sphere_disp[0, 0, 2],
            "LAnkle-LBigToe sphere",
            color="#9b59b6",
            fontsize=8,
        )
        return [sphere_xyz.reshape(-1, 3)]

    # 7. Bucle principal
    frame_idx = max(args.start_frame, first_valid_frame)
    yolo_seg_masks = [None] * n_cams
    if frame_idx != args.start_frame:
        print(
            f"[INFO] start-frame ajustado de {args.start_frame} a {frame_idx} "
            "por offsets negativos."
        )
    print("\nControles:")
    if args.auto_play:
        print("    auto-play activo   -> avanza sin esperar tecla")
        print("    q / escape         -> salir si la ventana recibe tecla\n")
    else:
        print("    n / space / enter  -> siguiente frame")
        print("    a  -> +10 frames    d  -> +100 frames")
        print("    v  -> recentrar vista 3D")
        print("    r  -> reiniciar tracker")
        print("    q / escape         -> salir\n")

    while frame_idx < total_frames:
        if closed[0] or not plt.fignum_exists(fig.number):
            break

        frames = []
        current_frame_numbers = []
        for cap, cam_id, offset in zip(caps, args.cam_ids, args.cam_frame_offsets):
            read_frame_idx = int(frame_idx + offset)
            cap.set(cv2.CAP_PROP_POS_FRAMES, read_frame_idx)
            ok, fr = cap.read()
            if not ok:
                frames = None
                break
            current_frame_numbers.append(read_frame_idx)
            frames.append(fr)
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
        for cam_idx, (frame, cam_id) in enumerate(zip(frames_for_processing, args.cam_ids)):
            if openpose_undistort_maps is not None:
                map_x, map_y = openpose_undistort_maps[cam_idx]
                frame_for_openpose = cv2.remap(
                    frames[cam_idx],
                    map_x,
                    map_y,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                )
                kp = detect_pose(wrapper, frame_for_openpose)
                kp = remap_keypoints_with_inverse_maps(kp, map_x, map_y)
            else:
                kp = detect_pose(wrapper, frame)
            if kp is not None and kp.shape[0] != NUM_JOINTS:
                kp = None
            keypoints_all.append(kp)

        n_detected = sum(1 for kp in keypoints_all if kp is not None)

        if args.show_yolo_seg:
            if (frame_idx - args.start_frame) % args.yolo_seg_every == 0:
                yolo_seg_masks = run_yolo_segmentation(frames_for_processing, keypoints_all)
            n_masks = sum(1 for mask in yolo_seg_masks if mask is not None)
        else:
            n_masks = 0

        active_kps, active_Ps, active_cams, tri3d, reproj_errs, tri_angles, mask_o2 = \
            prepare_frame_observations(
                keypoints_all, Ps_all, cam_objects_all,
                args.conf_thresh, args.max_reproj, args.min_triangulation_angle,
            )

        pose = tracker.process_frame(
            keypoints_per_cam = keypoints_all,
            Ps                = Ps_all,
            cam_objects       = cam_objects_all,
            triangulated_3d   = tri3d,
            reproj_errors     = reproj_errs,
            triangulation_angles = tri_angles,
            mask_o2           = mask_o2,
            mask_infos        = yolo_seg_masks if args.show_yolo_seg else None,
        )

        counts = tracker.strategy_counts()

        n_o2 = sum(v for k, v in counts.items() if k.startswith("O2"))
        n_o1 = sum(v for k, v in counts.items() if k.startswith("O1"))
        n_o0 = sum(v for k, v in counts.items() if k.startswith("O0"))
        angle_values = [
            float(v) for v in tri_angles.values()
            if np.isfinite(float(v))
        ]
        angle_txt = (
            f"ang_min={min(angle_values):.2f}deg"
            if angle_values else "ang_min=---"
        )
        o1_energy_console_parts = []
        for jid in ACTIVE_JOINTS_SORTED:
            s = tracker.states[jid]
            if s.strategy_key not in ("O1.A1", "O1.A2") and not s.o1a1_metrics:
                continue
            m = s.o1a1_metrics or {}
            if not m:
                continue
            name = JOINT_NAMES.get(jid, f"J{jid}")[:7]
            cost = float(m.get("cost", np.nan))
            improvement = float(m.get("lm_improvement", np.nan))
            reproj = float(m.get("reproj_error_px", np.nan))
            status = "BAD" if bool(m.get("unreliable", False)) else "ok"
            strategy = str(s.strategy_key or "?").replace("O1.", "")
            o1_energy_console_parts.append(
                f"{name}:{strategy}:{status} E={cost:.2f} "
                f"LM={int(m.get('lm_successes', 0))}/{int(m.get('lm_attempts', 0))} "
                f"d={improvement:.2f} rp={reproj:.1f}px "
                f"seed={str(m.get('seed_source', '?'))[:4]}"
            )
            if len(o1_energy_console_parts) >= 3:
                break
        o1_energy_console_txt = (
            " | O1E " + " ; ".join(o1_energy_console_parts)
            if o1_energy_console_parts else ""
        )

        print(
            f"Frame {frame_idx:05d} | cams={n_detected}/{n_cams} | "
            f"seg={n_masks}/{n_cams} | "
            f"O2={n_o2:02d} O1={n_o1:02d} O0={n_o0:02d} | "
            f"{angle_txt} | {tracker.pose_ik_summary()}{o1_energy_console_txt}"
        )

        should_display = (
            not args.auto_play
            or ((frame_idx - args.start_frame) % args.display_every == 0)
        )
        if not should_display:
            frame_idx += args.step
            continue

        # Dibujar videos 2D
        for ax in video_axes:
            ax.clear(); ax.axis("off")
        for i, (ax, frame, kp) in enumerate(zip(video_axes, frames_for_processing, keypoints_all)):
            img = frame.copy()
            if args.show_yolo_seg:
                img = draw_yolo_mask_overlay(img, yolo_seg_masks[i])
            if kp is not None:
                for jid in ACTIVE_JOINTS_SORTED:
                    if jid < kp.shape[0] and kp[jid, 2] >= args.conf_thresh:
                        u, v = int(kp[jid, 0]), int(kp[jid, 1])
                        cv2.circle(img, (u, v), 4, (0, 255, 0), -1)
                for ja, jb in ACTIVE_LINES:
                    if ja < kp.shape[0] and jb < kp.shape[0]:
                        if kp[ja,2] >= args.conf_thresh and kp[jb,2] >= args.conf_thresh:
                            cv2.line(img,
                                     (int(kp[ja,0]), int(kp[ja,1])),
                                     (int(kp[jb,0]), int(kp[jb,1])),
                                     (0,200,0), 2)
            sel_jid = selected_joint[0]
            if sel_jid is not None and sel_jid < pose.shape[0] and np.all(np.isfinite(pose[sel_jid])):
                uv_proj = cam_objects_all[i].project(pose[sel_jid])
                u_proj, v_proj = int(round(uv_proj[0])), int(round(uv_proj[1]))
                h, w = img.shape[:2]
                in_img = 0 <= u_proj < w and 0 <= v_proj < h
                if in_img:
                    cv2.drawMarker(
                        img,
                        (u_proj, v_proj),
                        (255, 0, 255),
                        markerType=cv2.MARKER_CROSS,
                        markerSize=22,
                        thickness=2,
                    )
                    cv2.circle(img, (u_proj, v_proj), 10, (255, 0, 255), 2)
                    label = JOINT_NAMES.get(sel_jid, f"J{sel_jid}")
                    cv2.putText(
                        img,
                        f"{label} reproj",
                        (min(u_proj + 12, w - 160), max(v_proj - 12, 18)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (255, 0, 255),
                        2,
                        cv2.LINE_AA,
                    )
                if kp is not None and sel_jid < kp.shape[0] and kp[sel_jid, 2] >= args.conf_thresh:
                    u_det, v_det = int(round(kp[sel_jid, 0])), int(round(kp[sel_jid, 1]))
                    cv2.circle(img, (u_det, v_det), 7, (0, 255, 255), 2)
                    if in_img:
                        cv2.line(img, (u_det, v_det), (u_proj, v_proj), (255, 0, 255), 1)
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(
                f"Cam {args.cam_ids[i]} | fr {current_frame_numbers[i]}",
                fontsize=9,
            )
            ax.axis("off")

        # Dibujar 3D
        ax3d.clear()
        valid = np.all(np.isfinite(pose), axis=1)
        pose_disp = xyz_to_display(pose)
        current_pose_display[0] = pose_disp.copy()
        current_valid_mask[0] = valid.copy()

        for jid in ACTIVE_JOINTS_SORTED:
            if not valid[jid]:
                continue
            s    = tracker.states[jid]
            key  = tracker._strategy_label(s)
            col  = STRATEGY_COLOR.get(base_strategy_key(key), "#888888")
            ax3d.scatter(*pose_disp[jid], color=col, s=25, zorder=5)
            if selected_joint[0] == jid:
                ax3d.scatter(
                    *pose_disp[jid],
                    color="#ff00ff",
                    s=130,
                    marker="o",
                    edgecolors="black",
                    linewidths=0.8,
                    zorder=9,
                )
                ax3d.text(
                    pose_disp[jid, 0],
                    pose_disp[jid, 1],
                    pose_disp[jid, 2],
                    f" {JOINT_NAMES.get(jid, f'J{jid}')}",
                    color="#ff00ff",
                    fontsize=9,
                    zorder=10,
                )

        for ja, jb in ACTIVE_LINES:
            if valid[ja] and valid[jb]:
                sa = tracker.states.get(ja)
                sb = tracker.states.get(jb)
                ka = tracker._strategy_label(sa) if sa else None
                kb = tracker._strategy_label(sb) if sb else None
                col = STRATEGY_COLOR.get(base_strategy_key(ka or kb), "#aaaaaa")
                ax3d.plot(
                    [pose_disp[ja,0], pose_disp[jb,0]],
                    [pose_disp[ja,1], pose_disp[jb,1]],
                    [pose_disp[ja,2], pose_disp[jb,2]],
                    color=col, linewidth=1.5, alpha=0.9
                )

        shoulder_sphere_points = draw_right_shoulder_elbow_sphere(ax3d)
        o1a1_cylinder_points = draw_o1a1_search_cylinders(ax3d)
        #left_bigtoe_sphere_points = draw_left_ankle_bigtoe_sphere(ax3d)
        #left_bigtoe_cone_points = draw_left_bigtoe_observation_cone(ax3d)

        pts = pose[valid]
        axis_pts = [pts] if len(pts) else []
        if args.viz_include_debug_limits:
            axis_pts.extend(p for p in shoulder_sphere_points if len(p))
            axis_pts.extend(p for p in o1a1_cylinder_points if len(p))
            #axis_pts.extend(p for p in left_bigtoe_sphere_points if len(p))
            #axis_pts.extend(p for p in left_bigtoe_cone_points if len(p))
        if axis_pts:
            set_stable_y_up_axes(ax3d, np.vstack(axis_pts))

        xlabel, ylabel, zlabel = display_axis_labels()
        ax3d.set_xlabel(xlabel)
        ax3d.set_ylabel(ylabel)
        ax3d.set_zlabel(zlabel)
        ax3d.set_title(f"BodyTracker -- frame {frame_idx}", fontsize=10)
        ax3d.view_init(elev=18, azim=-70)

        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        legend_items = [
            Patch(color="#2ecc71", label="O2.direct -- triangulado"),
            Patch(color="#3498db", label="O1.A2 -- rayo + anclas"),
            Patch(color="#85c1e9", label="O1.A1 -- cilindro + esfera"),
            Patch(color="#e67e22", label="O0.A2 -- Kalman + ancla A2"),
            Patch(color="#f0b27a", label="O0.A1 -- Kalman + 1 esfera"),
            Patch(color="#e74c3c", label="O0.A0 -- Kalman puro"),
            Line2D([0], [0], color="#9b59b6", linestyle=":", linewidth=2.4,
                   label="LBigToe -- cono/esfera"),
        ]
        ax_legend.clear()
        ax_legend.axis("off")
        ax_legend.legend(
            handles=legend_items,
            loc="center left",
            fontsize=8.5,
            frameon=True,
            title="Estrategias",
            title_fontsize=9.5,
            borderpad=0.8,
            labelspacing=0.65,
            handlelength=1.8,
        )

        # Panel de texto
        ax_txt.clear(); ax_txt.axis("off")

        reproj_lines = []
        for jid in ACTIVE_JOINTS_SORTED:
            s = tracker.states[jid]
            if np.isfinite(s.reproj_error):
                name = JOINT_NAMES.get(jid, f"J{jid}")
                angle = (
                    f"{s.triangulation_angle_deg:4.1f}deg"
                    if np.isfinite(s.triangulation_angle_deg) else " --- "
                )
                reproj_lines.append(
                    f"  {name[:10]:10s}: {s.reproj_error:5.1f}px {angle}"
                )

        def fmt_sign(value):
            if value is None:
                return "."
            return "+" if value > 0 else "-"

        o1a2_debug_lines = []
        for jid in (3, 6):
            s = tracker.states[jid]
            name = JOINT_NAMES.get(jid, f"J{jid}")
            quality = s.o1a2_geometry_quality
            q_txt = f"{quality:.2f}" if np.isfinite(quality) else "nan"
            o1a2_debug_lines.append(
                f"  {name[:7]:7s}: prev={fmt_sign(s.o1a2_sign_previous)} "
                f"cur={fmt_sign(s.o1a2_sign_current)} q={q_txt} "
                f"sign={int(s.o1a2_used_sign)} fb={int(s.o1a2_used_fallback)} "
                f"low={int(s.o1a2_low_confidence)} {s.o1a2_debug_reason}"
            )

        o1_energy_error_lines = []
        for jid in ACTIVE_JOINTS_SORTED:
            s = tracker.states[jid]
            if s.strategy_key not in ("O1.A1", "O1.A2") and not s.o1a1_metrics:
                continue
            m = s.o1a1_metrics or {}
            if not m:
                continue
            residuals = m.get("residuals", {})
            name = JOINT_NAMES.get(jid, f"J{jid}")[:8]
            cost = float(m.get("cost", np.nan))
            init_cost = float(m.get("lm_initial_best_cost", np.nan))
            final_cost = float(m.get("lm_final_best_cost", np.nan))
            improvement = float(m.get("lm_improvement", np.nan))
            reproj = float(m.get("reproj_error_px", np.nan))
            status = "BAD" if bool(m.get("unreliable", False)) else "ok "
            strategy = str(s.strategy_key or "?").replace("O1.", "")
            o1_energy_error_lines.append(
                f"  {name:8s} {strategy:2s} {status} E={cost:5.2f} "
                f"LM={int(m.get('lm_successes', 0))}/{int(m.get('lm_attempts', 0))} "
                f"{init_cost:5.2f}->{final_cost:5.2f} d={improvement:5.2f} "
                f"rp={reproj:4.1f}px seed={str(m.get('seed_source', '?'))[:4]}"
            )
            o1_energy_error_lines.append(
                f"    cov={float(residuals.get('cov', np.nan)):4.2f} "
                f"rpr={float(residuals.get('reproj', np.nan)):4.2f} "
                f"bone={float(residuals.get('bone', np.nan)):4.2f} "
                f"fk={float(residuals.get('temp', np.nan)):4.2f} "
                f"fk_d={float(m.get('fk_prediction_residual', np.nan)):4.2f}m"
            )
            if len(o1_energy_error_lines) >= 10:
                break

        selected_lines = []
        sel_jid = selected_joint[0]
        if sel_jid is not None:
            selected_lines.append(
                f"  {JOINT_NAMES.get(sel_jid, f'J{sel_jid}')} ({sel_jid})"
            )
            if sel_jid < pose.shape[0] and np.all(np.isfinite(pose[sel_jid])):
                for ci, (cam_id, cam, kp) in enumerate(zip(args.cam_ids, cam_objects_all, keypoints_all)):
                    uv_proj = cam.project(pose[sel_jid])
                    line = f"  cam{cam_id}: reproj=({uv_proj[0]:.1f},{uv_proj[1]:.1f})"
                    if kp is not None and sel_jid < kp.shape[0] and kp[sel_jid, 2] >= args.conf_thresh:
                        uv_det = kp[sel_jid, :2]
                        err = float(np.linalg.norm(uv_proj - uv_det))
                        line += f" det=({uv_det[0]:.1f},{uv_det[1]:.1f}) err={err:.1f}px"
                    else:
                        line += " det=---"
                    selected_lines.append(line)
            else:
                selected_lines.append("  posicion 3D no valida")

        txt = (
            f"FRAME: {frame_idx}\n"
            f"Video frames: "
            f"{', '.join(f'cam{cid}={fr}' for cid, fr in zip(args.cam_ids, current_frame_numbers))}\n"
            f"Cams con persona: {n_detected}/{n_cams}\n\n"
            f"O1 ENERGY / LM\n"
            f"{chr(10).join(o1_energy_error_lines[:8]) if o1_energy_error_lines else '  sin O1 energia'}\n\n"
            f"OBSERVACION\n"
            f"  O2={n_o2:2d}  O1={n_o1:2d}  O0={n_o0:2d}\n\n"
            f"YOLO seg: {n_masks}/{n_cams}"
            f"{' on' if args.show_yolo_seg else ' off'}\n"
            f"Triang angle: {angle_txt}\n"
            f"Bone enforce O2: {'on' if not args.no_bone_enforce else 'off'}\n\n"
            f"Kalman: Qx{args.kalman_q_scale:g} Rx{args.kalman_r_scale:g} "
            f"blend={args.kalman_direct_blend:g}\n"
            f"Viz tilt ZED: {args.viz_camera_tilt_deg:+.1f} deg\n\n"
            f"{tracker.pose_ik_summary()}\n\n"
            f"ESTRATEGIAS\n"
        )
        for k, v in sorted(counts.items()):
            txt += f"  {k}: {v}\n"
        txt += "\nO1.A2 SIGN DEBUG\n"
        txt += "\n".join(o1a2_debug_lines)
        txt += "\n\nJOINT SELECCIONADO\n"
        txt += "\n".join(selected_lines) if selected_lines else "  click en un joint 3D"
        txt += "\n\nREPROY / ANGULO (O2)\n"
        txt += "\n".join(reproj_lines[:10]) if reproj_lines else "  sin triangulacion"
        txt += "\n\nCONTROLES\n"
        txt += "  click 3D: reproyectar joint\n  n/space: siguiente\n  a: +10  d: +100\n  v: recentrar vista\n  r: reiniciar  q: salir"

        ax_txt.text(0.02, 0.98, txt, va="top", ha="left",
                    fontsize=7.6, family="monospace",
                    transform=ax_txt.transAxes)

        fig.canvas.draw_idle()
        plt.pause(0.001)

        # Esperar tecla o avanzar automaticamente.
        if args.auto_play:
            key = str(last_key[0] or "").lower()
            last_key[0] = None
        else:
            last_key[0] = None
            while last_key[0] is None and not closed[0] and plt.fignum_exists(fig.number):
                plt.pause(0.05)
            key = str(last_key[0] or "").lower()

        if key in ["q", "escape"]:
            break
        elif key == "__redraw__":
            pass
        elif key == "a":
            frame_idx += 10
        elif key == "d":
            frame_idx += 100
        elif key == "v":
            view_center_3d[0] = None
            view_radius_3d[0] = None
        elif key == "r":
            print("[INFO] Reiniciando tracker.")
            kalman  = load_kalman_rig_from_files(
                str(args.anthro),
                fps=args.fps,
                max_speeds=kalman_max_speeds,
                process_noise_scale=args.kalman_q_scale,
                measurement_noise_scale=args.kalman_r_scale,
                body_velocity_blend=args.kalman_body_velocity_blend,
                stale_body_velocity_blend=args.kalman_stale_body_velocity_blend,
            )
            tracker = BodyTracker(
                kalman,
                bone_lengths,
                neighbors,
                args.conf_thresh,
                args.max_reproj,
                PoseIKConfig(
                    enabled=not args.no_pose_optimizer,
                    max_nfev=args.pose_opt_max_nfev,
                ),
                projection_rms_px,
                enforce_bone_lengths_enabled = not args.no_bone_enforce,
                bone_enforce_tol = args.bone_tol,
                bone_enforce_iters = args.bone_iters,
                kalman_direct_blend = args.kalman_direct_blend,
                o1_mask_gate_enabled = args.show_yolo_seg and not args.no_o1_mask_gate,
                o1_mask_gate_margin_px = args.o1_mask_gate_margin_px,
            )
            view_center_3d[0] = None
            view_radius_3d[0] = None
        else:
            frame_idx += args.step

    for cap in caps:
        cap.release()
    plt.ioff()
    plt.close("all")
