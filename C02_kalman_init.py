"""
C02_kalman_init.py
==================
Modulo de inicializacion del filtro de Kalman para el motor de seguimiento
corpóreo.

Cada articulacion (joint) tiene un filtro de Kalman independiente con estado:
    x_j = [X, Y, Z, Vx, Vy, Vz]  (6 escalares)

Modelo de movimiento: velocidad constante con ruido de proceso.
    X(t+1) = X(t) + Vx(t)*dt
    Vx(t+1) = Vx(t)              (+ ruido de proceso)

Matrices del filtro:
    F  — transicion de estado (6x6)
    H  — observacion (3x6): solo posicion
    Q  — ruido de proceso (6x6): calibrado desde velocidad maxima esperada
    R  — ruido de observacion (3x3): calibrado desde bone_reproj_error
    P0 — covarianza inicial (6x6): calibrado desde reproj error del frame base

Uso como modulo:
    from C02_kalman_init import KalmanRig, build_kalman_rig

Uso como script de prueba:
    python C02_kalman_init.py --calib calibration.json --anthr anthropometrics.json
    python C02_kalman_init.py --calib calibration.json --anthr anthropometrics.json --fps 30
"""

import json
import argparse
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ═══════════════════════════════════════════════════════════════════════════════
# Constantes del modelo BODY_25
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

# Joints activos segun C01_anthropometrics.py (los que tienen huesos definidos)
ACTIVE_JOINTS = {0, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14,
                 17, 18, 19, 21, 22, 24}

# Velocidad maxima esperada por articulacion (m/s) para tuning de Q.
# Valores conservadores para marcha normal; ajustar si se analizan deportes.
DEFAULT_MAX_SPEED_MS = {
    "default":    3.0,   # m/s — extremidades superiores e inferiores
    "Nose":       2.5,
    "REar":       2.5,
    "LEar":       2.5,
    "RShoulder":  2.5,
    "LShoulder":  2.5,
    "RWrist":     1.4,
    "LWrist":     1.4,
    "RHip":       2.0,
    "LHip":       2.0,
    "RAnkle":     4.0,   # pie puede moverse mas rapido en zancada
    "LAnkle":     4.0,
    "RBigToe":    4.5,
    "LBigToe":    4.5,
    "RHeel":      4.5,
    "LHeel":      4.5,
}

# Escala adicional de Q por tipo cinematico. _make_Q ya usa v_max por joint;
# este factor permite que tronco/cabeza sean mas estables y segmentos distales
# acepten mas aceleracion sin abrir tanto el filtro completo.
JOINT_PROCESS_NOISE_SCALE = {
    0: 0.70,    # Nose
    17: 0.65,   # LEar
    18: 0.65,   # REar
    2: 0.55,    # RShoulder
    5: 0.55,    # LShoulder
    9: 0.50,    # RHip
    12: 0.50,   # LHip
    3: 0.90,    # RElbow
    6: 0.90,    # LElbow
    4: 0.75,    # RWrist
    7: 0.75,    # LWrist
    10: 0.85,   # RKnee
    13: 0.85,   # LKnee
    11: 1.10,   # RAnkle
    14: 1.10,   # LAnkle
    19: 1.35,   # LBigToe
    21: 1.30,   # LHeel
    22: 1.35,   # RBigToe
    24: 1.30,   # RHeel
}

# Jerarquia proximal -> distal para los joints activos de este modelo. Algunos
# nodos proximales BODY_25 (Neck, MidHip) no estan activos en tu antropometria,
# por eso el torso se ancla en hombros/caderas disponibles.
DEFAULT_JOINT_PARENTS = {
    17: None,
    18: 17,
    0: 18,
    2: None,
    5: 2,
    9: 2,
    12: 9,
    3: 2,
    4: 3,
    6: 5,
    7: 6,
    10: 9,
    11: 10,
    22: 11,
    24: 11,
    13: 12,
    14: 13,
    19: 14,
    21: 14,
}

DEFAULT_PROCESSING_ORDER = (
    17, 18, 0,
    2, 5, 9, 12,
    3, 4, 6, 7,
    10, 11, 22, 24,
    13, 14, 19, 21,
)

DEFAULT_BONE_LENGTH_TOLERANCE = 0.20
DEFAULT_STALE_PREDICTION_FRAMES = 3
DEFAULT_STALE_MOTION_SCALE = 0.05
DEFAULT_STALE_SPEED_SCALE = 0.20
DEFAULT_BODY_VELOCITY_BLEND = 0.25
DEFAULT_STALE_BODY_VELOCITY_BLEND = 1.0
GLOBAL_BODY_VELOCITY_JOINTS = (2, 5, 9, 12, 0)
EPS = 1e-9

# reproj_error por defecto (pixeles) cuando no hay dato en anthropometrics
DEFAULT_REPROJ_PX = 5.0

# Factor de conversion pixel → metro para la matriz R.
# Se estima como: tamaño_hueso_medio / tamaño_en_pixeles_medio.
# Usa 0.003 m/px como aproximacion inicial (ajustable).
DEFAULT_PX_TO_METER = 0.003   # m / px


# ═══════════════════════════════════════════════════════════════════════════════
# Filtro de Kalman individual (un joint)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class JointKalmanFilter:
    """
    Filtro de Kalman lineal para una articulacion 3D.

    Estado: x = [X, Y, Z, Vx, Vy, Vz]^T  (6,)
    Observacion: z = [X, Y, Z]^T           (3,)

    Parametros
    ----------
    joint_id   : indice del joint (0-24)
    joint_name : nombre del joint
    x          : estado inicial (6,)
    P          : covarianza inicial (6,6)
    F          : matriz de transicion (6,6)  — depende de dt
    H          : matriz de observacion (3,6)
    Q          : ruido de proceso (6,6)      — depende de dt
    R          : ruido de observacion (3,3)
    dt         : paso de tiempo [s]
    initialized: True si el estado fue inicializado desde una observacion real
    previous_position_for_velocity:
                 posicion filtrada/corregida del frame anterior, usada para
                 recalcular velocidad cuando se corrige anatomia/cinematica.
    """
    joint_id:   int
    joint_name: str
    x:          np.ndarray          # (6,)
    P:          np.ndarray          # (6,6)
    F:          np.ndarray          # (6,6)
    H:          np.ndarray          # (3,6)
    Q:          np.ndarray          # (6,6)
    R:          np.ndarray          # (3,3)
    dt:         float
    initialized: bool = False
    previous_position_for_velocity: Optional[np.ndarray] = None

    # ── prediccion ───────────────────────────────────────────────────────────
    def predict(self, dt: Optional[float] = None) -> np.ndarray:
        """
        Propaga el estado hacia adelante dt segundos.
        Si dt != self.dt se reconstruye F en el momento (sin modificar self.F).
        Devuelve la prediccion de posicion (3,).
        """
        if self.initialized:
            self.previous_position_for_velocity = self.x[:3].copy()

        if dt is not None and not np.isclose(dt, self.dt):
            F = _make_F(dt)
            Q = _make_Q_scaled(self.Q, dt, self.dt)
        else:
            F = self.F
            Q = self.Q

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return self.x[:3].copy()

    # ── actualizacion ────────────────────────────────────────────────────────
    def update(self, z: np.ndarray, R_obs: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Incorpora una observacion 3D z=(X,Y,Z).
        R_obs permite sobreescribir la covarianza de ruido de observacion
        para esta actualizacion concreta (p.ej. triangulacion de baja calidad).
        Devuelve el estado de posicion actualizado (3,).
        """
        R = R_obs if R_obs is not None else self.R
        S  = self.H @ self.P @ self.H.T + R
        K  = self.P @ self.H.T @ np.linalg.inv(S)
        y  = z - self.H @ self.x          # innovacion
        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P
        return self.x[:3].copy()

    def force_state(self, position: np.ndarray,
                    max_speed: Optional[float] = None,
                    dt: Optional[float] = None) -> np.ndarray:
        """
        Sobrescribe posicion y velocidad tras una correccion anatomica.

        La velocidad se recalcula contra la ultima posicion filtrada/corregida
        aceptada. Si excede max_speed, se conserva la posicion corregida y se
        limita solo el vector velocidad.
        """
        position = np.asarray(position, dtype=float)
        step_dt = self.dt if dt is None else dt
        prev = self.previous_position_for_velocity

        if prev is not None and step_dt > EPS and not np.any(np.isnan(prev)):
            velocity = (position - prev) / step_dt
        else:
            velocity = self.x[3:].copy()

        if max_speed is not None:
            speed = float(np.linalg.norm(velocity))
            if speed > max_speed > EPS:
                velocity = velocity * (max_speed / speed)

        self.x[:3] = position
        self.x[3:] = velocity
        return self.x[:3].copy()

    # ── propiedades de conveniencia ──────────────────────────────────────────
    @property
    def position(self) -> np.ndarray:
        """Posicion estimada actual (3,)."""
        return self.x[:3].copy()

    @property
    def velocity(self) -> np.ndarray:
        """Velocidad estimada actual (3,)."""
        return self.x[3:].copy()

    @property
    def position_std(self) -> np.ndarray:
        """Desviacion estandar de la posicion (3,) desde diagonal de P."""
        return np.sqrt(np.diag(self.P)[:3])


# ═══════════════════════════════════════════════════════════════════════════════
# Coleccion de filtros para el esqueleto completo
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class KalmanRig:
    """
    Conjunto de 25 filtros de Kalman (uno por joint del modelo BODY_25).

    Atributos
    ---------
    filters : dict[int, JointKalmanFilter]  — clave = joint_id
    dt      : float                          — paso de tiempo en segundos
    fps     : float
    parents : dict[int, Optional[int]]        — ancla anatomica por joint
    bone_lengths: dict[int, float]            — longitud objetivo padre-joint
    """
    filters: dict
    dt:      float
    fps:     float
    parents: dict = field(default_factory=dict)
    bone_lengths: dict = field(default_factory=dict)
    max_speeds: dict = field(default_factory=lambda: DEFAULT_MAX_SPEED_MS.copy())
    processing_order: tuple = DEFAULT_PROCESSING_ORDER
    bone_length_tolerance: float = DEFAULT_BONE_LENGTH_TOLERANCE
    predicted_frames: dict = field(default_factory=dict)
    stale_prediction_frames: int = DEFAULT_STALE_PREDICTION_FRAMES
    stale_motion_scale: float = DEFAULT_STALE_MOTION_SCALE
    stale_speed_scale: float = DEFAULT_STALE_SPEED_SCALE
    body_velocity_blend: float = DEFAULT_BODY_VELOCITY_BLEND
    stale_body_velocity_blend: float = DEFAULT_STALE_BODY_VELOCITY_BLEND
    global_body_velocity_joints: tuple = GLOBAL_BODY_VELOCITY_JOINTS
    global_body_velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))

    # ── acceso rapido ────────────────────────────────────────────────────────
    def __getitem__(self, joint_id: int) -> JointKalmanFilter:
        return self.filters[joint_id]

    def __iter__(self):
        return iter(self.filters.values())

    def _ordered_joint_ids(self):
        ordered = [jid for jid in self.processing_order if jid in self.filters]
        ordered.extend(jid for jid in self.filters.keys() if jid not in ordered)
        return ordered

    def _max_speed_for_joint(self, jid: int) -> float:
        name = JOINT_NAMES.get(jid, f"J{jid}")
        return self.max_speeds.get(name, self.max_speeds.get("default", 3.0))

    def _estimate_global_body_velocity(self) -> np.ndarray:
        """
        Estima traslacion global del cuerpo con joints proximales estables.

        Usa la mediana por eje para que un joint raro no arrastre toda la pose.
        """
        velocities = []
        for jid in self.global_body_velocity_joints:
            kf = self.filters.get(jid)
            if kf is not None and kf.initialized:
                vel = kf.velocity
                if not np.any(np.isnan(vel)):
                    velocities.append(vel)

        if not velocities:
            return self.global_body_velocity.copy()

        return np.median(np.vstack(velocities), axis=0)

    def _apply_anatomical_constraints(self, jid: int,
                                      position: Optional[np.ndarray] = None,
                                      max_speed_scale: float = 1.0,
                                      max_speed_override: Optional[float] = None) -> np.ndarray:
        """
        Corrige longitud padre-joint y limita velocidad del estado interno.

        Se asume que los padres ya fueron procesados en el frame actual.
        """
        kf = self.filters[jid]
        if position is None:
            position = kf.position
        else:
            position = np.asarray(position, dtype=float)

        parent_id = self.parents.get(jid)
        target_len = self.bone_lengths.get(jid)

        if (parent_id in self.filters and target_len is not None
                and target_len > EPS and self.filters[parent_id].initialized):
            anchor = self.filters[parent_id].position
            vec = position - anchor
            dist = float(np.linalg.norm(vec))
            rel_err = abs(dist - target_len) / target_len if dist > EPS else np.inf

            if rel_err > self.bone_length_tolerance:
                if dist <= EPS:
                    prev = kf.previous_position_for_velocity
                    if prev is not None:
                        vec = prev - anchor
                        dist = float(np.linalg.norm(vec))
                if dist > EPS:
                    position = anchor + (vec / dist) * target_len

        max_speed = (
            max_speed_override
            if max_speed_override is not None
            else self._max_speed_for_joint(jid) * max_speed_scale
        )

        return kf.force_state(
            position=position,
            max_speed=max_speed,
            dt=self.dt,
        )

    def _apply_global_velocity_prior(self, jid: int,
                                     predicted: np.ndarray) -> np.ndarray:
        """
        Mezcla el desplazamiento local de Kalman con la traslacion global.

        En joints recientes es un prior suave. En joints con muchos frames solo
        predichos, el prior global domina y el movimiento local queda casi fijo.
        """
        stale_count = self.predicted_frames.get(jid, 0)
        kf = self.filters[jid]
        prev = kf.previous_position_for_velocity

        if prev is None or np.any(np.isnan(prev)):
            return predicted

        local_step = predicted - prev
        global_step = self.global_body_velocity * self.dt

        if stale_count > self.stale_prediction_frames:
            return (
                prev
                + global_step * self.stale_body_velocity_blend
                + local_step * self.stale_motion_scale
            )

        alpha = float(np.clip(self.body_velocity_blend, 0.0, 1.0))
        return prev + (1.0 - alpha) * local_step + alpha * global_step

    # ── operaciones batch ────────────────────────────────────────────────────
    def predict_all(self) -> np.ndarray:
        """
        Propaga todos los filtros un paso dt.
        Devuelve array (25, 3) con la prediccion de posicion de cada joint
        (NaN para joints no inicializados).
        """
        out = np.full((NUM_JOINTS, 3), np.nan)
        self.global_body_velocity = self._estimate_global_body_velocity()
        for jid in self._ordered_joint_ids():
            kf = self.filters[jid]
            if kf.initialized:
                self.predicted_frames[jid] = self.predicted_frames.get(jid, 0) + 1
                predicted = kf.predict()
                predicted = self._apply_global_velocity_prior(jid, predicted)
                is_stale = self.predicted_frames.get(jid, 0) > self.stale_prediction_frames
                speed_scale = self.stale_speed_scale if is_stale else 1.0
                max_speed_override = None
                if is_stale:
                    global_speed = float(np.linalg.norm(self.global_body_velocity))
                    max_speed_override = max(
                        self._max_speed_for_joint(jid) * self.stale_speed_scale,
                        global_speed + 0.25,
                    )
                out[jid] = self._apply_anatomical_constraints(
                    jid,
                    predicted,
                    max_speed_scale=speed_scale,
                    max_speed_override=max_speed_override,
                )
        return out

    def update_all(self, observations: np.ndarray,
                   mask: Optional[np.ndarray] = None,
                   R_obs: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Actualiza todos los filtros con observaciones 3D.

        Parametros
        ----------
        observations : (25, 3)  — posiciones 3D observadas; NaN = no observado
        mask         : (25,) bool — True si el joint tiene observacion valida
                       (si None se infiere desde np.isnan)
        R_obs        : (3,3) covarianza de observacion global para este frame
                       (opcional; sobreescribe la R individual de cada filtro)

        Devuelve
        --------
        (25, 3) posiciones actualizadas (NaN para joints sin filtro o no obs.)
        """
        if mask is None:
            mask = ~np.any(np.isnan(observations), axis=1)

        out = np.full((NUM_JOINTS, 3), np.nan)
        for jid in self._ordered_joint_ids():
            kf = self.filters[jid]
            if mask[jid]:
                z = observations[jid]
                if not np.any(np.isnan(z)):
                    if not kf.initialized:
                        # Primera observacion: inicializa posicion, velocidad = 0
                        kf.x[:3] = z
                        kf.x[3:] = 0.0
                        kf.previous_position_for_velocity = None
                        kf.initialized = True
                    self.predicted_frames[jid] = 0
                    updated = kf.update(z, R_obs)
                    out[jid] = self._apply_anatomical_constraints(jid, updated)
            elif kf.initialized:
                is_stale = self.predicted_frames.get(jid, 0) > self.stale_prediction_frames
                speed_scale = self.stale_speed_scale if is_stale else 1.0
                max_speed_override = None
                if is_stale:
                    global_speed = float(np.linalg.norm(self.global_body_velocity))
                    max_speed_override = max(
                        self._max_speed_for_joint(jid) * self.stale_speed_scale,
                        global_speed + 0.25,
                    )
                out[jid] = self._apply_anatomical_constraints(
                    jid,
                    kf.position,
                    max_speed_scale=speed_scale,
                    max_speed_override=max_speed_override,
                )
        self.global_body_velocity = self._estimate_global_body_velocity()
        return out

    def pose_matrix(self) -> np.ndarray:
        """Devuelve la pose actual como (25, 3). NaN para joints no inicializados."""
        out = np.full((NUM_JOINTS, 3), np.nan)
        for jid, kf in self.filters.items():
            if kf.initialized:
                out[jid] = kf.position
        return out

    def summary(self) -> str:
        """Resumen textual del estado de todos los filtros."""
        lines = [f"KalmanRig  fps={self.fps:.1f}  dt={self.dt*1000:.1f} ms"]
        lines.append(f"{'Joint':>12}  {'init':>4}  {'X':>8} {'Y':>8} {'Z':>8}  "
                     f"{'|V|':>6}  {'σX':>6} {'σY':>6} {'σZ':>6}")
        lines.append("-" * 76)
        for jid in range(NUM_JOINTS):
            if jid not in self.filters:
                continue
            kf = self.filters[jid]
            name = JOINT_NAMES.get(jid, f"J{jid}")
            if kf.initialized:
                p   = kf.position
                spd = np.linalg.norm(kf.velocity)
                std = kf.position_std
                lines.append(f"{name:>12}  {'yes':>4}  "
                              f"{p[0]:8.3f} {p[1]:8.3f} {p[2]:8.3f}  "
                              f"{spd:6.3f}  {std[0]:6.4f} {std[1]:6.4f} {std[2]:6.4f}")
            else:
                lines.append(f"{name:>12}  {'no':>4}  {'---':>8}")
        return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════════════════
# Funciones de construccion de matrices
# ═══════════════════════════════════════════════════════════════════════════════

def _make_F(dt: float) -> np.ndarray:
    """
    Matriz de transicion de estado para modelo velocidad constante.
        [X']   [1 0 0 dt  0  0] [X ]
        [Y'] = [0 1 0  0 dt  0] [Y ]
        [Z']   [0 0 1  0  0 dt] [Z ]
        [Vx']  [0 0 0  1  0  0] [Vx]
        [Vy']  [0 0 0  0  1  0] [Vy]
        [Vz']  [0 0 0  0  0  1] [Vz]
    """
    F = np.eye(6)
    F[0, 3] = dt
    F[1, 4] = dt
    F[2, 5] = dt
    return F


def _make_H() -> np.ndarray:
    """Matriz de observacion: solo posicion (X, Y, Z)."""
    H = np.zeros((3, 6))
    H[0, 0] = 1.0
    H[1, 1] = 1.0
    H[2, 2] = 1.0
    return H


def _make_Q(joint_name: str, dt: float,
            max_speeds: Optional[dict] = None) -> np.ndarray:
    """
    Ruido de proceso Q calibrado desde velocidad maxima esperada.

    Modelo: aceleracion discreta de ruido blanco (modelo DWPA).
        sigma_a = max_speed / dt   [aceleracion maxima ≈ v_max / T]
        Q_pos  = (1/4) * sigma_a^2 * dt^4
        Q_vel  = sigma_a^2 * dt^2
        Q_pv   = (1/2) * sigma_a^2 * dt^3   (correlacion pos-vel)

    Esta es la forma standard del modelo de ruido de aceleracion aleatoria.
    """
    if max_speeds is None:
        max_speeds = DEFAULT_MAX_SPEED_MS

    v_max = max_speeds.get(joint_name, max_speeds["default"])
    # Aceleracion maxima esperada en un paso
    a_sigma = v_max / dt

    q4 = 0.25 * a_sigma**2 * dt**4
    q3 = 0.5  * a_sigma**2 * dt**3
    q2 = a_sigma**2 * dt**2

    Q = np.zeros((6, 6))
    for i in range(3):
        Q[i,   i  ] = q4
        Q[i,   i+3] = q3
        Q[i+3, i  ] = q3
        Q[i+3, i+3] = q2

    return Q


def _make_Q_scaled(Q_base: np.ndarray, dt_new: float, dt_old: float) -> np.ndarray:
    """Reescala Q para un dt diferente al original (usado en predict con dt variable)."""
    ratio = dt_new / dt_old
    Q = Q_base.copy()
    # bloques: pos~dt^4, corr~dt^3, vel~dt^2
    for i in range(3):
        Q[i,   i  ] *= ratio**4
        Q[i,   i+3] *= ratio**3
        Q[i+3, i  ] *= ratio**3
        Q[i+3, i+3] *= ratio**2
    return Q


def _make_R(reproj_error_px: float,
            px_to_meter: float = DEFAULT_PX_TO_METER) -> np.ndarray:
    """
    Matriz de ruido de observacion R (3x3) diagonal.
    Convierte el error de reproyeccion (pixeles) a metros.
    sigma_obs = reproj_px * px_to_meter
    R = sigma_obs^2 * I_3
    """
    sigma = reproj_error_px * px_to_meter
    return (sigma ** 2) * np.eye(3)


def _make_P0(reproj_error_px: float,
             px_to_meter: float = DEFAULT_PX_TO_METER,
             vel_uncertainty_factor: float = 5.0) -> np.ndarray:
    """
    Covarianza inicial P0 (6x6).
    - Incertidumbre de posicion: proporcional al error de reproyeccion
    - Incertidumbre de velocidad: vel_uncertainty_factor * sigma_pos / dt
      (velocidad inicial desconocida, mayor incertidumbre)
    """
    sigma_pos = reproj_error_px * px_to_meter
    sigma_vel = sigma_pos * vel_uncertainty_factor   # velocidad desconocida

    P0 = np.diag([
        sigma_pos**2, sigma_pos**2, sigma_pos**2,
        sigma_vel**2, sigma_vel**2, sigma_vel**2,
    ])
    return P0


def _process_noise_scale_for_joint(joint_id: int) -> float:
    """Factor de Q segun tipo anatomico/cinematico del joint."""
    return JOINT_PROCESS_NOISE_SCALE.get(joint_id, 1.0)


def _bone_lengths_by_child(anthropometrics: dict, parents: dict) -> dict:
    """Convierte bone_lengths por nombre de hueso a {child_joint: length_m}."""
    bones = anthropometrics.get("bones", [])
    named_lengths = anthropometrics.get("bone_lengths", {})
    lengths = {}

    for child, parent in parents.items():
        if parent is None:
            continue
        for bone in bones:
            j_a, j_b, name = bone[0], bone[1], bone[2]
            if {j_a, j_b} == {child, parent} and name in named_lengths:
                lengths[child] = float(named_lengths[name])
                break

    return lengths


# ═══════════════════════════════════════════════════════════════════════════════
# Funcion principal de construccion del KalmanRig
# ═══════════════════════════════════════════════════════════════════════════════

def build_kalman_rig(
    fps: float,
    anthropometrics: dict,
    pose_3d: Optional[np.ndarray] = None,
    px_to_meter: float = DEFAULT_PX_TO_METER,
    max_speeds: Optional[dict] = None,
    active_joints: Optional[set] = None,
    process_noise_scale: float = 1.0,
    measurement_noise_scale: float = 1.0,
    bone_length_tolerance: float = DEFAULT_BONE_LENGTH_TOLERANCE,
    body_velocity_blend: float = DEFAULT_BODY_VELOCITY_BLEND,
    stale_body_velocity_blend: float = DEFAULT_STALE_BODY_VELOCITY_BLEND,
) -> "KalmanRig":
    """
    Construye un KalmanRig inicializado desde anthropometrics.json.

    Parametros
    ----------
    fps            : frames por segundo del video
    anthropometrics: diccionario cargado desde anthropometrics.json
    pose_3d        : (25, 3) pose inicial (de triangulacion). Si es None o
                     todo NaN, los filtros se crean sin inicializar.
    px_to_meter    : factor de conversion px → m para R y P0
    max_speeds     : dict {joint_name: v_max_ms} para afinar Q
    active_joints  : conjunto de joint_ids a incluir (default: ACTIVE_JOINTS)
    process_noise_scale    : factor multiplicativo de Q (<1 suaviza, >1 reacciona mas)
    measurement_noise_scale: factor multiplicativo de R (>1 suaviza mediciones ruidosas)
    bone_length_tolerance  : error relativo permitido antes de proyectar un hueso
    body_velocity_blend    : peso suave de velocidad global en cada prediccion
    stale_body_velocity_blend: peso de la velocidad global en joints viejos sin observacion

    Devuelve
    --------
    KalmanRig con un JointKalmanFilter por cada joint activo
    """
    dt = 1.0 / fps
    H  = _make_H()

    if active_joints is None:
        active_joints = ACTIVE_JOINTS

    if max_speeds is None:
        max_speeds = DEFAULT_MAX_SPEED_MS.copy()
    else:
        tmp_speeds = DEFAULT_MAX_SPEED_MS.copy()
        tmp_speeds.update(max_speeds)
        max_speeds = tmp_speeds

    parents = {
        jid: parent
        for jid, parent in DEFAULT_JOINT_PARENTS.items()
        if jid in active_joints and (parent is None or parent in active_joints)
    }
    bone_lengths = _bone_lengths_by_child(anthropometrics, parents)
    processing_order = tuple(
        [jid for jid in DEFAULT_PROCESSING_ORDER if jid in active_joints]
        + [jid for jid in active_joints if jid not in DEFAULT_PROCESSING_ORDER]
    )

    # --- reproyeccion media por joint (desde bone_reproj_error) --------------
    # bone_reproj_error es por hueso; necesitamos por joint.
    # Estrategia: para cada joint tomamos el minimo reproj de los huesos que
    # lo contienen (el hueso mejor triangulado da la mejor R para ese joint).
    bone_reproj = anthropometrics.get("bone_reproj_error", {})
    bones_list  = anthropometrics.get("bones", [])

    joint_reproj = {}   # joint_id → reproj_error (px)
    for bone in bones_list:
        jA, jB, name = bone[0], bone[1], bone[2]
        err = bone_reproj.get(name, DEFAULT_REPROJ_PX)
        for jid in (jA, jB):
            if jid not in joint_reproj or err < joint_reproj[jid]:
                joint_reproj[jid] = err

    # --- pose inicial ---------------------------------------------------------
    if pose_3d is not None:
        pose_3d = np.array(pose_3d, dtype=float)
    else:
        pose_3d = np.full((NUM_JOINTS, 3), np.nan)

    # --- construir filtros ---------------------------------------------------
    filters = {}
    for jid in range(NUM_JOINTS):
        if jid not in active_joints:
            continue

        name      = JOINT_NAMES.get(jid, f"J{jid}")
        reproj_px = joint_reproj.get(jid, DEFAULT_REPROJ_PX)

        F  = _make_F(dt)
        Q  = (_make_Q(name, dt, max_speeds)
              * process_noise_scale
              * _process_noise_scale_for_joint(jid))
        R  = _make_R(reproj_px, px_to_meter) * measurement_noise_scale
        P0 = _make_P0(reproj_px, px_to_meter)

        # Estado inicial
        pos = pose_3d[jid] if pose_3d is not None else np.array([np.nan]*3)
        x0  = np.zeros(6)
        initialized = False

        if not np.any(np.isnan(pos)):
            x0[:3] = pos
            initialized = True

        filters[jid] = JointKalmanFilter(
            joint_id    = jid,
            joint_name  = name,
            x           = x0,
            P           = P0.copy(),
            F           = F,
            H           = H,
            Q           = Q,
            R           = R,
            dt          = dt,
            initialized = initialized,
        )

    return KalmanRig(
        filters=filters,
        dt=dt,
        fps=fps,
        parents=parents,
        bone_lengths=bone_lengths,
        max_speeds=max_speeds,
        processing_order=processing_order,
        bone_length_tolerance=bone_length_tolerance,
        body_velocity_blend=body_velocity_blend,
        stale_body_velocity_blend=stale_body_velocity_blend,
    )


def load_kalman_rig_from_files(
    anthropometrics_path: str,
    fps: float,
    pose_3d: Optional[np.ndarray] = None,
    px_to_meter: float = DEFAULT_PX_TO_METER,
    max_speeds: Optional[dict] = None,
    active_joints: Optional[set] = None,
    process_noise_scale: float = 1.0,
    measurement_noise_scale: float = 1.0,
    bone_length_tolerance: float = DEFAULT_BONE_LENGTH_TOLERANCE,
    body_velocity_blend: float = DEFAULT_BODY_VELOCITY_BLEND,
    stale_body_velocity_blend: float = DEFAULT_STALE_BODY_VELOCITY_BLEND,
) -> "KalmanRig":
    """
    Atajo: carga anthropometrics.json y construye el KalmanRig.

    Parametros
    ----------
    anthropometrics_path : ruta al fichero anthropometrics.json
    fps                  : frames por segundo
    pose_3d              : (25, 3) pose inicial (opcional)
    """
    with open(anthropometrics_path, "r") as f:
        anthr = json.load(f)

    if pose_3d is None:
        bp = np.array(anthr.get("base_pose", np.full((25, 3), np.nan)), dtype=float)
        if not np.all(np.isnan(bp)):
            pose_3d = bp

    return build_kalman_rig(
        fps             = fps,
        anthropometrics = anthr,
        pose_3d         = pose_3d,
        px_to_meter     = px_to_meter,
        max_speeds      = max_speeds,
        active_joints   = active_joints,
        process_noise_scale     = process_noise_scale,
        measurement_noise_scale = measurement_noise_scale,
        bone_length_tolerance   = bone_length_tolerance,
        body_velocity_blend     = body_velocity_blend,
        stale_body_velocity_blend = stale_body_velocity_blend,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Utilidades de inspeccion
# ═══════════════════════════════════════════════════════════════════════════════

def print_matrix(name: str, M: np.ndarray, fmt: str = ".4e") -> None:
    """Imprime una matriz con formato alineado."""
    print(f"\n{name}  ({M.shape[0]}x{M.shape[1]}):")
    for row in M:
        print("  " + "  ".join(f"{v:{fmt}}" for v in row))


def summarize_matrices(kf: JointKalmanFilter, verbose: bool = False) -> None:
    """Muestra las matrices del filtro para un joint."""
    print(f"\n{'='*60}")
    print(f"Joint {kf.joint_id}: {kf.joint_name}   dt={kf.dt*1000:.1f} ms")
    print(f"  initialized : {kf.initialized}")
    if kf.initialized:
        print(f"  position    : {kf.x[:3]}")
    print(f"  P0 diag     : {np.diag(kf.P)}")
    print(f"  R  diag     : {np.diag(kf.R)}")
    print(f"  Q  diag     : {np.diag(kf.Q)}")
    if verbose:
        print_matrix("F", kf.F, fmt=".3f")
        print_matrix("H", kf.H, fmt=".3f")
        print_matrix("Q", kf.Q, fmt=".3e")
        print_matrix("R", kf.R, fmt=".3e")
        print_matrix("P0", kf.P, fmt=".3e")


# ═══════════════════════════════════════════════════════════════════════════════
# Bloque de prueba __main__
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Test de inicializacion del KalmanRig"
    )
    parser.add_argument("--anthr",  default="anthropometrics.json",
                        help="Ruta a anthropometrics.json")
    parser.add_argument("--fps",    type=float, default=30.0,
                        help="Frames por segundo del video (default: 30)")
    parser.add_argument("--px2m",   type=float, default=DEFAULT_PX_TO_METER,
                        help=f"Factor px→m (default: {DEFAULT_PX_TO_METER})")
    parser.add_argument("--q-scale", type=float, default=1.0,
                        help="Escala de ruido de proceso Q (<1 suaviza, >1 reacciona mas)")
    parser.add_argument("--r-scale", type=float, default=1.0,
                        help="Escala de ruido de observacion R (>1 suaviza mediciones ruidosas)")
    parser.add_argument("--verbose", action="store_true",
                        help="Mostrar matrices completas para joints seleccionados")
    parser.add_argument("--sim-frames", type=int, default=10,
                        help="Numero de frames de simulacion (predict/update)")
    args = parser.parse_args()

    anthr_path = Path(args.anthr)
    if not anthr_path.exists():
        print(f"[ERROR] No se encuentra {anthr_path}")
        raise SystemExit(1)

    print(f"\n{'='*60}")
    print(f"  C02_kalman_init — Test de inicializacion")
    print(f"  anthr   : {anthr_path}")
    print(f"  fps     : {args.fps}")
    print(f"  dt      : {1/args.fps*1000:.2f} ms")
    print(f"  px→m    : {args.px2m}")
    print(f"{'='*60}\n")

    # ── 1. Cargar rig ─────────────────────────────────────────────────────────
    rig = load_kalman_rig_from_files(
        anthropometrics_path = str(anthr_path),
        fps                  = args.fps,
        px_to_meter          = args.px2m,
        process_noise_scale  = args.q_scale,
        measurement_noise_scale = args.r_scale,
    )

    print(f"  KalmanRig creado:  {len(rig.filters)} filtros activos\n")

    # ── 2. Mostrar matrices de dos joints representativos ────────────────────
    inspect_ids = [2, 9, 11]   # RShoulder, RHip, RAnkle
    for jid in inspect_ids:
        if jid in rig.filters:
            summarize_matrices(rig.filters[jid], verbose=args.verbose)

    # ── 3. Simular N frames de predict + update con pose sintetica ────────────
    print(f"\n{'─'*60}")
    print(f"  Simulacion de {args.sim_frames} frames con pose sintetica")
    print(f"{'─'*60}")

    # Pose sintetica: persona de pie en el origen, joints con posiciones
    # plausibles para demostrar que predict/update funciona.
    synthetic_pose = {
         0: [ 0.00,  1.70,  0.00],   # Nose
         2: [ 0.20,  1.45,  0.00],   # RShoulder
         3: [ 0.20,  1.15,  0.00],   # RElbow
         4: [ 0.20,  0.90,  0.00],   # RWrist
         5: [-0.20,  1.45,  0.00],   # LShoulder
         6: [-0.20,  1.15,  0.00],   # LElbow
         7: [-0.20,  0.90,  0.00],   # LWrist
         9: [ 0.12,  0.95,  0.00],   # RHip
        10: [ 0.12,  0.52,  0.00],   # RKnee
        11: [ 0.12,  0.10,  0.00],   # RAnkle
        12: [-0.12,  0.95,  0.00],   # LHip
        13: [-0.12,  0.52,  0.00],   # LKnee
        14: [-0.12,  0.10,  0.00],   # LAnkle
        17: [ 0.08,  1.72,  0.00],   # REar
        18: [-0.08,  1.72,  0.00],   # LEar
        19: [-0.15,  0.00,  0.04],   # LBigToe
        21: [-0.10,  0.00, -0.04],   # LHeel
        22: [ 0.15,  0.00,  0.04],   # RBigToe
        24: [ 0.10,  0.00, -0.04],   # RHeel
    }

    pose_arr = np.full((NUM_JOINTS, 3), np.nan)
    for jid, pos in synthetic_pose.items():
        pose_arr[jid] = pos

    # Primera actualizacion — inicializa todos los joints visibles
    rig.update_all(pose_arr)
    print(f"  Frame 0 (init):  {np.sum([kf.initialized for kf in rig])}"
          f"/{len(rig.filters)} joints inicializados")

    # Simular movimiento: desplazamiento lateral sinusoidal
    rng = np.random.default_rng(42)
    track_jid = 11   # RAnkle — joint rapido para ver dinamica

    print(f"\n  Trayectoria del joint {track_jid} ({JOINT_NAMES[track_jid]}):")
    print(f"  {'frame':>5}  {'obs_X':>8} {'obs_Y':>8}  "
          f"{'est_X':>8} {'est_Y':>8}  {'|innov|':>8}  {'σX':>7}")

    kf_track = rig.filters[track_jid]
    for frame in range(1, args.sim_frames + 1):
        t = frame * rig.dt
        # Movimiento sinusoidal + ruido de observacion
        dx = 0.05 * np.sin(2 * np.pi * 1.5 * t)
        noise = rng.normal(0, args.px2m * 3.0, size=3)   # ~3 px de ruido
        obs_pos = pose_arr.copy()
        obs_pos[track_jid] = np.array(synthetic_pose[track_jid]) + [dx, 0, 0] + noise

        # Predict
        rig.predict_all()

        # Update
        rig.update_all(obs_pos)

        # Mostrar estado del joint trackeado
        pos_est  = kf_track.position
        obs_z    = obs_pos[track_jid]
        innov    = np.linalg.norm(obs_z - pos_est)
        sigma_x  = kf_track.position_std[0]
        print(f"  {frame:5d}  {obs_z[0]:8.4f} {obs_z[1]:8.4f}  "
              f"{pos_est[0]:8.4f} {pos_est[1]:8.4f}  {innov:8.4f}  {sigma_x:7.5f}")

    # ── 4. Resumen final ──────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(rig.summary())

    # ── 5. Tests de sanidad ───────────────────────────────────────────────────
    print(f"\n{'─'*60}")
    print("  Verificaciones de sanidad:")
    ok = True

    # F correcto
    dt_ = rig.dt
    F_  = rig.filters[2].F
    assert np.isclose(F_[0, 3], dt_), "F[0,3] debe ser dt"
    assert np.isclose(F_[0, 0], 1.0), "F[0,0] debe ser 1"
    print("  [OK] Estructura de F")

    # H correcto
    H_ = rig.filters[2].H
    assert H_.shape == (3, 6)
    assert np.allclose(H_[:, :3], np.eye(3))
    assert np.allclose(H_[:, 3:], 0)
    print("  [OK] Estructura de H")

    # Q simetrica y positiva semidefinida
    for jid, kf_ in rig.filters.items():
        eigvals = np.linalg.eigvalsh(kf_.Q)
        assert np.all(eigvals >= -1e-10), f"Q no es PSD en joint {jid}"
    print("  [OK] Q es semidefinida positiva en todos los joints")

    # R simetrica y diagonal
    for jid, kf_ in rig.filters.items():
        assert np.allclose(kf_.R, kf_.R.T), f"R no es simetrica en joint {jid}"
        off_diag = kf_.R - np.diag(np.diag(kf_.R))
        assert np.allclose(off_diag, 0), f"R no es diagonal en joint {jid}"
    print("  [OK] R es simetrica diagonal en todos los joints")

    # P no debe explotar tras actualizaciones
    kf_check = rig.filters[2]
    trace_P  = np.trace(kf_check.P)
    assert trace_P < 1e6, "Traza de P demasiado grande (filtro divergente)"
    print("  [OK] Traza de P razonable (filtro no divergio)")

    # Todos los joints activos tienen filtro
    for jid in ACTIVE_JOINTS:
        assert jid in rig.filters, f"Joint activo {jid} sin filtro"
    print(f"  [OK] Los {len(ACTIVE_JOINTS)} joints activos tienen filtro")

    print(f"\n  Todos los tests pasaron correctamente.")
    print(f"{'='*60}\n")
