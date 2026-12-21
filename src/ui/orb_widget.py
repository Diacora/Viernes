from __future__ import annotations

import math
from dataclasses import dataclass

from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QGuiApplication,
    QHideEvent,
    QImage,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QRadialGradient,
    QShowEvent,
)
from PySide6.QtWidgets import QWidget

from src.config_loader import IdentityConfig
from src.core.runtime import RuntimeState
from src.voice.interfaces import ZERO_AUDIO_LEVEL, AudioLevelFrame


@dataclass(frozen=True)
class OrbVisualPreset:
    """Color, energy, and pacing profile for each RuntimeState."""

    primary: tuple[int, int, int]
    secondary: tuple[int, int, int]
    core_tint: tuple[int, int, int]
    human_label: str
    luminosity: float
    flow_speed: float
    vortex_pull: float  # >0 converges inward (thinking), <0 expands outward (speaking)
    timer_ms: int


ORB_STATE_PRESETS: dict[RuntimeState, OrbVisualPreset] = {
    RuntimeState.IDLE: OrbVisualPreset(
        primary=(24, 178, 214),
        secondary=(56, 78, 178),
        core_tint=(130, 232, 250),
        human_label="Listo",
        luminosity=0.58,
        flow_speed=0.032,
        vortex_pull=0.0,
        timer_ms=55,  # ~18 fps light breathing
    ),
    RuntimeState.LISTENING: OrbVisualPreset(
        primary=(34, 238, 224),
        secondary=(128, 246, 255),
        core_tint=(225, 255, 255),
        human_label="Escuchando...",
        luminosity=0.96,
        flow_speed=0.092,
        vortex_pull=-0.12,
        timer_ms=16,  # ~60 fps live mic reactivity
    ),
    RuntimeState.THINKING: OrbVisualPreset(
        primary=(139, 92, 246),
        secondary=(34, 211, 238),
        core_tint=(216, 198, 255),
        human_label="Procesando...",
        luminosity=0.86,
        flow_speed=0.115,
        vortex_pull=0.35,  # vortex converging inward
        timer_ms=33,  # ~30 fps
    ),
    RuntimeState.SPEAKING: OrbVisualPreset(
        primary=(56, 165, 255),
        secondary=(165, 243, 252),
        core_tint=(242, 252, 255),
        human_label="Hablando...",
        luminosity=0.98,
        flow_speed=0.095,
        vortex_pull=-0.26,  # outward radiating vocal waves
        timer_ms=16,  # ~60 fps live TTS reactivity
    ),
    RuntimeState.AWAITING_CONFIRM: OrbVisualPreset(
        primary=(245, 166, 35),
        secondary=(253, 224, 112),
        core_tint=(255, 246, 200),
        human_label="Confirmación (Nivel 2)",
        luminosity=0.88,
        flow_speed=0.068,
        vortex_pull=-0.05,
        timer_ms=33,
    ),
    RuntimeState.AWAITING_OTP: OrbVisualPreset(
        primary=(244, 63, 94),
        secondary=(251, 113, 133),
        core_tint=(255, 212, 220),
        human_label="OTP requerido (Nivel 3)",
        luminosity=0.92,
        flow_speed=0.098,
        vortex_pull=0.12,
        timer_ms=33,
    ),
    RuntimeState.ERROR: OrbVisualPreset(
        primary=(158, 42, 43),
        secondary=(98, 28, 36),
        core_tint=(214, 112, 112),
        human_label="Error",
        luminosity=0.45,
        flow_speed=0.025,
        vortex_pull=0.0,
        timer_ms=55,
    ),
}


def _lerp(current: float, target: float, factor: float) -> float:
    return current + (target - current) * factor


def _lerp_rgb(
    current: tuple[float, float, float],
    target: tuple[int, int, int],
    factor: float,
) -> tuple[float, float, float]:
    return (
        _lerp(current[0], float(target[0]), factor),
        _lerp(current[1], float(target[1]), factor),
        _lerp(current[2], float(target[2]), factor),
    )


def _envelope_step(current: float, target: float, *, attack: float = 0.55, release: float = 0.14) -> float:
    factor = attack if target > current else release
    return _lerp(current, target, factor)


def _closed_smooth_blob_path(points: list[QPointF]) -> QPainterPath:
    """Convert polar-sampled vertices into a smooth closed cubic Bézier spline."""
    count = len(points)
    path = QPainterPath()
    if count < 3:
        return path

    path.moveTo(points[0])
    for idx in range(count):
        p0 = points[(idx - 1) % count]
        p1 = points[idx]
        p2 = points[(idx + 1) % count]
        p3 = points[(idx + 2) % count]
        c1 = QPointF(
            p1.x() + (p2.x() - p0.x()) / 6.0,
            p1.y() + (p2.y() - p0.y()) / 6.0,
        )
        c2 = QPointF(
            p2.x() - (p3.x() - p1.x()) / 6.0,
            p2.y() - (p3.y() - p1.y()) / 6.0,
        )
        path.cubicTo(c1, c2, p2)
    path.closeSubpath()
    return path


def _build_harmonic_blob(
    *,
    cx: float,
    cy: float,
    base_radius: float,
    phase: float,
    tilt: float,
    eccentricity: float,
    low: float,
    mid: float,
    high: float,
    ambient_ripple: float,
    samples: int = 44,
) -> QPainterPath:
    """Build an organically deformed closed plasma ribbon using polar harmonics."""
    cos_t = math.cos(tilt)
    sin_t = math.sin(tilt)
    pts: list[QPointF] = []

    amp_low = ambient_ripple * 0.055 + low * 0.17
    amp_mid = ambient_ripple * 0.035 + mid * 0.13
    amp_high = ambient_ripple * 0.018 + high * 0.085

    for idx in range(samples):
        theta = (2.0 * math.pi * idx) / samples
        harmonic = (
            1.0
            + amp_low * math.sin(2.0 * theta + phase)
            + amp_mid * math.cos(3.0 * theta - phase * 1.35)
            + amp_high * math.sin(5.0 * theta + phase * 2.15)
        )
        r = base_radius * harmonic
        lx = r * (1.0 + eccentricity) * math.cos(theta)
        ly = r * (1.0 - eccentricity * 0.72) * math.sin(theta)
        rx = lx * cos_t - ly * sin_t
        ry = lx * sin_t + ly * cos_t
        pts.append(QPointF(cx + rx, cy + ry))

    return _closed_smooth_blob_path(pts)


class OrganicOrbWidget(QWidget):
    """Frameless, translucent, draggable organic plasma orb driven live by audio energy."""

    clicked = Signal()

    def __init__(self, identity: IdentityConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.identity = identity
        self._state: RuntimeState = RuntimeState.IDLE
        self._tainted: bool = False

        preset = ORB_STATE_PRESETS[RuntimeState.IDLE]
        self._cur_primary: tuple[float, float, float] = (
            float(preset.primary[0]),
            float(preset.primary[1]),
            float(preset.primary[2]),
        )
        self._cur_secondary: tuple[float, float, float] = (
            float(preset.secondary[0]),
            float(preset.secondary[1]),
            float(preset.secondary[2]),
        )
        self._cur_core: tuple[float, float, float] = (
            float(preset.core_tint[0]),
            float(preset.core_tint[1]),
            float(preset.core_tint[2]),
        )
        self._cur_luminosity: float = preset.luminosity
        self._cur_vortex: float = preset.vortex_pull

        self._target_level: AudioLevelFrame = ZERO_AUDIO_LEVEL
        self._smooth_rms: float = 0.0
        self._smooth_low: float = 0.0
        self._smooth_mid: float = 0.0
        self._smooth_high: float = 0.0

        self._phase: float = 0.0
        self._particle_phase: float = 0.0

        self._drag_origin_global: QPoint | None = None
        self._window_origin: QPoint | None = None
        self._dragging: bool = False

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedSize(120, 120)
        self._hit_radius: float = 32.0
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self._update_tooltip()

        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(preset.timer_ms)
        self._pulse_timer.timeout.connect(self._advance_pulse)

        self.place_bottom_right()

    @property
    def runtime_state(self) -> RuntimeState:
        return self._state

    @property
    def is_tainted(self) -> bool:
        return self._tainted

    @property
    def audio_level(self) -> AudioLevelFrame:
        return self._target_level

    def place_bottom_right(self, margin: int = 22) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        geom = screen.availableGeometry()
        x = geom.right() - self.width() - margin
        y = geom.bottom() - self.height() - margin
        self.move(max(geom.left(), x), max(geom.top(), y))

    def _sync_animation_cadence(self) -> None:
        target_ms = ORB_STATE_PRESETS[self._state].timer_ms
        if self._pulse_timer.interval() != target_ms:
            self._pulse_timer.setInterval(target_ms)
        if self.isVisible():
            if not self._pulse_timer.isActive():
                self._pulse_timer.start()
        elif self._pulse_timer.isActive():
            self._pulse_timer.stop()

    def set_runtime_state(self, state: RuntimeState, *, tainted: bool | None = None) -> None:
        self._state = state
        if tainted is not None:
            self._tainted = bool(tainted)
        if state not in {RuntimeState.LISTENING, RuntimeState.SPEAKING}:
            self._target_level = ZERO_AUDIO_LEVEL
        self._update_tooltip()
        self._sync_animation_cadence()
        self.update()

    def set_tainted(self, tainted: bool) -> None:
        self._tainted = bool(tainted)
        self._update_tooltip()
        self.update()

    def set_audio_level(self, level: AudioLevelFrame) -> None:
        self._target_level = level
        self.update()

    def stop_animation(self) -> None:
        self._pulse_timer.stop()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802
        super().showEvent(event)
        self._sync_animation_cadence()

    def hideEvent(self, event: QHideEvent) -> None:  # noqa: N802
        super().hideEvent(event)
        self._pulse_timer.stop()

    def _update_tooltip(self) -> None:
        preset = ORB_STATE_PRESETS[self._state]
        taint_note = " | datos externos (tainted)" if self._tainted else ""
        self.setToolTip(f"{self.identity.name} — {preset.human_label}{taint_note}")

    def _advance_pulse(self) -> None:
        preset = ORB_STATE_PRESETS[self._state]
        # Smooth linear interpolation of state colors and luminosity
        lerp_rate = 0.14 if preset.timer_ms <= 20 else 0.22
        self._cur_primary = _lerp_rgb(self._cur_primary, preset.primary, lerp_rate)
        self._cur_secondary = _lerp_rgb(self._cur_secondary, preset.secondary, lerp_rate)
        self._cur_core = _lerp_rgb(self._cur_core, preset.core_tint, lerp_rate)
        self._cur_luminosity = _lerp(self._cur_luminosity, preset.luminosity, lerp_rate)
        self._cur_vortex = _lerp(self._cur_vortex, preset.vortex_pull, lerp_rate)

        # Fast attack, smooth exponential decay for organic vocal movement
        self._smooth_rms = _envelope_step(self._smooth_rms, self._target_level.rms)
        self._smooth_low = _envelope_step(self._smooth_low, self._target_level.low)
        self._smooth_mid = _envelope_step(self._smooth_mid, self._target_level.mid)
        self._smooth_high = _envelope_step(self._smooth_high, self._target_level.high)

        energy_boost = 1.0 + self._smooth_rms * 1.9 + self._smooth_high * 0.9
        self._phase = (self._phase + preset.flow_speed * energy_boost) % (200.0 * math.pi)
        self._particle_phase = (
            self._particle_phase + (0.025 + preset.flow_speed * 0.55) * (1.0 + self._smooth_rms * 2.6)
        ) % (200.0 * math.pi)
        self.update()

    @property
    def hit_radius(self) -> float:
        return self._hit_radius

    def is_within_hit_radius(self, pos: QPointF) -> bool:
        """Radius-based hit test so transparent padding stays non-interactive without setMask."""
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        return math.hypot(pos.x() - cx, pos.y() - cy) <= self._hit_radius

    def render_orb_image(self, *, dpr: float | None = None) -> QImage:
        """Composite the orb into an ARGB32_Premultiplied buffer with soft radial alpha falloff."""
        scale = float(dpr) if dpr is not None else max(1.0, float(self.devicePixelRatioF()))
        pixel_w = max(1, int(round(self.width() * scale)))
        pixel_h = max(1, int(round(self.height() * scale)))

        image = QImage(pixel_w, pixel_h, QImage.Format.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(scale)
        image.fill(Qt.GlobalColor.transparent)

        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        cx = self.width() / 2.0
        cy = self.height() / 2.0

        breath = (math.sin(self._phase * 0.9) + 1.0) * 0.5
        rms = self._smooth_rms
        low = self._smooth_low
        mid = self._smooth_mid
        high = self._smooth_high
        lum = self._cur_luminosity

        p_r, p_g, p_b = (int(self._cur_primary[0]), int(self._cur_primary[1]), int(self._cur_primary[2]))
        s_r, s_g, s_b = (int(self._cur_secondary[0]), int(self._cur_secondary[1]), int(self._cur_secondary[2]))
        c_r, c_g, c_b = (int(self._cur_core[0]), int(self._cur_core[1]), int(self._cur_core[2]))

        # Base radius responds organically to vocal RMS + vortex pull/expansion
        base_r = 21.0 + breath * 2.0 + rms * 7.2 - self._cur_vortex * (3.0 * (0.5 + 0.5 * math.sin(self._phase * 1.4)))

        # 1. Subtle translucent dark radial base behind the core (SourceOver) for legibility on white backgrounds
        backdrop_r = base_r + 12.5
        backdrop = QRadialGradient(cx, cy, backdrop_r)
        backdrop.setColorAt(0.0, QColor(8, 13, 25, 168))
        backdrop.setColorAt(0.55, QColor(10, 16, 30, 104))
        backdrop.setColorAt(0.80, QColor(p_r, p_g, p_b, int(24 * lum + rms * 28)))
        backdrop.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(backdrop)
        painter.drawEllipse(
            QRectF(cx - backdrop_r, cy - backdrop_r, backdrop_r * 2.0, backdrop_r * 2.0)
        )

        # 2. Additive plasma energy waves (5 overlapping harmonic ribbons via CompositionMode_Plus)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Plus)
        ribbon_specs = (
            (1.05, 1.00, 0.31, 0.13, False, 0.42),
            (0.97, -1.27, -0.43, 0.16, True, 0.46),
            (0.89, 1.63, 0.59, 0.12, False, 0.48),
            (0.81, -1.91, -0.71, 0.15, True, 0.44),
            (0.72, 2.23, 0.87, 0.10, False, 0.52),
        )

        ambient_ripple = 0.75 if self._state is not RuntimeState.IDLE else 0.42
        for idx, (r_scale, p_mult, t_speed, ecc, use_sec, a_weight) in enumerate(ribbon_specs):
            r_r, r_g, r_b = (s_r, s_g, s_b) if use_sec else (p_r, p_g, p_b)
            ribbon_r = base_r * r_scale + low * (2.4 - idx * 0.25)
            path = _build_harmonic_blob(
                cx=cx,
                cy=cy,
                base_radius=ribbon_r,
                phase=self._phase * p_mult + idx * 1.18,
                tilt=self._phase * t_speed + idx * 0.7,
                eccentricity=ecc + mid * 0.08,
                low=low,
                mid=mid,
                high=high,
                ambient_ripple=ambient_ripple,
            )

            fill_grad = QRadialGradient(cx, cy, ribbon_r * 1.25)
            alpha_inner = min(215, int((62 + 88 * lum + rms * 85) * a_weight))
            alpha_mid = min(175, int((44 + 62 * lum + mid * 65) * a_weight))
            fill_grad.setColorAt(0.0, QColor(c_r, c_g, c_b, alpha_inner))
            fill_grad.setColorAt(0.58, QColor(r_r, r_g, r_b, alpha_mid))
            fill_grad.setColorAt(1.0, QColor(r_r, r_g, r_b, 0))
            painter.setBrush(fill_grad)

            stroke_alpha = min(210, int((58 + 72 * lum + high * 90) * a_weight))
            painter.setPen(QPen(QColor(r_r, r_g, r_b, stroke_alpha), 1.05 + high * 0.55))
            painter.drawPath(path)

        # 3. Inner radiant energy nucleus (converges in thinking, radiates in speaking/listening)
        core_r = max(8.5, base_r * (0.44 + 0.14 * breath + rms * 0.20 - self._cur_vortex * 0.10))
        core_grad = QRadialGradient(cx, cy, core_r * 1.25)
        core_grad.setColorAt(0.0, QColor(255, 255, 255, min(245, int(130 + 95 * lum + rms * 40))))
        core_grad.setColorAt(0.38, QColor(c_r, c_g, c_b, min(220, int(115 + 75 * lum + rms * 55))))
        core_grad.setColorAt(0.76, QColor(p_r, p_g, p_b, min(140, int(52 + 45 * lum))))
        core_grad.setColorAt(1.0, QColor(p_r, p_g, p_b, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(core_grad)
        painter.drawEllipse(QRectF(cx - core_r, cy - core_r, core_r * 2.0, core_r * 2.0))

        # 4. Subtle orbital micro-particles accelerating with vocal energy
        particle_count = 10
        for idx in range(particle_count):
            angle = self._particle_phase * (0.85 + (idx % 3) * 0.35) + idx * (2.0 * math.pi / particle_count)
            orbit_r = base_r + 4.2 + (idx % 4) * 2.4 + rms * 4.5 + math.sin(self._phase + idx) * 1.6
            if self._cur_vortex > 0.15:
                orbit_r -= (self._cur_vortex * 5.2) * ((math.sin(self._phase * 1.3 + idx) + 1.0) * 0.5)
            px = cx + math.cos(angle) * orbit_r
            py = cy + math.sin(angle) * orbit_r * (0.84 + (idx % 2) * 0.18)
            spark_r = 1.05 + (idx % 2) * 0.45 + high * 0.90
            spark_alpha = min(230, int(55 + 85 * lum + (rms + high) * 95))
            sp_color = QColor(c_r, c_g, c_b, spark_alpha) if idx % 2 == 0 else QColor(s_r, s_g, s_b, spark_alpha)
            painter.setBrush(sp_color)
            painter.drawEllipse(QRectF(px - spark_r, py - spark_r, spark_r * 2.0, spark_r * 2.0))

        # 5. Integrated discontinuous amber interference filament when tainted == True
        if self._tainted:
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            taint_r = min(min(cx, cy) - 11.0, base_r + 8.8 + rms * 2.8)
            taint_pen = QPen(QColor(245, 158, 11, int(135 + breath * 70)), 1.2)
            taint_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(taint_pen)

            segments = 7
            drift = self._phase * 18.0
            for seg in range(segments):
                seg_start = math.radians(drift + seg * (360.0 / segments))
                seg_span = math.radians(22.0 + math.sin(self._phase + seg) * 4.0)
                seg_path = QPainterPath()
                steps = 6
                for step_i in range(steps + 1):
                    ang = seg_start + (seg_span * step_i) / steps
                    wobble = math.sin(ang * 5.0 - self._phase * 2.0) * (1.2 + high * 1.6)
                    pt = QPointF(
                        cx + math.cos(ang) * (taint_r + wobble),
                        cy + math.sin(ang) * (taint_r + wobble),
                    )
                    if step_i == 0:
                        seg_path.moveTo(pt)
                    else:
                        seg_path.lineTo(pt)
                painter.drawPath(seg_path)

        # 6. Soft radial alpha feather via DestinationIn so glow vanishes smoothly before borders
        feather_r = min(cx, cy) - 2.0
        feather = QRadialGradient(cx, cy, feather_r)
        feather.setColorAt(0.0, QColor(0, 0, 0, 255))
        feather.setColorAt(0.76, QColor(0, 0, 0, 255))
        feather.setColorAt(0.92, QColor(0, 0, 0, 72))
        feather.setColorAt(0.98, QColor(0, 0, 0, 0))
        feather.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(feather)
        painter.drawRect(QRectF(0.0, 0.0, float(self.width()), float(self.height())))

        painter.end()
        return image

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        del event
        image = self.render_orb_image()
        painter = QPainter(self)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        painter.drawImage(0, 0, image)
        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            if not self.is_within_hit_radius(event.position()):
                event.ignore()
                return
            self._drag_origin_global = event.globalPosition().toPoint()
            self._window_origin = self.frameGeometry().topLeft()
            self._dragging = False
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if (
            self._drag_origin_global is not None
            and self._window_origin is not None
            and bool(event.buttons() & Qt.MouseButton.LeftButton)
        ):
            delta = event.globalPosition().toPoint() - self._drag_origin_global
            if not self._dragging and delta.manhattanLength() >= 6:
                self._dragging = True
            if self._dragging:
                self.move(self._window_origin + delta)
            event.accept()
            return

        if self.is_within_hit_radius(event.position()):
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.ignore()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            if self._drag_origin_global is None:
                event.ignore()
                return
            was_dragging = self._dragging
            self._drag_origin_global = None
            self._window_origin = None
            self._dragging = False
            if not was_dragging and self.is_within_hit_radius(event.position()):
                self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)
