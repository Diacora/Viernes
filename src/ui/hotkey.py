from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable
from ctypes import wintypes

from PySide6.QtCore import QAbstractNativeEventFilter, QCoreApplication, QObject, Signal

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

DEFAULT_HOTKEY_ID = 0x5649
DEFAULT_HOTKEY_MODIFIERS = MOD_CONTROL | MOD_ALT | MOD_NOREPEAT
DEFAULT_HOTKEY_VK = 0x56  # 'V'
DEFAULT_HOTKEY_LABEL = "Ctrl+Alt+V"

DEFAULT_VOICE_HOTKEY_ID = 0x564A
DEFAULT_VOICE_HOTKEY_VK = 0x20  # Space
DEFAULT_VOICE_HOTKEY_LABEL = "Ctrl+Alt+Space"


class _Win32Msg(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("message", wintypes.UINT),
        ("wParam", wintypes.WPARAM),
        ("lParam", wintypes.LPARAM),
        ("time", wintypes.DWORD),
        ("pt", wintypes.POINT),
    ]


RegisterHotkeyFn = Callable[[int, int, int, int], bool]
UnregisterHotkeyFn = Callable[[int, int], bool]


def _default_win32_register(hwnd: int, hotkey_id: int, modifiers: int, vk: int) -> bool:
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    return bool(user32.RegisterHotKey(wintypes.HWND(hwnd), hotkey_id, modifiers, vk))


def _default_win32_unregister(hwnd: int, hotkey_id: int) -> bool:
    user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    return bool(user32.UnregisterHotKey(wintypes.HWND(hwnd), hotkey_id))


class _Win32HotkeyEventFilter(QAbstractNativeEventFilter):
    """Intercepts Windows WM_HOTKEY messages without admin rights or global hooks."""

    def __init__(self, hotkey_id: int, callback: Callable[[], None]) -> None:
        super().__init__()
        self._hotkey_id = hotkey_id
        self._callback = callback

    def nativeEventFilter(self, eventType: object, message: object) -> tuple[bool, int]:  # noqa: N802
        try:
            event_name = bytes(eventType) if not isinstance(eventType, bytes) else eventType
        except Exception:
            event_name = b""

        if event_name not in {b"windows_generic_MSG", b"windows_dispatcher_MSG"}:
            return False, 0

        try:
            addr = int(message)  # type: ignore[arg-type]
            if addr == 0:
                return False, 0
            msg = ctypes.cast(addr, ctypes.POINTER(_Win32Msg)).contents
            if int(msg.message) == WM_HOTKEY and int(msg.wParam) == self._hotkey_id:
                self._callback()
                return True, 0
        except Exception:
            return False, 0

        return False, 0


class GlobalHotkeyManager(QObject):
    """Registers a Win32 global hotkey (Ctrl+Alt+V) with clean non-fatal degradation."""

    triggered = Signal()

    def __init__(
        self,
        *,
        app: QCoreApplication | None = None,
        hotkey_id: int = DEFAULT_HOTKEY_ID,
        modifiers: int = DEFAULT_HOTKEY_MODIFIERS,
        vk: int = DEFAULT_HOTKEY_VK,
        shortcut_label: str = DEFAULT_HOTKEY_LABEL,
        register_fn: RegisterHotkeyFn | None = None,
        unregister_fn: UnregisterHotkeyFn | None = None,
        platform_name: str | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._app = app if app is not None else QCoreApplication.instance()
        self.hotkey_id = int(hotkey_id)
        self.modifiers = int(modifiers)
        self.vk = int(vk)
        self.shortcut_label = shortcut_label
        self._register_fn = register_fn if register_fn is not None else _default_win32_register
        self._unregister_fn = (
            unregister_fn if unregister_fn is not None else _default_win32_unregister
        )
        self._platform_name = platform_name if platform_name is not None else sys.platform
        self._filter: _Win32HotkeyEventFilter | None = None
        self._registered = False
        self._last_warning: str | None = None

    @property
    def is_registered(self) -> bool:
        return self._registered

    @property
    def last_warning(self) -> str | None:
        return self._last_warning

    def register(self) -> bool:
        """Attempt to register the global shortcut; never raises on failure."""
        if self._registered:
            return True

        if not self._platform_name.startswith("win"):
            self._last_warning = (
                f"Atajo global ({self.shortcut_label}) disponible solo en Windows; "
                "usa la burbuja o la bandeja del sistema."
            )
            return False

        try:
            ok = bool(self._register_fn(0, self.hotkey_id, self.modifiers, self.vk))
        except Exception as exc:
            self._last_warning = (
                f"No se pudo registrar el atajo global {self.shortcut_label} ({exc}); "
                "continuando con burbuja y bandeja."
            )
            return False

        if not ok:
            self._last_warning = (
                f"El atajo global {self.shortcut_label} está ocupado o no disponible; "
                "continuando con burbuja y bandeja."
            )
            return False

        self._filter = _Win32HotkeyEventFilter(self.hotkey_id, self.triggered.emit)
        if self._app is not None:
            self._app.installNativeEventFilter(self._filter)
        self._registered = True
        self._last_warning = None
        return True

    def unregister(self) -> None:
        """Idempotently unregister the hotkey and detach the native event filter."""
        if self._filter is not None and self._app is not None:
            try:
                self._app.removeNativeEventFilter(self._filter)
            except Exception:
                pass
        self._filter = None

        if self._registered:
            try:
                self._unregister_fn(0, self.hotkey_id)
            except Exception:
                pass
            self._registered = False
