"""Record one real Tk demo window and its native image-picker dialog.

Only pixels from the selected process's windows are captured.  This script
does not click anything or call the model; the GUI is operated separately.
Touch ``--stop-file`` to end recording before ``--max-seconds``.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageGrab, ImageOps


USER32 = ctypes.windll.user32
USER32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
USER32.FindWindowW.restype = wintypes.HWND
USER32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
USER32.GetWindowThreadProcessId.restype = wintypes.DWORD
USER32.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
USER32.GetClassNameW.restype = ctypes.c_int
USER32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
USER32.GetWindowTextW.restype = ctypes.c_int
USER32.IsWindowVisible.argtypes = [wintypes.HWND]
USER32.IsWindowVisible.restype = wintypes.BOOL
USER32.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
USER32.GetCursorPos.restype = wintypes.BOOL
USER32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
USER32.ClientToScreen.restype = wintypes.BOOL

GDI32 = ctypes.windll.gdi32
USER32.GetWindowDC.argtypes = [wintypes.HWND]
USER32.GetWindowDC.restype = wintypes.HDC
USER32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
USER32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
USER32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
GDI32.CreateCompatibleDC.argtypes = [wintypes.HDC]
GDI32.CreateCompatibleDC.restype = wintypes.HDC
GDI32.CreateCompatibleBitmap.argtypes = [wintypes.HDC, ctypes.c_int, ctypes.c_int]
GDI32.CreateCompatibleBitmap.restype = wintypes.HBITMAP
GDI32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
GDI32.SelectObject.restype = wintypes.HGDIOBJ
GDI32.GetDIBits.argtypes = [wintypes.HDC, wintypes.HBITMAP, wintypes.UINT, wintypes.UINT,
                            ctypes.c_void_p, ctypes.c_void_p, wintypes.UINT]
GDI32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
GDI32.DeleteDC.argtypes = [wintypes.HDC]

FPS = 15
VIDEO_SIZE = (1280, 720)
CONTENT_BOX = (20, 53, 1260, 706)


def window_text(hwnd: int) -> str:
    buffer = ctypes.create_unicode_buffer(512)
    USER32.GetWindowTextW(hwnd, buffer, len(buffer))
    return buffer.value


def window_class(hwnd: int) -> str:
    buffer = ctypes.create_unicode_buffer(256)
    USER32.GetClassNameW(hwnd, buffer, len(buffer))
    return buffer.value


def process_id(hwnd: int) -> int:
    pid = wintypes.DWORD()
    USER32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return pid.value


def modal_for(hwnd: int) -> int | None:
    parent_pid = process_id(hwnd)
    found: list[int] = []
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    @callback_type
    def each(candidate: int, _unused: int) -> bool:
        if (candidate != hwnd and USER32.IsWindowVisible(candidate) and
                process_id(candidate) == parent_pid and window_class(candidate) == "#32770"):
            found.append(candidate)
        return True

    USER32.EnumWindows(each, 0)
    return found[0] if found else None


def point_on_screen(hwnd: int) -> tuple[int, int]:
    origin = wintypes.POINT(0, 0)
    USER32.ClientToScreen(hwnd, ctypes.byref(origin))
    return origin.x, origin.y


def capture_window(hwnd: int) -> Image.Image:
    """Grab window pixels, falling back to Win32 window rendering."""
    try:
        return ImageGrab.grab(window=hwnd).convert("RGB")
    except OSError:
        rect = wintypes.RECT()
        USER32.GetWindowRect(hwnd, ctypes.byref(rect))
        width, height = rect.right - rect.left, rect.bottom - rect.top
        if min(width, height) <= 0:
            raise
        dc = USER32.GetWindowDC(hwnd)
        memory = GDI32.CreateCompatibleDC(dc)
        bitmap = GDI32.CreateCompatibleBitmap(dc, width, height)
        previous = GDI32.SelectObject(memory, bitmap)
        try:
            if not USER32.PrintWindow(hwnd, memory, 2):
                raise OSError("Windows could not render the demo window")
            GDI32.SelectObject(memory, previous)
            header = (ctypes.c_int32 * 10)(40, width, -height, (32 << 16) | 1, 0, 0, 0, 0, 0, 0)
            data = ctypes.create_string_buffer(width * height * 4)
            if GDI32.GetDIBits(memory, bitmap, 0, height, data, header, 0) != height:
                raise OSError("Could not read the rendered demo window")
            return Image.frombytes("RGB", (width, height), data.raw, "raw", "BGRX")
        finally:
            GDI32.SelectObject(memory, previous)
            GDI32.DeleteObject(bitmap)
            GDI32.DeleteDC(memory)
            USER32.ReleaseDC(hwnd, dc)


def frame(main_hwnd: int, label: str) -> tuple[np.ndarray, bool]:
    base = Image.new("RGB", VIDEO_SIZE, "#edf3f6")
    draw = ImageDraw.Draw(base)
    font = ImageFont.truetype("C:/Windows/Fonts/arialbd.ttf", 22)
    draw.rectangle((0, 0, 1280, 43), fill="#15394c")
    draw.text((22, 10), label + "  |  Live interactive demo", font=font, fill="white")
    raw = capture_window(main_hwnd)
    fit = ImageOps.contain(raw, (CONTENT_BOX[2] - CONTENT_BOX[0],
                                 CONTENT_BOX[3] - CONTENT_BOX[1]), Image.Resampling.LANCZOS)
    main_x = CONTENT_BOX[0] + ((CONTENT_BOX[2] - CONTENT_BOX[0]) - fit.width) // 2
    main_y = CONTENT_BOX[1] + ((CONTENT_BOX[3] - CONTENT_BOX[1]) - fit.height) // 2
    base.paste(fit, (main_x, main_y))
    modal = modal_for(main_hwnd)
    cursor = wintypes.POINT()
    USER32.GetCursorPos(ctypes.byref(cursor))
    if modal is not None:
        raw_dialog = capture_window(modal)
        dialog = ImageOps.contain(raw_dialog, (1000, 590), Image.Resampling.LANCZOS)
        dx, dy = (1280 - dialog.width) // 2, (720 - dialog.height) // 2
        draw = ImageDraw.Draw(base)
        draw.rounded_rectangle((dx - 9, dy - 9, dx + dialog.width + 9, dy + dialog.height + 9),
                               radius=10, fill="white", outline="#587183", width=2)
        base.paste(dialog, (dx, dy))
        ox, oy = point_on_screen(modal)
        pointer_x = dx + (cursor.x - ox) * dialog.width / max(1, raw_dialog.width)
        pointer_y = dy + (cursor.y - oy) * dialog.height / max(1, raw_dialog.height)
    else:
        ox, oy = point_on_screen(main_hwnd)
        pointer_x = main_x + (cursor.x - ox) * fit.width / max(1, raw.width)
        pointer_y = main_y + (cursor.y - oy) * fit.height / max(1, raw.height)
    if 0 <= pointer_x < 1280 and 0 <= pointer_y < 720:
        draw = ImageDraw.Draw(base)
        x, y = int(pointer_x), int(pointer_y)
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), outline="#d12e49", width=3)
    return cv2.cvtColor(np.asarray(base), cv2.COLOR_RGB2BGR), modal is not None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=120)
    args = parser.parse_args()
    hwnd = USER32.FindWindowW(None, args.title)
    if not hwnd:
        raise RuntimeError(f"Demo window not found: {args.title}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"avc1"), FPS, VIDEO_SIZE)
    if not writer.isOpened():
        raise RuntimeError("H.264 VideoWriter unavailable")
    began = time.perf_counter()
    frames = 0
    last_modal = None
    try:
        while time.perf_counter() - began < args.max_seconds and not args.stop_file.exists():
            scheduled = began + frames / FPS
            delay = scheduled - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            picture, modal = frame(hwnd, args.label)
            writer.write(picture)
            frames += 1
            if modal != last_modal:
                print(f"{frames/FPS:.2f}s modal={'open' if modal else 'closed'}", flush=True)
                last_modal = modal
    finally:
        writer.release()
    print(f"Saved {args.output}: {frames} frames ({frames/FPS:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
