"""Record the final Tk demo and its native image picker on Windows."""

import argparse
import ctypes
from ctypes import wintypes
import json
from pathlib import Path
import threading
import time

import cv2

from part3.demo_final_multicontext_anyup import FinalDemo, TITLE
from tools.record_tk_demo_window import FPS, USER32, VIDEO_SIZE, frame, modal_for

USER32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
USER32.PostMessageW.restype = wintypes.BOOL
USER32.GetDlgItem.argtypes = [wintypes.HWND, ctypes.c_int]
USER32.GetDlgItem.restype = wintypes.HWND


def record(output, images):
    app = FinalDemo()
    app.window.update()
    hwnd = USER32.FindWindowW(None, TITLE)
    if not hwnd:
        raise RuntimeError("The Tk demo window did not open")
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), FPS, VIDEO_SIZE)
    if not writer.isOpened():
        raise RuntimeError("Could not open the H.264 recorder")
    stop = threading.Event()
    failure = []
    events = []
    observed = []
    select_image = app.select_image
    count = 0

    def capture():
        nonlocal count
        modal_open = None
        clicked = False
        next_frame = time.monotonic()
        try:
            while not stop.is_set():
                picture, visible = frame(hwnd, "Part 3")
                writer.write(picture)
                count += 1
                if visible:
                    if modal_open is None:
                        modal_open = count
                        events.append({"frame": count, "event": "picker_open"})
                    if not clicked and count - modal_open >= 2 * FPS:
                        modal = modal_for(hwnd)
                        if modal:
                            button = USER32.GetDlgItem(modal, 1)
                            if button:
                                USER32.PostMessageW(button, 0x00F5, 0, 0)
                            else:
                                USER32.PostMessageW(modal, 0x0111, 1, 0)
                            clicked = True
                elif modal_open is not None:
                    events.append({"frame": count, "event": "picker_closed"})
                    modal_open, clicked = None, False
                next_frame = max(next_frame + 1 / FPS, time.monotonic())
                stop.wait(max(0, next_frame - time.monotonic()))
        except Exception as error:
            failure.append(error)
            stop.set()
        finally:
            writer.release()

    def end():
        stop.set()
        app.window.quit()

    def wait_result(index):
        if app.error or failure:
            end()
        elif app.last_result:
            observed.append(app.last_result)
            events.append({"frame": count, "event": "result", "image": images[index].name})
            if index + 1 == len(images):
                app.window.after(4800, end)
            else:
                app.window.after(4200, lambda: choose(index + 1))
        else:
            app.window.after(60, lambda: wait_result(index))

    def choose(index):
        path = images[index]
        app.select_image = lambda: select_image(initialdir=path.parent, initialfile=path.name)
        events.append({"frame": count, "event": "choose", "image": path.name})
        app.choose_button.invoke()
        wait_result(index)

    thread = threading.Thread(target=capture, daemon=True)
    thread.start()
    app.window.after(2600, lambda: choose(0))
    app.window.after(90000, end)
    app.run_window()
    thread.join(10)
    if failure:
        raise failure[0]
    if app.error:
        raise app.error
    if len(observed) != len(images) or sum(e["event"] == "picker_open" for e in events) != len(images):
        raise RuntimeError(f"Did not record every picker and live result: {events}")
    log = {"fps": FPS, "frames": count, "events": events, "predictions": observed}
    output.with_suffix(".json").write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("images", type=Path, nargs="+")
    args = parser.parse_args()
    record(args.output, [path.resolve(strict=True) for path in args.images])


if __name__ == "__main__":
    main()
