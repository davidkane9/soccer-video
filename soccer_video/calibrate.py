"""Mark the four corners of the court on one frame of the film."""

from __future__ import annotations

from pathlib import Path

from . import config, video

_HELP = [
    "Click the 4 corners of the court:",
    "1 and 2: the two ends of ONE goal line",
    "3 and 4: carry on round the court",
    "r = start again   Enter = save   q = quit",
]


def run(film: str, config_path: str, at: float, width: int = 1280) -> None:
    import cv2  # imported here so the rest of the tool works without a display

    frame = video.grab_frame(film, at, width)
    h, w = frame.shape[:2]
    clicks: list[tuple[int, int]] = []

    def draw() -> None:
        img = frame.copy()
        for i, line in enumerate(_HELP):
            cv2.putText(img, line, (12, 26 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(img, line, (12, 26 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        for i, (x, y) in enumerate(clicks):
            cv2.circle(img, (x, y), 6, (0, 0, 255), -1)
            cv2.putText(img, str(i + 1), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            if i:
                cv2.line(img, clicks[i - 1], (x, y), (0, 255, 255), 2)
        if len(clicks) == 4:
            cv2.line(img, clicks[3], clicks[0], (0, 255, 255), 2)
        cv2.imshow("calibrate", img)

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((x, y))
            draw()

    cv2.namedWindow("calibrate")
    cv2.setMouseCallback("calibrate", on_mouse)
    draw()
    while True:
        key = cv2.waitKey(50) & 0xFF
        if key == ord("r"):
            clicks.clear()
            draw()
        elif key == ord("q"):
            cv2.destroyAllWindows()
            raise SystemExit("Nothing saved.")
        elif key in (13, 10) and len(clicks) == 4:
            break
    cv2.destroyAllWindows()

    corners = [[x / w, y / h] for x, y in clicks]
    config.save_corners(config_path, corners)
    print(f"Saved court corners to {Path(config_path).resolve()}")
