"""Generate the synthetic Second Chance AI demo video.

Draws a road scene where two vehicles approach, collide, and stop.
Clearly synthetic - used so the demo works without real accident footage.
Output: sample_data/demo_collision.mp4
"""
from pathlib import Path
import cv2
import numpy as np

OUT = Path(__file__).resolve().parent.parent / "sample_data" / "demo_collision.mp4"
W, H, FPS, SECONDS = 640, 360, 20, 7
COLLIDE_FRAME = 62  # ~3.1s

def draw_car(img, x, y, colour, flip=False):
    cv2.rectangle(img, (x, y), (x + 130, y + 52), colour, -1)
    cv2.rectangle(img, (x + 24, y - 26), (x + 102, y), colour, -1)
    cv2.rectangle(img, (x + 32, y - 20), (x + 58, y - 4), (30, 30, 40), -1)
    cv2.rectangle(img, (x + 66, y - 20), (x + 94, y - 4), (30, 30, 40), -1)
    for cx in (x + 28, x + 102):
        cv2.circle(img, (cx, y + 54), 15, (12, 12, 12), -1)
        cv2.circle(img, (cx, y + 54), 6, (170, 170, 170), -1)
    light_x = x + 128 if not flip else x + 2
    cv2.circle(img, (light_x, y + 18), 6, (180, 240, 255), -1)

def scene(ax, bx, debris=0, flash=0.0, label=""):
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:] = (70, 52, 38)                       # dusk sky/buildings (BGR)
    cv2.rectangle(img, (0, 120), (W, 210), (88, 70, 52), -1)
    for bx0 in range(10, W, 110):               # buildings
        cv2.rectangle(img, (bx0, 40), (bx0 + 80, 205), (96, 78, 60), -1)
        for wy in range(58, 190, 30):
            for wx in range(bx0 + 10, bx0 + 70, 24):
                cv2.rectangle(img, (wx, wy), (wx + 12, wy + 16), (90, 190, 230), -1)
    cv2.rectangle(img, (0, 210), (W, H), (46, 42, 40), -1)   # road
    for x in range(0, W, 80):
        cv2.rectangle(img, (x, 292), (x + 42, 298), (225, 225, 225), -1)
    draw_car(img, ax, 238, (200, 120, 30))      # blue car from left
    draw_car(img, bx, 252, (40, 40, 210), flip=True)  # red car from right
    if debris:
        rng = np.random.default_rng(7)
        for _ in range(debris):
            x, y = int(rng.integers(280, 400)), int(rng.integers(285, 330))
            cv2.circle(img, (x, y), int(rng.integers(2, 6)), (205, 205, 215), -1)
        cv2.putText(img, "COLLISION", (252, 210), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 255), 3)
    if flash > 0:
        img = cv2.addWeighted(img, 1 - flash, np.full_like(img, 255), flash, 0)
    cv2.putText(img, "SYNTHETIC DEMO FOOTAGE", (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 210, 255), 2)
    if label:
        cv2.putText(img, label, (14, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img

def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    total = FPS * SECONDS
    for i in range(total):
        if i < COLLIDE_FRAME:
            t = i / COLLIDE_FRAME
            ax = int(20 + t * 205)          # 20 -> 225
            bx = int(500 - t * 145)         # 500 -> 355 (contact at ~355)
            frame = scene(ax, bx, label="Vehicles approaching...")
        elif i == COLLIDE_FRAME:
            frame = scene(232, 348, debris=70, flash=0.55, label="Impact detected")
        elif i < COLLIDE_FRAME + 8:
            shake = int(np.sin(i * 2.4) * 4)
            frame = scene(230 + shake, 350 - shake, debris=70, label="Vehicles stopped - debris on road")
        else:
            frame = scene(230, 350, debris=70, label="Motionless - emergency alert should trigger")
        writer.write(frame)
    writer.release()
    print(f"Wrote {OUT} ({OUT.stat().st_size} bytes)")

if __name__ == "__main__":
    main()
