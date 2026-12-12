"""Convert a demo MP4 into a compact review GIF."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-frames", type=int, default=60)
    parser.add_argument("--width", type=int, default=480)
    args = parser.parse_args()
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise OSError(f"Could not open {args.video}")
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 15.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, frame_count // args.max_frames)
    frames = []
    index = 0
    while len(frames) < args.max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        if index % stride == 0:
            height, width = frame.shape[:2]
            target_height = round(height * args.width / width)
            frame = cv2.resize(frame, (args.width, target_height), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        index += 1
    capture.release()
    if not frames:
        raise ValueError("The input video contains no decodable frames.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    duration = max(40, round(1000 * stride / source_fps))
    frames[0].save(args.output, save_all=True, append_images=frames[1:],
                   duration=duration, loop=0, optimize=True)
    print(args.output)


if __name__ == "__main__":
    main()
