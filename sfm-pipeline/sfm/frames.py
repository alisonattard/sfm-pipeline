import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def assess_quality(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var() / 1000
    contrast = gray.std() / 128
    brightness = gray.mean() / 255
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    texture = np.hypot(grad_x, grad_y).mean() / 100
    corners = cv2.goodFeaturesToTrack(gray, maxCorners=500, qualityLevel=0.01, minDistance=10)
    density = 0 if corners is None else len(corners) / 500
    exposure = 1 - abs(brightness - 0.5) * 2

    overall = (
        0.3 * min(sharpness, 1)
        + 0.2 * min(contrast, 1)
        + 0.1 * exposure
        + 0.2 * min(texture, 1)
        + 0.2 * density
    )
    return {
        "sharpness": float(sharpness),
        "contrast": float(contrast),
        "brightness": float(brightness),
        "texture": float(texture),
        "feature_density": float(density),
        "overall": float(overall),
    }


def extract_frames(video_path, output_dir, seconds=0.3, threshold=0.35, rotate=False):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fps = cap.get(cv2.CAP_PROP_FPS)
    interval = max(1, int(fps * seconds))
    records = []
    last = -interval
    index = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if rotate:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        gap = index - last
        if gap >= interval:
            quality = assess_quality(frame)
            # Accept a weak frame after two intervals to avoid losing overlap
            if quality["overall"] >= threshold or gap >= 2 * interval:
                name = f"frame_{index:06d}.jpg"
                if not cv2.imwrite(str(output_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError(f"Could not write {output_dir / name}")
                records.append({"index": index, "filename": name, **quality})
                last = index
        index += 1

    cap.release()
    report = {"fps": fps, "total_frames": index, "interval": interval, "frames": records}
    (output_dir / "report.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="Extract frames from a video for SfM")
    parser.add_argument("video")
    parser.add_argument("-o", "--output", default="output/frames")
    parser.add_argument("--seconds", type=float, default=0.3)
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--rotate", action="store_true", help="rotate 90 degrees clockwise")
    args = parser.parse_args()

    report = extract_frames(args.video, args.output, args.seconds, args.threshold, args.rotate)
    print(f"Saved {len(report['frames'])} of {report['total_frames']} frames to {args.output}")


if __name__ == "__main__":
    main()
