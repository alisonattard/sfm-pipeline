import cv2
import numpy as np

from sfm.frames import extract_frames


def test_extract_frames(tmp_path):
    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    rng = np.random.default_rng(0)
    for _ in range(20):
        writer.write(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
    writer.release()

    report = extract_frames(video, tmp_path / "out", seconds=0.5, threshold=0)

    assert [f["index"] for f in report["frames"]] == [0, 5, 10, 15]
    assert len(list((tmp_path / "out").glob("*.jpg"))) == 4
