# Structure from Motion pipeline

Reconstructs a sparse 3D point cloud from a video.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python -m sfm.frames data/video.mov -o output/frames
python -m pytest
```

## Roadmap

- [x] Frame extraction
- [ ] Feature detection (SIFT, ORB, AKAZE)
- [ ] Feature matching and RANSAC
- [ ] Camera intrinsics and two-view geometry
- [ ] Incremental pose estimation (PnP)
- [ ] Triangulation and point cloud export
- [ ] Bundle adjustment
