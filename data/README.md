# Dataset Placement Guide

## 1. CDnet 2014 (Recommended for F1 Evaluation)

Download individual sequences (such as `baseline/highway` or `baseline/pedestrians`) from
`http://changedetection.net/` and extract them under `data/cdnet2014/<sequence>/` so the
directory matches:

```text
data/cdnet2014/highway/
  input/
    in000001.jpg
    ...
  groundtruth/
    gt000001.png   (or .bmp)
    ...
  ROI.bmp          (optional)
  temporalROI.txt  (optional)
```

Keep any supplied ROI files alongside `input/` and `groundtruth/`.
The locally extracted baseline sequences are under `data/raw/CDnet14/baseline/`.

## 2. Campus Corridor Phone Video (Live Demo / Qualitative Check)

Place any `.mp4` or `.mov` file under `data/videos/` (git-ignored).
