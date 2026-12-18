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

Only `input/` and `groundtruth/` inside the downloaded sequence are needed.

## 2. Campus Corridor Phone Video (Live Demo / Qualitative Check)

Place any `.mp4` or `.mov` file under `data/videos/` (git-ignored) and run:

```bash
python -m src.demo --video data/videos/corridor.mp4 --method randomized_svd --k 3
```
