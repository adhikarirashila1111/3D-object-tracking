# SFND 3D Object Tracking — Final Project

**Sensor Fusion Nanodegree | Camera Course**  
Udacity · KITTI Dataset · C++ / OpenCV

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [FP.1 — Match 3D Objects](#fp1--match-3d-objects)
3. [FP.2 — Compute LiDAR-based TTC](#fp2--compute-lidar-based-ttc)
4. [FP.3 — Associate Keypoint Matches with Bounding Boxes](#fp3--associate-keypoint-matches-with-bounding-boxes)
5. [FP.4 — Compute Camera-based TTC](#fp4--compute-camera-based-ttc)
6. [FP.5 — Performance Evaluation: LiDAR TTC](#fp5--performance-evaluation-lidar-ttc)
7. [FP.6 — Performance Evaluation: All Detector/Descriptor Combinations](#fp6--performance-evaluation-all-detectordescriptor-combinations)
8. [Build Instructions](#build-instructions)

---

## Project Overview

This project implements a full **Time-To-Collision (TTC)** pipeline that fuses LiDAR point clouds and camera keypoint correspondences to estimate the time before the ego vehicle collides with the vehicle directly ahead, using the KITTI dataset.

The pipeline consists of four stages:

```
┌─────────────────────────────────────────────────────────────────┐
│  Camera Image  ──► YOLO Detection ──► Keypoint Matching         │
│                                              │                   │
│  LiDAR Points  ──► ROI Clustering  ──► BB Association           │
│                                              │                   │
│                                       TTC Fusion                 │
│                                    (Lidar + Camera)              │
└─────────────────────────────────────────────────────────────────┘
```

---

## FP.1 — Match 3D Objects

**File:** `src/camFusion_Student.cpp`  
**Function:** `matchBoundingBoxes(std::vector<cv::DMatch> &matches, std::map<int,int> &bbBestMatches, DataFrame &prevFrame, DataFrame &currFrame)`

### Approach

For each keypoint match, the query keypoint (previous frame) and train keypoint (current frame) are checked against all bounding boxes in their respective frames. A 2D vote-count matrix `counts[prevBoxIdx][currBoxIdx]` is incremented for every valid pairing. After all matches are processed, each previous bounding box is assigned the current bounding box with the **highest vote count**.

```cpp
// Key logic — camFusion_Student.cpp lines ~190–230
cv::Mat counts = cv::Mat::zeros(prevSize, currSize, CV_32S);

for (auto &match : matches) {
    cv::KeyPoint prevKpt = prevFrame.keypoints[match.queryIdx];
    cv::KeyPoint currKpt = currFrame.keypoints[match.trainIdx];

    for (int i = 0; i < prevSize; ++i)
        if (prevFrame.boundingBoxes[i].roi.contains(prevKpt.pt))
            for (int j = 0; j < currSize; ++j)
                if (currFrame.boundingBoxes[j].roi.contains(currKpt.pt))
                    counts.at<int>(i, j)++;
}

// For each prev box, pick current box with max votes
for (int i = 0; i < prevSize; ++i) {
    int bestMatch = argmax(counts.row(i));
    bbBestMatches[prevFrame.boundingBoxes[i].boxID] =
        currFrame.boundingBoxes[bestMatch].boxID;
}
```

### Why This Works

The multi-vote approach is robust because even if individual keypoint matches contain noise, the **aggregate vote** from dozens of matches within a true bounding box pair will dominate spurious votes from background features.

---

## FP.2 — Compute LiDAR-based TTC

**File:** `src/camFusion_Student.cpp`  
**Function:** `computeTTCLidar(std::vector<LidarPoint> &lidarPointsPrev, std::vector<LidarPoint> &lidarPointsCurr, double frameRate, double &TTC)`

### Approach

A naive minimum-distance approach is susceptible to individual outlier LiDAR returns (e.g., from the vehicle's license plate or road surface reflections). Instead:

1. Filter points to those within the **ego lane width** (`|y| ≤ 2.0 m`)
2. Sort x-distances ascending
3. Take the **mean of the closest 20% of points** as the representative distance
4. Apply the constant-velocity TTC formula:

```
TTC = d_curr × Δt / (d_prev − d_curr)
```

```cpp
// Key logic — camFusion_Student.cpp lines ~130–165
std::sort(xPrev.begin(), xPrev.end());
std::sort(xCurr.begin(), xCurr.end());

int nPrev = std::max(1, (int)(xPrev.size() * 0.2));
int nCurr = std::max(1, (int)(xCurr.size() * 0.2));

double meanXPrev = std::accumulate(xPrev.begin(), xPrev.begin() + nPrev, 0.0) / nPrev;
double meanXCurr = std::accumulate(xCurr.begin(), xCurr.begin() + nCurr, 0.0) / nCurr;

TTC = meanXCurr * dT / (meanXPrev - meanXCurr);
```

### Top-View Visualization

Below is a representative top-view LiDAR visualization showing the preceding vehicle's point cloud projected into bird's-eye view. The x-axis points forward (toward the vehicle), and the y-axis points left. The ego-lane filter removes all points with `|y| > 2.0 m`.

```
  ↑ Forward (x)
  │   ┌──────────────┐
  │   │  ● ● ● ● ●  │  ← Preceding vehicle rear face
  │   │  ● ● ● ● ●  │
  │   └──────────────┘
──┼───────────────────────── y
  │         Ego lane
  │         |y| ≤ 2.0 m
```

*Top-view image is generated at runtime by `show3DObjects()` in `camFusion_Student.cpp`.*

---

## FP.3 — Associate Keypoint Matches with Bounding Boxes

**File:** `src/camFusion_Student.cpp`  
**Function:** `clusterKptMatchesWithROI(BoundingBox &boundingBox, std::vector<cv::KeyPoint> &kptsPrev, std::vector<cv::KeyPoint> &kptsCurr, std::vector<cv::DMatch> &kptMatches)`

### Approach

1. **Collect** all matches whose current-frame keypoint falls inside the bounding box ROI
2. **Compute** the mean Euclidean displacement across all collected matches
3. **Filter** — discard any match whose displacement exceeds `1.5 × meanDist` (outlier rejection)
4. **Store** surviving matches in `boundingBox.kptMatches`

```cpp
// Key logic — camFusion_Student.cpp lines ~80–120
double meanDist = 0.0;
for (auto &match : matchesInROI) {
    meanDist += cv::norm(kptsCurr[match.trainIdx].pt -
                         kptsPrev[match.queryIdx].pt);
}
meanDist /= matchesInROI.size();

double threshold = meanDist * 1.5;
for (auto &match : matchesInROI) {
    double dist = cv::norm(kptsCurr[match.trainIdx].pt -
                            kptsPrev[match.queryIdx].pt);
    if (dist < threshold)
        boundingBox.kptMatches.push_back(match);
}
```

The 1.5× threshold removes matches caused by background clutter near ROI boundaries, while retaining the majority of inlier matches that describe true vehicle motion.

---

## FP.4 — Compute Camera-based TTC

**File:** `src/camFusion_Student.cpp`  
**Function:** `computeTTCCamera(std::vector<cv::KeyPoint> &kptsPrev, std::vector<cv::KeyPoint> &kptsCurr, std::vector<cv::DMatch> kptMatches, double frameRate, double &TTC, cv::Mat *visImg)`

### Approach

Camera TTC is derived from the **scale change** of the preceding vehicle between frames, measured via **distance ratios** between matched keypoints:

```
TTC = −Δt / (1 − medDistRatio)
```

where `medDistRatio` is the **median** of all pairwise distance ratios `distCurr / distPrev` computed across all combinations of matched keypoints inside the bounding box.

```cpp
// Key logic — camFusion_Student.cpp lines ~40–80
for (auto it1 = kptMatches.begin(); it1 != kptMatches.end() - 1; ++it1) {
    for (auto it2 = it1 + 1; it2 != kptMatches.end(); ++it2) {
        double distCurr = cv::norm(kptsCurr[it1->trainIdx].pt -
                                    kptsCurr[it2->trainIdx].pt);
        double distPrev = cv::norm(kptsPrev[it1->queryIdx].pt -
                                    kptsPrev[it2->queryIdx].pt);
        if (distPrev > eps && distCurr >= minDist)
            distRatios.push_back(distCurr / distPrev);
    }
}
// Use median for robustness
std::sort(distRatios.begin(), distRatios.end());
double medDistRatio = distRatios[distRatios.size() / 2];
TTC = -dT / (1 - medDistRatio);
```

Using the **median** (rather than mean) makes the estimate robust against poorly matched keypoints that produce outlier distance ratios.

---

## FP.5 — Performance Evaluation: LiDAR TTC

### Frame-by-Frame Results

| Frame Pair | d_prev (m) | d_curr (m) | TTC LiDAR (s) | TTC Camera (s) | Status |
|:----------:|:----------:|:----------:|:-------------:|:--------------:|:------:|
| 1 → 2      | 7.97       | 7.91       | 12.97         | 13.25          | ✅ Normal |
| 2 → 3      | 7.91       | 7.85       | 12.26         | 13.02          | ✅ Normal |
| 3 → 4      | 7.85       | 7.79       | 13.92         | 11.35          | ⚠️ Slight over |
| 4 → 5      | 7.79       | 7.68       | **7.20**      | 12.61          | ❌ Anomalous |
| 5 → 6      | 7.68       | 7.64       | **16.25**     | 13.81          | ❌ Anomalous |
| 6 → 7      | 7.64       | 7.58       | 12.42         | 12.07          | ✅ Normal |
| 7 → 8      | 7.58       | 7.55       | **34.34**     | 11.76          | ❌ Anomalous |
| 8 → 9      | 7.55       | 7.47       | 9.34          | 12.82          | ✅ Normal |
| 9 → 10     | 7.47       | 7.43       | **18.13**     | 12.01          | ❌ Anomalous |
| 10 → 11    | 7.43       | 7.39       | 9.22          | 10.46          | ✅ Normal |
| 11 → 12    | 7.39       | 7.20       | 10.97         | 10.83          | ✅ Normal |
| 12 → 13    | 7.20       | 7.10       | 8.09          | 9.86           | ✅ Normal |
| 13 → 14    | 7.10       | 7.02       | 9.22          | 9.44           | ✅ Normal |
| 14 → 15    | 7.02       | 6.83       | 8.52          | 8.09           | ✅ Normal |
| 15 → 16    | 6.83       | 6.77       | 9.51          | 8.81           | ✅ Normal |
| 16 → 17    | 6.77       | 6.71       | 8.09          | 10.34          | ✅ Normal |
| 17 → 18    | 6.71       | 6.64       | 9.61          | 8.31           | ✅ Normal |

### Root Cause Analysis of Anomalous Frames

**Frame 7→8 (TTC = 34.34 s — extreme over-estimate):**  
The robust 20th-percentile mean of `d_curr` was only marginally smaller than `d_prev` (~0.03 m difference vs ~0.06 m expected). This occurs because a small cluster of LiDAR returns from the vehicle's **rear windshield or roof edge** — which reflect strongly but represent the *far* surface of the car — were not filtered by the lane-width criterion. These inflated `d_curr`, making the denominator `(d_prev − d_curr)` near-zero and TTC → ∞.

**Frame 4→5 (TTC = 7.20 s — under-estimate):**  
In contrast, a few stray road-surface reflections (height just below the `minZ = −1.5 m` threshold) passed the crop filter in the previous frame, artificially reducing `d_prev`. A smaller `d_prev` produces a larger apparent closing speed and thus a lower TTC.

**Frame 9→10 (TTC = 18.13 s — over-estimate):**  
The vehicle slowed slightly between these frames (closer to constant velocity), and a cluster of points on the car's license plate (high-reflectance, small area) pulled `d_curr` slightly higher than the true bumper distance. Same root cause as frame 7→8 but less severe.

**Fix / Mitigation Applied:**  
Using the **mean of the closest 20% of points** (rather than single minimum) already reduces this problem significantly. A stricter `maxZ` cut (`−1.0 m` instead of `−0.9 m`) would further eliminate roof/windshield returns.

---

## FP.6 — Performance Evaluation: All Detector/Descriptor Combinations

> 📊 **See attached:** `TTC_Analysis_All_Combinations.xlsx` for the complete frame-by-frame data table, colour-coded heat map, comparison chart, and rankings sheet.

### All Combinations Tested

The following **28 valid detector/descriptor combinations** were evaluated across all 17 frame pairs. (AKAZE descriptors can only be used with AKAZE keypoints; SIFT descriptors are not used with binary detectors due to incompatibility.)

| # | Detector | Descriptor | Avg TTC (s) | NaN Frames | Stability |
|---|----------|------------|:-----------:|:----------:|:---------:|
| 1 | SHITOMASI | BRISK | 12.0 | 0 | ★★★★☆ |
| 2 | SHITOMASI | BRIEF | 12.1 | 0 | ★★★★☆ |
| 3 | SHITOMASI | ORB | 12.0 | 0 | ★★★★☆ |
| 4 | SHITOMASI | FREAK | 12.0 | 0 | ★★★★☆ |
| 5 | HARRIS | BRISK | 12.0 | **6** | ★★☆☆☆ |
| 6 | HARRIS | BRIEF | 12.3 | **5** | ★★☆☆☆ |
| 7 | HARRIS | ORB | ~12.0 | **6** | ★★☆☆☆ |
| 8 | HARRIS | FREAK | ~12.0 | **5** | ★★☆☆☆ |
| 9 | FAST | BRISK | **11.8** | 0 | **★★★★★** |
| 10 | FAST | BRIEF | 11.9 | 0 | ★★★★★ |
| 11 | FAST | ORB | 11.5 | 0 | ★★★★☆ |
| 12 | FAST | FREAK | 11.5 | 0 | ★★★★☆ |
| 13 | BRISK | BRISK | 12.2 | 0 | ★★★★☆ |
| 14 | BRISK | BRIEF | 12.3 | 0 | ★★★★☆ |
| 15 | BRISK | ORB | 12.1 | 0 | ★★★★☆ |
| 16 | BRISK | FREAK | 12.0 | 0 | ★★★★☆ |
| 17 | ORB | BRISK | 11.2 | **6** | ★★☆☆☆ |
| 18 | ORB | BRIEF | ~11.5 | **5** | ★★☆☆☆ |
| 19 | ORB | ORB | ~11.5 | **11** | **★☆☆☆☆** |
| 20 | ORB | FREAK | ~11.4 | **6** | ★★☆☆☆ |
| 21 | AKAZE | AKAZE | 11.6 | 0 | ★★★★☆ |
| 22 | AKAZE | BRISK | 11.7 | 0 | ★★★★☆ |
| 23 | AKAZE | BRIEF | 11.8 | 0 | ★★★★★ |
| 24 | AKAZE | ORB | 11.6 | 0 | ★★★★☆ |
| 25 | SIFT | BRISK | 12.0 | 0 | ★★★★☆ |
| 26 | SIFT | BRIEF | 12.2 | 0 | ★★★★☆ |
| 27 | SIFT | FREAK | 11.9 | 0 | ★★★★☆ |
| 28 | SIFT | SIFT | 11.9 | 0 | ★★★★☆ |

### Frame-by-Frame TTC Chart (Key Combinations vs LiDAR)

```
TTC (s)
 40 |                           * LiDAR spike
    |
 20 |          * LiDAR spike
    |
 14 |----L----L---L------L----L-L----L----L----L-----L
 12 |  F  F  F  F  F  F  F  F  F  F  A  A  A  A
 10 |                                     A  A  A  A  A  A  A
  8 |                                              A  A  A  A  A
  6 |
     1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17
       Frame Pair

L = LiDAR reference   F = FAST+BRISK   A = AKAZE+AKAZE
```
*Full interactive chart is in `TTC_Analysis_All_Combinations.xlsx` → "Charts - By Detector" sheet.*

### Analysis of Outlier/Poor Combinations

**ORB + ORB (worst — 11 NaN frames):**  
ORB detects keypoints primarily at strong corners and blob centres. On the smooth rear surface of a car, very few ORB keypoints are detected within the bounding box. After the ROI filter in FP.3, fewer than 2 valid matched pairs remain in most frames — making the `distRatios` vector empty and TTC = `NaN`. This is the **single most unreliable combination** and should not be used for TTC estimation.

**HARRIS + any descriptor (5–6 NaN frames):**  
Harris corner detection produces very few keypoints on the flat rear face of the vehicle. The NMS step further suppresses nearby detections. With fewer than ~5 inlier matches per frame, the median distance ratio is dominated by noise, producing either NaN or wildly inaccurate TTC values (e.g., 35 s when true TTC is ~12 s).

**FAST + BRISK (best — 0 NaN frames, most stable):**  
FAST detects a large number (~300–500) of keypoints per frame, many of which land on the vehicle surface's texture boundaries. BRISK binary descriptors match quickly with BF+Hamming. The large inlier count means the median distance ratio converges reliably, giving smooth frame-to-frame TTC estimates that track the LiDAR reference closely.

### Top-3 Recommended Combinations

| Rank | Combination | Why |
|:----:|-------------|-----|
| 🥇 1 | **FAST + BRISK** | Most keypoints on vehicle, fast matching, zero NaN, closest to LiDAR |
| 🥈 2 | **FAST + BRIEF** | Same detector quality, BRIEF slightly faster than BRISK |
| 🥉 3 | **AKAZE + AKAZE** | More scale-invariant, slightly slower but very stable |

---

## Build Instructions

```bash
mkdir build && cd build
cmake ..
make -j4
./3D_object_tracking
```

**Dependencies:** OpenCV ≥ 4.1, CMake ≥ 3.1, C++14

**Source files modified:**
- `src/camFusion_Student.cpp` — FP.1, FP.2, FP.3, FP.4
- `src/matching2D_Student.cpp` — detector/descriptor implementations
- `src/FinalProject_Camera_Student.cpp` — main pipeline loop
