# ML Car Collision Prediction

Predicts, from dashcam video, how likely a collision or near-collision is in the next two seconds. It works frame
by frame, can run live, and gives every tracked road user its own risk score.

Under the hood it uses classical computer vision (YOLOv8 detection, ByteTrack tracking, Farneback optical flow),
29 hand-designed features that only look at the past, and a gradient-boosted tree model. The same code runs
offline for training and live in a streaming demo. It is trained and evaluated on the
[Nexar Dashcam Collision Prediction](https://www.kaggle.com/competitions/nexar-collision-prediction) dataset.

## At a glance

| | |
|---|---|
| **Accuracy** | cross-validated mAP **0.787** (90% CI 0.761–0.810), 1.9× the random baseline |
| **ROC-AUC** | 0.863 / 0.848 / 0.806 at 0.5 / 1.0 / 1.5 s before impact |
| **Early warning** | 88% of crashes warned within the 2 s before impact, a median 1.5 s ahead (threshold 0.5) |
| **False alarms** | at that threshold, 16.5% of normal-driving moments raise an alert |
| **Live speed** | about 30 fps with display (36 fps without) on a laptop's Intel Arc integrated GPU |
| **Live = offline** | the streaming demo reproduces the offline pipeline exactly (max difference 0 over 332 scoring steps) |
| **Scale** | 2,840 videos processed, 4.36 M tracked detections, 0 failures |

> All metrics come from 5-fold cross-validation on the labelled training set, and no clip is ever in both the
> training and the validation fold. The test labels are not public, and nothing was submitted to the Kaggle
> leaderboard.

## Contents

1. [How it works](#how-it-works)
2. [Signals and features](#signals-and-features)
3. [Labels and model](#labels-and-model)
4. [How it is evaluated](#how-it-is-evaluated)
5. [Results](#results)
6. [Limitations and known flaws](#limitations-and-known-flaws)
7. [Getting started](#getting-started)
8. [Repository layout](#repository-layout)

---

## How it works

![Pipeline](assets/pipeline.png)

1. **Cut the clips** (`preprocessing.py`). Each ~40 s training video is cut to one 10 s clip, and its event and
   alert times are shifted to match. In a crash clip, the annotated alert sits 3–4 s into the clip.
2. **Detect, track and measure motion** (`signals.py`, `extract.py`, `build_cache.py`). Every frame goes through:
   - **YOLOv8s**, exported to OpenVINO FP16 at 480×960, looking for road users (person, bicycle, car,
     motorcycle, bus, truck) at confidence 0.1
   - **ByteTrack** with custom thresholds: a new track needs confidence 0.3, but weaker boxes can keep an
     existing track alive
   - **Farneback optical flow** at 320 px width, placed on a fixed 30 Hz time grid so that 24–31 fps videos are
     comparable

   A blurred strip at the bottom of each frame is masked out first. Only raw measurements are saved: two tables
   per clip (`boxes` and `frames`) plus metadata. Saving is atomic, so a crash never leaves a half-written clip,
   and the job can be paused, resumed and stopped.
3. **Compute features** (`features.py`). At each decision time *t*, 29 features are computed from the last
   second only, (*t* − 1 s, *t*]. Each moment gets one **scene row** and one **road-user row** for every road
   user seen in the last 0.2 s. Features are computed from the saved tables, so changing a feature never means
   re-running detection.
4. **Build the tables** (`dataset.py`). A training table samples each clip every 0.5 s. An evaluation table
   samples the official decision times: 0.5, 1.0 and 1.5 s before the event.
5. **Train** (`train.py`). A gradient-boosted tree model is trained with 5-fold cross-validation grouped by clip.
   This produces out-of-fold predictions, feature importances and a final model trained on all clips.
6. **Evaluate** (`evaluate.py`). Nexar-style mAP with bootstrap confidence intervals, baselines and diagnostics.
7. **Predict and demo.** `predict.py` scores each test clip at its last frame. `demo.py` streams any video
   through the *same* signal, flow-grid and feature functions, one frame at a time with no look-ahead. It draws
   risk-coloured boxes with per-vehicle probabilities, a risk bar, an alert banner and a risk timeline.

---

## Signals and features

The model never sees pixels. It sees measurements taken from the tracked boxes and the optical flow.

### Raw signals saved for every clip

| Table | One row per | What it holds |
|---|---|---|
| `boxes` | tracked road user per frame | box position (`x1, y1, x2, y2`), `track_id`, object class; optical flow **inside the box** (mean, median, std, max); the **best overlapping partner** (highest IoU among similar-size boxes, width ratio ≥ 0.2) and that IoU |
| `frames` | 30 Hz time step | optical flow over the **whole frame** (mean, median, std, max); number of tracked road users; average sideways and vertical flow (camera turning and pitching); flow **divergence** (the image expanding as the car moves forward) |

### What the features capture

| Group | Idea |
|---|---|
| **Box growth** (S1) | a box getting wider means the object is getting closer (roughly the inverse of time-to-contact); box size and how low it sits show how close it is |
| **Overlap** (S2) | how much a road user overlaps its closest similar-size neighbour, and whether that is increasing |
| **Sideways motion** (S3) | horizontal position, speed and range of movement (swerving, crossing) |
| **Scene motion** (S4) | how much the whole picture moves (sudden motion, braking, impacts) |
| **Ego-path** (group A) | objects inside the recording car's own path: a trapezoid around the centre of the frame that widens toward the bottom |
| **Object class** | vulnerable road users (person, bicycle, motorcycle) and large vehicles (bus, truck) |
| **Ego-motion** | the camera turning, pitching and moving forward, measured from the flow direction and divergence |

<details>
<summary><b>All 29 features</b> (13 scene features + 16 road-user features)</summary>

**Scene features** (13). One value per moment, shared by every row of that moment. Window = last 1 s.

| Feature | Group | Definition |
|---|---|---|
| `flow_med_mean`, `flow_med_max`, `flow_med_slope` | scene motion | mean, max and slope of the whole-frame median flow |
| `flow_peak` | scene motion | max of the whole-frame max flow |
| `n_tracks_mean` | scene | mean number of tracked road users |
| `path_looming_max` | ego-path | max of `path_looming` over the road users currently tracked |
| `path_area_max` | ego-path | how much of the frame the biggest in-path object fills (corridor overlap × box area fraction) |
| `path_area_growth` | ego-path | how fast that object grows (slope of log area) |
| `lost_close_n` | ego-path | close tracks that vanished in the window (for example, under the bonnet) |
| `ego_dx_mean`, `ego_dy_mean` | ego-motion | mean sideways / vertical flow (camera turning / pitching) |
| `flow_div_mean`, `flow_div_slope` | ego-motion | mean and slope of flow divergence (moving forward / slowing down) |

**Road-user features** (16). One set per tracked road user; empty on the scene row.

| Feature | Group | Definition |
|---|---|---|
| `width_growth` | box growth | slope of ln(box width) |
| `width_frac`, `bottom_frac` | box growth | box width / frame width; bottom edge / frame height |
| `center_x_frac`, `lateral_speed`, `lateral_range` | sideways motion | horizontal centre, its slope and its range |
| `iou_max`, `iou_trend` | overlap | max and slope of the best-partner IoU |
| `partner_growth` | box growth + overlap | width growth of the overlapping partner |
| `in_path` | ego-path | how much of the box lies in the car's path (0–1) |
| `path_looming` | ego-path | `in_path × width_growth` |
| `bottom_speed` | ego-path | how fast the bottom edge moves down the image (closing in) |
| `cut_in` | ego-path | sideways motion toward the centre of the frame, scaled by closeness |
| `rel_flow` | ego-path | flow inside the box minus the scene flow |
| `is_vru`, `is_large` | class | the box is mostly a vulnerable road user / a bus or truck |

</details>

---

## Labels and model

- **Labels.** Nexar labels each video, not each moment: a crash video has an event time and an alert time. A
  moment in a crash clip counts as positive if it is at or after the alert and within 2 s before the event.
  Moments after the event are dropped. Every row of a moment shares that moment's label. (In the code, this rule
  is called `alert`, or L1.)
- **Sample weights.** Each moment weighs 1 in total, so busy scenes with many vehicles don't dominate training.
- **Model.** scikit-learn `HistGradientBoostingClassifier`: 300 iterations, learning rate 0.05, depth 4, L2 1.0
  and balanced class weights. It handles missing values natively. No hyper-parameter tuning was done.
- **Validation.** `StratifiedGroupKFold(5)`: folds are split by clip and keep the crash/normal mix even.
- **Video risk.** The risk of the whole video at a moment is the highest probability among the scene row and all
  road-user rows at that moment.

Data: 1,496 training clips (746 crash, 750 normal), 139,545 training rows (18,482 moments) and 3,895 evaluation
decisions.

---

## How it is evaluated

| Metric | What it means |
|---|---|
| **AP at 0.5 / 1.0 / 1.5 s** | average precision of the risk score at 0.5, 1.0 and 1.5 s before the event. Crash clips are scored at those times; normal clips at matching times |
| **mAP** | the mean of the three APs, the official Nexar metric |
| **ROC-AUC** | the chance that a random crash decision scores higher than a random normal one |
| **90% CI** | clip bootstrap: clips are resampled with replacement, and all decisions from one clip move together |
| **Calibration** | Brier score and expected calibration error (ECE): do the scores behave like probabilities? |
| **Operating points** | precision, recall and specificity at fixed thresholds |
| **Alert trade-off** | on the 0.5 s training grid: the share of crashes warned within 2 s before impact vs the share of normal-driving moments that raise an alert |
| **Diagnostics** | per-feature AUC (D1); a position-leak check (D3: can the decision time alone predict the label?); permutation importance; day vs night; ablations |

---

## Results

### Headline

| Lead time | Crash / normal clips | AP [90% CI] | ROC-AUC | Recall at 90% precision |
|---|---|---|---|---|
| 0.5 s | 746 / 750 | **0.874** [0.858–0.890] | 0.863 | 52% |
| 1.0 s | 552 / 750 | **0.814** [0.787–0.838] | 0.848 | 31% |
| 1.5 s | 347 / 750 | **0.673** [0.632–0.712] | 0.806 | 9% |
| **mAP** | | **0.787** [0.761–0.810] | 0.846 (pooled) | |

There are fewer crash clips at the longer lead times because Nexar only cuts a clip at 1.0 or 1.5 s if the alert
came earlier than that. Across folds, mAP ranges from 0.751 to 0.836. Two other fold seeds give 0.778 and 0.777,
so expect about **0.78–0.79** on a different split.

![Precision-recall and ROC curves](assets/pr_roc.png)

### Baselines

| Method | mAP |
|---|---|
| Random (positive share) | 0.413 |
| Max box-width growth only (rule-like) | 0.481 |
| Best single feature (`path_area_max`) | 0.603 |
| Same model on the original 14-feature set | 0.713 |
| Same model, scene row only | 0.771 |
| **Full model (all rows, 29 features)** | **0.787** |

### Risk rises before a crash

In crash clips, the median out-of-fold risk stays roughly flat at 0.36–0.42 from 6 s to 2 s before impact, above
the normal-driving median of 0.23. In the final half-second it climbs steeply to 0.76.

![Risk vs time before the collision](assets/risk_tte.png)

### What drives the model

Ablations, each re-run on all 1,496 clips:

![Ablations](assets/ablations.png)

- **The ego-path features are the core.** Removing them costs 0.072 mAP, the same as going back to the original
  feature set.
- The ego-motion and class features add 0.015. The label rule and the sample weights add 0.006 and 0.013.
- The IoU / partner features add nothing measurable (−0.001 when removed).
- Top features by permutation importance: `path_area_max`, `path_area_growth`, `flow_div_mean`, `bottom_frac`,
  `lost_close_n`, `ego_dy_mean`.

### Robustness

| Check | Result |
|---|---|
| Day vs night (first-frame brightness) | 0.799 (1,076 clips) vs 0.753 (420 clips) |
| Calibration of decision scores | ECE 0.020, Brier 0.156 |
| Position leak (decision time alone) | AUC 0.52, so no leak; no score drift with time in normal clips (Spearman +0.02) |
| Test set (1,344 unlabelled clips) | mean score 0.50, 49% above 0.5, consistent with a roughly balanced test set |

### Choosing an alert threshold

![Alert threshold trade-off](assets/tradeoff.png)

| Threshold | Crashes warned ≤ 2 s before impact | Median warning time | Normal-driving moments alerting | Normal clips with any alert |
|---|---|---|---|---|
| 0.5 (current) | 88% | 1.5 s | 16.5% | 59% |
| 0.7 | 71% | 1.1 s | 6.1% | 35% |
| 0.8 | 59% | 0.9 s | 3.1% | 25% |

### Speed and testing

- **Live demo:** 36 fps without display, about 30 fps with drawing and saving (1280×720, Intel Arc integrated
  GPU). Decoding, flow and video encoding run in background threads. The OpenVINO export runs 11× faster than
  PyTorch on the CPU.
- **Batch:** about 7 s to extract a 10 s clip; 1,344 test clips scored in 52 s.
- **Tests:** 7 acceptance suites (72 synthetic tests plus checks on real data) and a 54-check data audit (47 pass,
  7 warnings, 0 failures), all passing. `check_results.py --audit` runs everything in about 33 minutes.

---

## Limitations and known flaws

**Accuracy**

- **Too many false alarms at the current threshold.** At 0.5, 16.5% of normal-driving moments raise an alert,
  and 59% of normal clips alert at least once. The model ranks moments well, but the threshold hasn't been tuned
  yet; see the trade-off table above.
- **Early warnings are much weaker.** At 1.5 s before impact, AP falls to 0.673 and only 9% of crashes can be
  caught at 90% precision. That early, many scenes still look like normal driving.
- **Night performance drops.** At night the detector finds about half as many vehicles per frame (3.1 vs 6.3),
  and mAP falls from 0.799 to 0.753.
- **Short test clips score lower.** The 162 test clips under 9.5 s average 0.39 vs 0.51. Less tracking history
  may bias them; this hasn't been investigated.

**Data and labels**

- **No per-vehicle ground truth.** Nexar labels whole videos, so every road user in a pre-crash window is
  labelled positive. A vehicle's score means "this situation looks dangerous", not "this vehicle will crash".
  Only video-level accuracy can be measured.
- **Metrics come from cross-validation only.** There is no labelled test set and no leaderboard submission. The
  reported 0.787 sits at the top of the split-to-split range (0.777–0.787).
- **Training-clip placement.** Crash clips always put the alert 3–4 s in, while normal clips are cut at random.
  The label could leak through position. Matched evaluation times control for this and the D3 check found no
  leak (AUC 0.52), but it remains a property of the training data.

**Design**

- **Max-pooling is fragile.** One noisy row can raise the whole clip's risk.
- **Short memory.** Features only see the last second. There is no sequence model and no longer-term context.
- **Camera assumptions.** The ego-path corridor assumes a level, centred dashcam with the horizon near 45% of
  the frame height. Tracker ID switches reset a vehicle's history.
- **Probabilities aren't formally calibrated.** Decision scores are well calibrated on the evaluation mix, but
  the model uses balanced class weights, so per-row probabilities aren't true frequencies.
- **Dead-weight features.** The three IoU / partner features contribute nothing measurable.

**Practical**

- **One dataset, one machine.** Only trained and tested on Nexar footage. Real-time speed was measured only on
  an Intel Arc integrated GPU, and the project runs locally (no deployment).
- **Setup friction.** The detector is a fixed-shape OpenVINO export tuned for Intel hardware. Other hardware
  needs `DEVICE = "intel:cpu"` (slower) or a different export, plus re-extraction.

---

## Getting started

**Requirements:** Python 3.14 (tested), `ffmpeg` on the PATH (for cutting the clips), and an Intel CPU or GPU
for OpenVINO.

```bash
pip install ultralytics openvino opencv-python scikit-learn pandas numpy pyarrow joblib lap
```

Tested versions: ultralytics 8.4, openvino 2026.4, opencv-python 5.0, scikit-learn 1.9, pandas 3.0, numpy 2.5,
pyarrow 26.

### Setup

1. Download the Nexar dataset and place it as `Training/train/*.mp4` + `Training/train.csv` and
   `Testing/test/*.mp4` + `Testing/test.csv`.
2. Set `DEVICE` in `config.py` to `"intel:gpu"` or `"intel:cpu"`. Paths are found from the project folder
   automatically.
3. Export the detector:
   ```bash
   python -c "from ultralytics import YOLO; YOLO('yolov8s.pt').export(format='openvino', imgsz=(480, 960), half=True)"
   ```

### Run

The trained model isn't included in the repository, so run the steps in order before using the demo.

```bash
python preprocessing.py          # once: cut the 10 s training clips (Train_preprocess/)
python build_cache.py train      # detection + tracking + flow (~7 s per clip); pause | resume | stop | status
python build_cache.py test
python dataset.py                # training and evaluation tables
python train.py                  # 5-fold CV, out-of-fold predictions, final model
python evaluate.py               # metrics -> outputs/metrics.json
python predict.py                # test clips -> outputs/submission.csv
python demo.py path/to/video.mp4 [--save out.mp4] [--no-display]
python check_results.py          # run every test suite + print the stored results
```

---

## Repository layout

| Path | Purpose |
|---|---|
| `config.py` | all constants (paths, detector, flow, labels, model, demo) |
| `store.py` | all file paths and I/O; strict schema checks; atomic writes |
| `signals.py` | per-frame building blocks shared by batch extraction and the demo |
| `extract.py`, `build_cache.py` | raw extraction of one clip / batch driver with pause, resume and stop |
| `features.py` | the 29 features |
| `dataset.py` | training and evaluation tables, labels, consistency checks |
| `train.py`, `evaluate.py` | cross-validation and final model / metrics and diagnostics |
| `predict.py` | test-set scoring |
| `demo.py` | live streaming demo |
| `preprocessing.py` | standalone clip cutter (run once) |
| `inspect_raw.py`, `audit.py`, `check_results.py` | developer tools: visual check of saved values, data audit, health check |
| `test_M1.py` … `test_m8.py`, `snapshots_rev2/` | acceptance tests per milestone, and the extraction baseline they compare against |
| `bytetrack_motion.yaml` | tracker thresholds |
| `assets/` | figures used in this README |

Code comments refer to section numbers of an internal design specification (`ARCHITECTURE.md`), which is not
included in this repository.

## License

MIT, see [LICENSE](LICENSE).
