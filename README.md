# Beyond the Peel: Multimodal Sensor Fusion for Non-Destructive Ripeness Assessment

A sensing chamber that estimates the ripeness of tomatoes and bananas without cutting them,
by combining three modalities: **spectral** (AS7341), **gas / VOC** (MQ-3, MQ-135, MQ-138 and BME680)
and **vision** (NoIR camera). The code in this repository drives the rig, logs the data and
prepares it for a four-way ablation (spectral / gas / vision / fusion).

## Project Overview

- A Raspberry Pi reads the AS7341 and BME680 over I2C, controls the camera and stores all data.
- An Arduino Uno switches the two LED lighting modes and reads the three MQ sensors.
- Each fruit is measured once per session: one spectral read (3 repeats averaged), one gas read after a
  closed-lid dwell, and five photos at five fixed positions.
- Research question: does combining all three modalities classify ripeness better than any one alone?
- Status: **one pilot session** (26 Sept 2026, 20 fruits) has been collected. No classifier has been
  trained on real data (see Testing and Validation).

## Engineering Background

Ripeness is normally judged by eye. Each sensor covers a different physical effect:

- Pigment change (chlorophyll to carotenoid/lycopene) shifts the share of light in narrow bands: AS7341, camera.
- Surface browning and flecks are spatial effects that a whole-sample spectral average dilutes: camera.
- Late ripening/fermentation releases volatiles: MQ and BME680 gas sensors.

Known limits of the instrument, as documented in the project files:

- The spectral channel measures occlusion/transmission through a ~1 inch (25 mm) aperture, not true diffuse
  reflectance. An empty chamber reads higher than one with fruit.
- MQ sensors cannot detect ethylene at the ~0.02 ppm expected in the chamber; they respond to fermentation
  volatiles that appear late.

## Components and Hardware

Circuit diagram: [`circuit_image.png`](circuit_image.png) (drawn in Cirkit Designer). Workflow: [`Prototype_Working_Flow.png`](Prototype_Working_Flow.png).

| Part | Purpose | Specs found in files |
|---|---|---|
| Raspberry Pi 4 Model B | Reads I2C sensors, camera, data storage, web UI | Diagram label; serial port `/dev/ttyACM0` |
| Arduino Uno | LED switching, MQ analog reads | 115200 baud, 10-bit ADC, 5 V reference |
| AS7341 spectral sensor | 8 visible bands + clear + NIR | I2C 0x39; gain 64x; ATIME 100; ASTEP 999 (~281 ms integration) |
| BME680 | Temperature, humidity, pressure, gas resistance | I2C 0x77 (0x76 on some boards) |
| MQ-3, MQ-135, MQ-138 | Broad VOC response | Analog, read 16x averaged |
| NoIR camera module | Photos of the fruit | 1640x1232 stills; locked exposure 20 ms, analogue gain 1.5, colour gains (1.8, 1.6), lens position 3.5 dioptres |
| 2 x white LED strip + 2 x relay module | Bottom light (spectral), top light (camera) | 12 V supply per diagram |
| Breadboard, 12 V power source | Wiring / LED power | Per diagram |
| Chamber | Closed test enclosure | ~10.6 L (from the project paper); acrylic floor with an aperture over the spectral sensor |

Why parts were chosen: _Not documented in the project files_ beyond the sensing purpose above.

## Software and Technologies

- Python 3 on the Pi: `pyserial`, `adafruit-circuitpython-as7341`, `adafruit-circuitpython-bme680`, `picamera2`,
  `opencv-python`, `numpy`, `flask` (web collector), `pandas` (analysis).
- Arduino C++ firmware: [`rig_control/rig_control.ino`](rig_control/rig_control.ino).
- Simulation (scikit-learn, scipy, matplotlib): [`simulation/`](simulation/).
- Every hardware class in `rig.py` has a simulated twin, so the pipeline runs on a laptop with `--sim`.

## System Architecture

```mermaid
flowchart LR
  subgraph Pi[Raspberry Pi]
    C[collect.py / web_collect.py] --> R[rig.py]
    R --> AS[AS7341 I2C 0x39]
    R --> BME[BME680 I2C 0x77]
    R --> CAM[NoIR camera]
    C --> F[run_sample.py features]
    F --> CSV[(samples.csv, photos.csv, baselines.csv)]
  end
  R <-- USB serial 115200 --> A[Arduino Uno rig_control.ino]
  A --> L1[Top LED relay]
  A --> L2[Bottom LED relay]
  A --> MQ[MQ-3 / MQ-135 / MQ-138]
  CSV --> AN[analyse.py]
```

## Working Principle

One sample, as implemented in `run_sample.py` and the guided `collect.py`:

1. Both lights off (DARK): read the pre-dwell environment and a spectral dark frame.
2. Bottom LED on (SPECTRAL): spectral read (`collect.py` repeats this `SPEC_REPEATS = 3` times and averages).
3. Top LED on (CAMERA): capture a photo (collect.py takes 5 photos at 5 positions; sensors are read at position 1 only).
4. Lights off, lid closed: gas dwell (`VOC_DWELL_S = 180`; the file comments that this value is still arbitrary), then read MQ and BME680.
5. Compute features and append a row to `samples.csv`. Between fruits the lid is opened for `PURGE_S = 60`.
6. Before a session, MQ heaters warm up for `WARMUP_MIN = 20` min and an empty-chamber baseline is stored.

## Circuit Connections and Pin Configuration

Arduino (from `rig_control.ino`):

| Signal | Arduino pin | Notes |
|---|---|---|
| Top LED (camera light) | D5 | active high |
| Bottom LED (spectral light) | D6 | active high |
| MQ-3 | A0 | |
| MQ-135 | A3 | |
| MQ-138 | A2 | |

Raspberry Pi: AS7341 and BME680 on the I2C bus (addresses above); NoIR camera on the CSI connector; Arduino
over USB (`/dev/ttyACM0`, set in `config.py`). Exact Pi GPIO pins and relay-to-pin mapping beyond the table
are _not documented in text_; see the diagram.

Serial protocol (single characters): `D` dark, `S` spectral light, `C` camera light, `G` gas
(replies `GAS,<mq3>,<mq135>,<mq138>`), `?` mode. Board replies `RDY` on boot.

## Control Logic and Algorithms

**Firmware.** Three-state light mode (DARK, SPECTRAL, CAMERA). Switching turns both LEDs off, waits 5 ms, enables
the requested LED and waits 120 ms. If no command arrives for 10 minutes while a light is on, the board returns to DARK.
Each MQ channel is read once as a throwaway, then 16 samples are averaged.

**Spectral features** (`run_sample.py`): dark-corrected value per channel, then each of the 8 channels as its share of the total:

```python
v = max(lit[ch] - dark[ch], 0)
out[f"spec_{ch}_n"] = round(corr[ch] / total, 6)   # total = sum of the 8 corrected channels
```
A reading is flagged saturated at >= 65000 counts. `collect.py` warns if repeat CV exceeds 5% (`SPEC_CV_WARN`) or
the spectrum looks like an empty chamber (L1 < 0.06, `SPEC_BLANK_L1_WARN`).

**Gas features:** `*_ratio = reading / empty-chamber baseline` for MQ-3/135/138 and the BME680 gas resistance;
volts = `adc * 5.0 / 1023`.

**Vision features:** crop to ROI (rows 30-80 %, cols 25-75 %), HSV mask `S > 70`, `40 < V < 245`, morphological
open (7x7) and close (15x15), keep the largest blob; segmentation counts as OK if the mask fraction is between 5 % and 90 %.
Mean and std of LAB and HSV channels, plus the fraction of dark pixels (L < 60) are computed over the fruit mask.

**Labels:** colour-chart stage (`config.STAGES`) mapped to classes: tomato unripe (1-3) / ripe (4-6) / old (7);
banana green (1-3) / ripe (4-6) / overripe (7-8).

**Planned evaluation** (`analyse.py` prepares the data; the ablation script is not in the repository): per produce, same
classifier (logistic regression or small random forest) on spectral, gas, vision and all features, with leave-one-fruit-out CV,
majority-class baseline and a paired test across folds. Held-out test fruits in the collector: T09, T10, B09, B10.

## Installation and Setup

On the Pi (rig attached):

```bash
pip install pyserial adafruit-circuitpython-as7341 adafruit-circuitpython-bme680 opencv-python numpy flask pandas
# picamera2 is normally installed via apt on Raspberry Pi OS
```
Flash `rig_control/rig_control.ino` to the Arduino Uno, then check `config.PORT`.

```bash
python3 collect.py --check      # quick sensor check, saves nothing
python3 collect.py              # guided real session (data in ~/rig_data)
python3 collect.py --sim        # practice without hardware
python3 web_collect.py          # tap-button web UI on port 5000 (--sim: port 5001)
python3 camtest.py --roi        # camera only, writes /tmp/cam_test.jpg
python3 spec_test.py            # spectral repeatability check (--blank, -n, --gain options)
python3 analyse.py              # dataset summary and sanity checks on train/samples.csv
```
`run_sample.py` runs one sample without the guided flow. The ~65 MB photo folder `train/sessions/` is not in the
repository; it is created by the collector.

## Testing and Validation

**Measured (real, 26 Sept 2026 pilot, 20 fruits: 10 tomatoes, 10 bananas; CSVs in `train/`):**

- Class counts: tomato 5 unripe / 5 ripe / 0 old; banana 2 green / 3 ripe / 5 overripe.
- Spectral repeat CV: 0.31 % to 0.75 % (max channel); 0 saturated readings; spectrum differs from empty chamber (L1 0.104 to 0.241).
- Segmentation succeeded on all 100 photos (`vis_ok_count` equals `n_photos` in every row).
- Two empty-chamber baselines were recorded (`train/baselines.csv`).
- The project write-up reports that, after controlling for measurement order, tomato camera A value (partial rho +0.68) and the banana
  630 nm share (+0.62) retained a relationship with ripeness, and that no gas feature survived (gas drift tracked session time). These
  figures come from the project's Word report, not from a script in this repository.
- **No classifier was trained on real data.** Ripeness was confounded with measurement order (rho about 0.85) and tomatoes had no "old" class.
  The fusion-versus-single-modality question is therefore **unanswered** by real data.
- Instrument issues logged in `train/errors.log` (not committed): the Arduino was not found on `/dev/ttyACM0` during one early attempt.

**Simulated (NOT measured):** `simulation/simulate.py` generates 100 synthetic rows per produce seeded from the pilot, runs the four-way
ablation and writes `simulation/out/` (`results.json`, `simulated_*.csv`, figures, `run_log.txt`). The gas curve in this generator is an
explicit assumption. Its numbers (for example Fusion 0.92 tomato / 0.97 banana leave-one-fruit-out accuracy) are illustrative only and are
**not experimental results**. The "_SIMULATED" Word documents that use them are not committed.

Other: `spec_test.py` is a hardware test (repeatability); no automated unit tests exist.

## Limitations and Future Improvements

- Single session, one measurement per fruit; no longitudinal data or shelf-life regression.
- No tomato in the "old" class; only 2 green bananas.
- Ripeness is confounded with measurement order; gas references absorbed chamber drift.
- Spectral channel depends on how the sample covers the aperture.
- Planned (from the project report): randomise measurement order, take several empty-chamber references per session,
  fit a fixed-aperture collar, and collect daily over the ripening period. Ablation script and `results.md`: not yet written.
- The 180 s dwell time is not yet validated (`config.py`: "run kinetics.py"; that script is not present).
- Date discrepancy: data files and `config` give 26 Sept 2026; one report draft says 28 Sept.

## Repository Structure

```
analyse.py  camtest.py  collect.py  config.py  rig.py  run_sample.py  spec_test.py  web_collect.py
rig_control/rig_control.ino          Arduino firmware
circuit_image.png                    wiring diagram
Prototype_Working_Flow.png           workflow diagram
Table2_Ripeness_Stage_Chart.jpg      ripeness stage chart
train/                               real pilot data (samples.csv, photos.csv, baselines.csv, baseline.json, study.json, sensor_check.jpg)
simulation/                          SIMULATED ablation (simulate.py, build_paper.py, out/)
```
