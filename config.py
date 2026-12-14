"""Single source of truth for the rig. Change numbers here, nowhere else."""
from pathlib import Path

# ---------------- serial link to the Arduino ----------------
PORT            = "/dev/ttyACM0"   # confirm with: ls /dev/ttyUSB* /dev/ttyACM*
BAUD            = 115200
BOARD_BOOT_S    = 2.0              # auto-reset on open; wait it out
SERIAL_TIMEOUT  = 3.0

# ---------------- lighting / timing ----------------
# firmware already waits T_LED_SETTLE (120 ms) inside setLightMode()
T_SPEC_SETTLE_S = 0.05             # extra margin before a spectral read
T_CAM_SETTLE_S  = 0.50             # camera pipeline flush after light change
VOC_DWELL_S     = 180              # STILL AN ARBITRARY NUMBER -- run kinetics.py

# ---------------- AS7341 (on the Pi, I2C 0x39) ----------------
AS7341_GAIN     = 64               # verified: 0.2-2.5% repeatability at this gain
AS7341_ATIME    = 100
AS7341_ASTEP    = 999              # (100+1)*(999+1)*2.78us ~= 281 ms
AS7341_SETTLE_S = 0.35             # must exceed the integration time above

# ---------------- BME680 (on the Pi, I2C 0x77) ----------------
BME_ADDR        = 0x77             # 0x76 on some breakouts
BME_TEMP_OFFSET = 0.0              # self-heating correction, degC
BME_SETTLE_S    = 20               # keep reading gas this long before recording

# ---------------- camera ----------------
CAM_SIZE            = (1640, 1232)
CAM_EXPOSURE_US     = 20000        # tune ONCE under the top light, then freeze
CAM_ANALOGUE_GAIN   = 1.5
CAM_COLOUR_GAINS    = (1.8, 1.6)
CAM_LENS_POS        = 3.5          # dioptres (1/metres) ~= 28.6 cm. From focus_sweep.py

# vision ROI as a fraction of the frame: (row0, row1, col0, col1)
ROI = (0.30, 0.80, 0.25, 0.75)

# fruit segmentation thresholds (HSV)
SEG_S_MIN   = 70                   # below this is grey acrylic
SEG_V_MIN   = 40                   # below this is shadow
SEG_V_MAX   = 245                  # above this is specular glare

# ---------------- MQ array ----------------
MQ_NAMES = ("mq3", "mq135", "mq138")
MQ_VREF  = 5.0
MQ_ADC_MAX = 1023

# ---------------- paths ----------------
DATA_DIR      = Path("~/rig_data").expanduser()
IMG_DIR       = DATA_DIR / "images"          # run_sample.py
CSV_PATH      = DATA_DIR / "samples.csv"     # one row per fruit per day
BASELINE_PATH = DATA_DIR / "baseline.json"   # latest empty-chamber reference
IMAGES_CSV    = DATA_DIR / "photos.csv"      # one row per photo, sensor values copied in
BASELINES_CSV = DATA_DIR / "baselines.csv"   # one row per session baseline
SESSIONS_DIR  = DATA_DIR / "sessions"        # photos, one folder per day
STUDY_PATH    = DATA_DIR / "study.json"      # study start date (day 1)

SPEC_CHANNELS = ("f1_415", "f2_445", "f3_480", "f4_515",
                 "f5_555", "f6_590", "f7_630", "f8_680",
                 "clear", "nir")

# ---------------- data collection (collect.py) ----------------
SPEC_REPEATS       = 3        # spectral reads per sample, averaged
SPEC_CV_WARN       = 0.05     # warn if any channel's repeat CV exceeds this
SPEC_BLANK_L1_WARN = 0.06     # warn if the spectrum looks like an empty chamber
PURGE_S            = 60       # lid open between fruits so VOCs don't carry over
WARMUP_MIN         = 20       # MQ heater warm-up before a session

FRUITS = {
    "tomato": [f"T{i:02d}" for i in range(1, 11)],
    "banana": [f"B{i:02d}" for i in range(1, 11)],
}

# Reference colour charts. (stage, what it looks like, class label)
STAGES = {
    "banana": [
        (1, "All green", "green"),
        (2, "Green with a trace of yellow", "green"),
        (3, "More green than yellow", "green"),
        (4, "More yellow than green", "ripe"),
        (5, "Yellow with green tips", "ripe"),
        (6, "All yellow", "ripe"),
        (7, "Yellow with brown flecks", "overripe"),
        (8, "Mostly brown, soft (beyond chart)", "overripe"),
    ],
    "tomato": [
        (1, "Green", "unripe"),
        (2, "Breaker (first blush of colour)", "unripe"),
        (3, "Turning (10-30% coloured)", "unripe"),
        (4, "Pink (30-60% red)", "ripe"),
        (5, "Light red (60-90% red)", "ripe"),
        (6, "Red (over 90% red)", "ripe"),
        (7, "Overripe (soft, wrinkled or spotted)", "old"),
    ],
}

# Camera positions. Position 1 is the registered one: the spectral and gas
# readings are taken there ONCE. Positions 2-5 are extra photos only, and each
# photo row reuses the position-1 sensor readings.
POSITIONS = {
    "tomato": [
        "Stem UP, fruit centred over the hole",
        "Stem up, turned 90 degrees clockwise",
        "Stem up, turned 180 degrees",
        "Lying on its side, stem pointing LEFT",
        "Stem DOWN (upside down)",
    ],
    "banana": [
        "On its side, MIDDLE of the banana over the hole, stem pointing LEFT",
        "Rolled over to the other side, stem still LEFT",
        "Turned end-for-end, stem pointing RIGHT",
        "Rolled over again, stem still RIGHT",
        "Middle over the hole, stem pointing to the BACK wall",
    ],
}

# Fruits held out for testing. Every row of these fruits is marked split=test,
# so the same fruit can never appear in both training and test data.
TEST_FRUITS = {"T09", "T10", "B09", "B10"}