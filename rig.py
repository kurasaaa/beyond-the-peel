"""Hardware layer. Every class has a Real and a Sim implementation so the
whole pipeline runs on a laptop with --sim before it ever touches the rig."""
import json
import random
import time

import config as C

# Ordered log of everything that touched hardware. selftest.py asserts on it.
EVENTS = []


def _log(kind, payload=None):
    EVENTS.append((round(time.monotonic(), 4), kind, payload))


# =====================================================================
# Arduino board: light modes + MQ analog channels
# =====================================================================
class Board:
    """Serial link to rig_control.ino."""

    MODES = {"D": "DARK", "S": "SPECTRAL", "C": "CAMERA"}

    def __init__(self, port=C.PORT, baud=C.BAUD):
        import serial  # imported late so --sim needs no pyserial
        try:
            self.ser = serial.Serial(port, baud, timeout=C.SERIAL_TIMEOUT)
        except serial.SerialException as e:
            raise RuntimeError(
                f"Arduino not found on {port}. Check the USB cable, then run\n"
                f"  ls /dev/ttyACM* /dev/ttyUSB*\n"
                f"and put the result in config.PORT.  ({e})") from None
        time.sleep(C.BOARD_BOOT_S)          # ride out the auto-reset
        self.ser.reset_input_buffer()
        self.mode = None
        self.light("D")

    def _cmd(self, ch):
        self.ser.reset_input_buffer()
        self.ser.write(ch.encode())
        self.ser.flush()
        line = self.ser.readline().decode(errors="ignore").strip()
        if not line:
            raise IOError(f"no reply to '{ch}' -- wrong port, or firmware not running")
        return line

    def light(self, mode, force=False):
        if mode not in self.MODES:
            raise ValueError(f"light mode must be one of {list(self.MODES)}")
        if mode == self.mode and not force:
            return f"OK {self.MODES[mode]}"   # idempotent: skip a 120 ms settle
        reply = self._cmd(mode)
        if reply != f"OK {self.MODES[mode]}":
            raise IOError(f"board refused light mode {mode}: {reply!r}")
        self.mode = mode
        _log("LIGHT", self.MODES[mode])
        return reply

    def read_gas(self):
        reply = self._cmd("G")             # GAS,<mq3>,<mq135>,<mq138>
        if not reply.startswith("GAS,"):
            raise IOError(f"bad gas reply: {reply!r}")
        vals = [int(v) for v in reply.split(",")[1:]]
        if len(vals) != len(C.MQ_NAMES):
            raise IOError(f"expected {len(C.MQ_NAMES)} MQ values, got {reply!r}")
        out = dict(zip(C.MQ_NAMES, vals))
        _log("GAS", out)
        return out

    def status(self):
        return self._cmd("?")

    def close(self):
        try:
            self.light("D", force=True)    # never walk away with a light on
        finally:
            self.ser.close()


class SimBoard(Board):
    def __init__(self, *a, **k):
        self.mode = None
        self.light("D")

    def _cmd(self, ch):
        raise AssertionError("SimBoard must not open a serial port")

    def light(self, mode, force=False):
        if mode not in self.MODES:
            raise ValueError(mode)
        if mode == self.mode and not force:
            return f"OK {self.MODES[mode]}"
        self.mode = mode
        _log("LIGHT", self.MODES[mode])
        time.sleep(0.01)
        return f"OK {self.MODES[mode]}"

    def read_gas(self):
        out = {n: random.randint(180, 620) for n in C.MQ_NAMES}
        _log("GAS", out)
        return out

    def status(self):
        return f"MODE {self.MODES[self.mode]}"

    def close(self):
        self.light("D", force=True)


# =====================================================================
# AS7341 spectral sensor (Pi I2C)
# =====================================================================
class Spectral:
    def __init__(self):
        import board as blinka
        import adafruit_as7341
        try:
            self.s = adafruit_as7341.AS7341(blinka.I2C())
        except (ValueError, OSError) as e:
            raise RuntimeError(
                "Spectral sensor (AS7341) not responding at 0x39.\n"
                "  Run: i2cdetect -y 1\n"
                "  If 39 is missing, reseat SDA/SCL/3V3/GND on the breakout.\n"
                f"  ({type(e).__name__}: {e})") from None
        self.s.gain = getattr(adafruit_as7341.Gain, f"GAIN_{C.AS7341_GAIN}X")
        self.s.atime = C.AS7341_ATIME
        self.s.astep = C.AS7341_ASTEP
        self.s.led = False                 # onboard LED off, we light externally

    def read(self, tag):
        s = self.s
        _ = s.channel_clear                # throwaway: force a fresh integration
        time.sleep(C.AS7341_SETTLE_S)      # must exceed atime/astep integration
        vals = (s.channel_415nm, s.channel_445nm, s.channel_480nm, s.channel_515nm,
                s.channel_555nm, s.channel_590nm, s.channel_630nm, s.channel_680nm,
                s.channel_clear, s.channel_nir)
        out = dict(zip(C.SPEC_CHANNELS, vals))
        _log("SPEC", tag)
        return out


class SimSpectral(Spectral):
    def __init__(self):
        pass

    def read(self, tag):
        base = 40 if tag == "dark" else 9000
        out = {c: base + random.randint(0, 400) for c in C.SPEC_CHANNELS}
        _log("SPEC", tag)
        return out


# =====================================================================
# BME680 environment / gas resistance (Pi I2C)
# =====================================================================
class Env:
    def __init__(self):
        import board as blinka
        import adafruit_bme680
        try:
            self.s = adafruit_bme680.Adafruit_BME680_I2C(blinka.I2C(),
                                                         address=C.BME_ADDR)
        except (ValueError, OSError) as e:
            raise RuntimeError(
                f"BME680 not responding at {hex(C.BME_ADDR)}.\n"
                "  Run: i2cdetect -y 1  (expect 77, sometimes 76)\n"
                f"  ({type(e).__name__}: {e})") from None
        self.s.temperature_offset = C.BME_TEMP_OFFSET

    def read(self, tag, settle_s=0.0):
        s = self.s
        if settle_s:                       # let the gas heater cycle settle
            t0 = time.monotonic()
            while time.monotonic() - t0 < settle_s:
                _ = s.gas
                time.sleep(0.5)
        out = {"temp_c": round(s.temperature, 2),
               "rh": round(s.relative_humidity, 2),
               "pressure_hpa": round(s.pressure, 2),
               "bme_gas_ohm": int(s.gas)}
        _log("ENV", tag)
        return out


class SimEnv(Env):
    def __init__(self):
        pass

    def read(self, tag, settle_s=0.0):
        out = {"temp_c": 29.4, "rh": 71.2, "pressure_hpa": 1008.3,
               "bme_gas_ohm": random.randint(40000, 90000)}
        _log("ENV", tag)
        return out


# =====================================================================
# Camera
# =====================================================================
class Cam:
    def __init__(self):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        cfg = self.cam.create_still_configuration(main={"size": C.CAM_SIZE})
        self.cam.configure(cfg)
        self.cam.start()
        time.sleep(1.0)
        # Lock everything. Auto-exposure across a light change is how you get
        # two samples that are not comparable.
        self.cam.set_controls({
            "AeEnable": False,
            "AwbEnable": False,
            "ExposureTime": C.CAM_EXPOSURE_US,
            "AnalogueGain": C.CAM_ANALOGUE_GAIN,
            "ColourGains": C.CAM_COLOUR_GAINS,
        })
        time.sleep(0.5)
        # Lock focus. Continuous AF in a dark chamber hunts and never settles.
        try:
            self.cam.set_controls({"AfMode": 0, "LensPosition": C.CAM_LENS_POS})
        except Exception as e:
            print(f"[cam] focus lock not applied ({e}) -- fixed-focus module?")
        time.sleep(0.5)

    def capture(self, path):
        self.cam.capture_file(str(path))
        _log("IMAGE", str(path))
        return path

    def close(self):
        try:
            self.cam.stop()
            self.cam.close()
        except Exception:
            pass


class SimCam(Cam):
    def __init__(self):
        pass

    def capture(self, path):
        _log("IMAGE", str(path))
        return None                        # nothing on disk in sim

    def close(self):
        pass


# =====================================================================
# MQ baseline (empty, clean chamber) -- ratios beat raw counts
# =====================================================================
def save_baseline(gas, env):
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    blob = {"ts": time.time(), "gas": gas, "env": env}
    C.BASELINE_PATH.write_text(json.dumps(blob, indent=2))
    return blob


def load_baseline():
    if not C.BASELINE_PATH.exists():
        return None
    return json.loads(C.BASELINE_PATH.read_text())


def make_hw(sim=False, camera=True):
    if sim:
        return SimBoard(), SimSpectral(), SimEnv(), (SimCam() if camera else None)
    board = Board()
    try:
        return board, Spectral(), Env(), (Cam() if camera else None)
    except Exception:
        board.close()                      # don't leave the Arduino port open
        raise