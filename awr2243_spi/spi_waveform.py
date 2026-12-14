"""AWR2243 waveform: derive a valid, quantized chirp / frame configuration (SPI control path, no Lua).

Derivation from awr2243-artyz7-gui @ 082265e, radar_doa_gui/params.py (derive). Changes: TX modes as chirp-RAM
tables with (tx0, tx1, tx2) enables (tx0, tx1, tx2, tdm, tdm3, ddm), DDM as TX0 + TX2 with per-chirp TX2 phase
codes; DoA and the frame-rate model removed; RX gain code is a field. Units: SI (m, s, Hz, Hz/s).

    B  = c / (2 dR)                       sampled bandwidth
    N  = smallest of SAMPLE_CHOICES with 0.9 N dR >= R_max (complex 1x covers beat 0..Fs; top 10 % is image band)
    Fs = largest 100 ksps step <= 22.5 Msps with max IF <= 20 MHz and slope <= S_max
    S  = B Fs / N, quantized to the mmWaveLink slope LSB
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

C0 = 299_792_458.0

FS_MAX_HZ = 22.5e6              # complex 1x ADC rate limit
FS_MIN_HZ = 2.0e6               # assumption: lowest rate used
FS_STEP_HZ = 100e3
IF_MAX_HZ = 20e6                # IF bandwidth limit (datasheet)
IF_FS_FRACTION = 0.9            # usable fraction of Fs (image band above)
SLOPE_MAX_HZ_PER_S = 100e12     # assumption: conservative ramp-rate limit
SLOPE_LSB_HZ_PER_S = 3.6e9 * 900 / 2**26 * 1e6   # 48.279 kHz/us
TIME_LSB_S = 10e-9
FRAME_TICK_S = 5e-9
MIN_CHIRP_S = 13e-6             # legacy chirp API minimum cycle (DFP user guide 11.2)
MIN_IDLE_S = 2e-6               # assumption
MAX_RAMP_END_S = 500e-6         # assumption
FRAME_BLANK_S = 0.2e-3
FRAME_PERIOD_MAX_S = (2**30 - 1) * FRAME_TICK_S
MAX_LOOPS = 255
STANDARD_BAND_HZ = (76.0e9, 77.0e9)
EXTENDED_BAND_HZ = (76.0e9, 81.0e9)
START_FREQ_HZ = 76.1e9
SAMPLE_CHOICES = (64, 128, 256, 512, 1024)
NUM_RX = 4
BYTES_PER_SAMPLE = 4            # complex 16 bit: I + Q, per RX
LVDS_BYTES_PER_S = 4 * 600e6 / 8   # assumption: 4 lanes x 600 Mbps
# Chirp RAM per TX mode: (tx0, tx1, tx2) enables per entry; the frame loops over the entries.
TX_MODES = {
    "tx0": ((1, 0, 0),),
    "tx1": ((0, 1, 0),),
    "tx2": ((0, 0, 1),),
    "tdm": ((1, 0, 0), (0, 0, 1)),                      # TX0 / TX2 alternating (azimuth virtual array)
    "tdm3": ((1, 0, 0), (0, 1, 0), (0, 0, 1)),          # TX0 / TX1 / TX2
    "ddm": ((1, 0, 1),) * 4,                            # TX0 + TX2 together, TX2 phase steps (TX_PHASE_CODES)
}
# Per-chirp phase codes (5.625 deg units, 0..63) per chirp-RAM entry: (tx0, tx1, tx2). DDM: TX2 0/90/180/270 deg,
# so TX2 appears shifted by a quarter of the Doppler band (one in four chirps per cycle).
TX_PHASE_CODES = {"ddm": ((0, 0, 0), (0, 0, 16), (0, 0, 32), (0, 0, 48))}


@dataclass(frozen=True)
class Request:
    """Inputs. Lengths in m, times in s."""
    range_res_m: float = 0.5
    max_range_m: float = 20.0
    tx_mode: str = "tx0"                # see TX_MODES
    chirps_per_frame: int = 128         # physical chirps
    extended_band: bool = False
    idle_s: float = 5e-6
    adc_start_s: float = 3e-6
    ramp_margin_s: float = 1e-6
    tx_backoff_db: int = 0
    rx_gain_code: int = 94


@dataclass(frozen=True)
class Waveform:
    """Derived, quantized configuration. `issues` is empty when it is valid."""
    request: Request
    bandwidth_hz: float = 0.0
    range_res_m: float = 0.0
    max_range_m: float = 0.0
    num_samples: int = 0
    fs_hz: float = 0.0
    slope_hz_per_s: float = 0.0
    start_freq_hz: float = START_FREQ_HZ
    idle_s: float = 0.0
    adc_start_s: float = 0.0
    ramp_end_s: float = 0.0
    chirp_period_s: float = 0.0
    center_freq_hz: float = 0.0
    wavelength_m: float = 0.0
    ramp_top_hz: float = 0.0
    chirps_in_ram: int = 0
    loops: int = 0
    active_frame_s: float = 0.0
    min_frame_period_s: float = 0.0
    bytes_per_frame: int = 0
    issues: tuple = ()
    warnings: tuple = ()

    @property
    def ok(self) -> bool:
        return not self.issues

    @property
    def range_bin_m(self) -> float:
        """Range per FFT bin without zero padding: c Fs / (2 S N)."""
        return C0 * self.fs_hz / (2 * self.slope_hz_per_s * self.num_samples)

    @property
    def adc_window_s(self) -> float:
        return self.num_samples / self.fs_hz

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "request"}
        d["request"] = self.request.__dict__.copy()
        d["range_bin_m"] = self.range_bin_m
        d["issues"], d["warnings"] = list(self.issues), list(self.warnings)
        return d


def _ceil_to(value: float, step: float) -> float:
    return math.ceil(value / step - 1e-9) * step


def derive(req: Request) -> Waveform:
    issues: list[str] = []
    warns: list[str] = []
    mode = req.tx_mode.lower()
    if mode not in TX_MODES:
        return Waveform(req, issues=(f"Unknown TX mode {req.tx_mode!r} ({', '.join(TX_MODES)})",))
    if req.range_res_m <= 0 or req.max_range_m <= 0:
        return Waveform(req, issues=("Range resolution and maximum range must be positive",))
    if not 0 <= req.tx_backoff_db <= 26:
        issues.append("TX backoff must be 0..26 dB")
    band_lo, band_hi = EXTENDED_BAND_HZ if req.extended_band else STANDARD_BAND_HZ

    b_req = C0 / (2 * req.range_res_m)
    n_needed = req.max_range_m / (IF_FS_FRACTION * req.range_res_m)
    n = next((c for c in SAMPLE_CHOICES if c >= n_needed), None)
    if n is None:
        issues.append(f"R_max/dR needs {math.ceil(n_needed)} ADC samples; at most {SAMPLE_CHOICES[-1]}")
        n = SAMPLE_CHOICES[-1]
    fs_cap = min(FS_MAX_HZ, IF_MAX_HZ * n * req.range_res_m / req.max_range_m, SLOPE_MAX_HZ_PER_S * n / b_req)
    fs = math.floor(fs_cap / FS_STEP_HZ + 1e-9) * FS_STEP_HZ
    if fs < FS_MIN_HZ:
        issues.append(f"Sample rate {fs / 1e6:.2f} Msps below {FS_MIN_HZ / 1e6:.1f} Msps")
        fs = FS_MIN_HZ
    slope = max(1, round(b_req * fs / n / SLOPE_LSB_HZ_PER_S)) * SLOPE_LSB_HZ_PER_S
    if slope > SLOPE_MAX_HZ_PER_S * (1 + 1e-9):
        issues.append(f"Slope {slope / 1e12:.1f} MHz/us above {SLOPE_MAX_HZ_PER_S / 1e12:.0f} MHz/us")
    bandwidth = slope * n / fs
    max_if = 2 * slope * req.max_range_m / C0
    if max_if > min(IF_FS_FRACTION * fs, IF_MAX_HZ) * (1 + 1e-6):
        issues.append(f"Max IF {max_if / 1e6:.2f} MHz above min(0.9 Fs, 20 MHz)")
    max_range = min(IF_FS_FRACTION * fs, IF_MAX_HZ) * C0 / (2 * slope)

    sampling = n / fs
    adc_start = _ceil_to(req.adc_start_s, TIME_LSB_S)
    ramp_end = _ceil_to(adc_start + sampling + req.ramp_margin_s, 0.1e-6)
    idle = _ceil_to(max(req.idle_s, MIN_IDLE_S, MIN_CHIRP_S - ramp_end), TIME_LSB_S)
    if idle > req.idle_s + 1e-12:
        warns.append(f"Idle time raised to {idle * 1e6:.2f} us (13 us minimum chirp cycle)")
    if ramp_end > MAX_RAMP_END_S:
        issues.append(f"Ramp end {ramp_end * 1e6:.1f} us above {MAX_RAMP_END_S * 1e6:.0f} us")
    tc = idle + ramp_end
    ramp_top = START_FREQ_HZ + slope * ramp_end
    if START_FREQ_HZ < band_lo or ramp_top > band_hi + 1e3:
        issues.append(f"Ramp ends at {ramp_top / 1e9:.3f} GHz, above the {band_hi / 1e9:.0f} GHz band edge")
    fc = START_FREQ_HZ + slope * (adc_start + sampling / 2)

    nc = int(req.chirps_per_frame)
    per_loop = len(TX_MODES[mode])
    if nc % per_loop:
        issues.append(f"{mode}: chirps per frame must be a multiple of {per_loop}")
    loops = nc // per_loop
    if not 1 <= loops <= MAX_LOOPS:
        issues.append(f"{mode}: {loops} loops; must be 1..{MAX_LOOPS}")
    bytes_per_chirp = n * NUM_RX * BYTES_PER_SAMPLE
    if bytes_per_chirp / LVDS_BYTES_PER_S > tc:
        issues.append("LVDS cannot transfer one chirp within the chirp cycle")
    active = nc * tc
    min_period = _ceil_to(active + FRAME_BLANK_S, FRAME_TICK_S)
    if min_period > FRAME_PERIOD_MAX_S:
        issues.append("Frame too long for the frame periodicity register")

    return Waveform(
        request=replace(req, tx_mode=mode), bandwidth_hz=bandwidth, range_res_m=C0 / (2 * bandwidth),
        max_range_m=max_range, num_samples=n, fs_hz=fs, slope_hz_per_s=slope, idle_s=idle,
        adc_start_s=adc_start, ramp_end_s=ramp_end, chirp_period_s=tc, center_freq_hz=fc,
        wavelength_m=C0 / fc, ramp_top_hz=ramp_top, chirps_in_ram=per_loop, loops=loops,
        active_frame_s=active, min_frame_period_s=min_period, bytes_per_frame=nc * bytes_per_chirp,
        issues=tuple(issues), warnings=tuple(warns))
