"""AWR2243BOOST + DCA1000EVM without mmWave Studio: mmWaveLink over the BOOST's FTDI SPI, ADC data over UDP.

Control: `fpga_udp`, a pybind11 build of TI's mmWaveLink SingleChip NonOS example + FTDI port layer from
tig-elec/mmwave-udp-capture @ a155a8b (GPL-3.0, not included here; build it with the patches in README.md):
  - the firmware patch (TI DFP 02.02.05.00 meta image) is downloaded to RAM on every init (file type 0),
    never to the serial flash;
  - AWR2243_init(config, downloadFw), AWR2243_setPerChirpPhase(codes), setFrameCfg, sensorStart / Stop, poweroff.
Nothing here writes the AWR2243 serial flash or the DCA1000 EEPROM.

Board: SOP jumpers = functional mode 001 (SOP2 open, SOP1 open, SOP0 closed), read at power-up; mmWave Studio
closed (it holds the FTDI device). The C library writes its logs (trace.txt, ...) to the working directory:
init runs inside `work_dir`.
"""
from __future__ import annotations

import contextlib
import logging
import os
import time
from pathlib import Path

import numpy as np

from spi_dca1000 import CMD_RECORD_START, CMD_RECORD_STOP, CMD_SYSTEM_CONNECT, Dca1000, FrameAssembler, parse_data_packet
from spi_config import needs_phase_shifter, render
from spi_waveform import NUM_RX, TX_MODES, TX_PHASE_CODES, Waveform

log = logging.getLogger(__name__)
ADC_FULL_SCALE = 32767
WORK_DIR = Path(__file__).with_name("_work")


@contextlib.contextmanager
def _cwd(path: Path):
    old = os.getcwd()
    path.mkdir(parents=True, exist_ok=True)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def parse_complex_1x(raw, chirps: int, samples: int, rx: int = NUM_RX) -> np.ndarray:
    """DCA1000 complex 1x frame: chirp > sample > [I rx0..3, Q rx0..3], int16 LE -> complex64 [chirp, rx, sample]."""
    a = np.frombuffer(raw, dtype="<i2")
    if a.size != chirps * samples * 2 * rx:
        raise ValueError(f"frame has {a.size} int16 values, expected {chirps * samples * 2 * rx}")
    a = a.reshape(chirps, samples, 2 * rx).astype(np.float32)
    return np.ascontiguousarray((a[..., :rx] + 1j * a[..., rx:]).transpose(0, 2, 1)).astype(np.complex64)


class SpiRadar:
    def __init__(self, host_ip: str = "192.168.33.30", dca_ip: str = "192.168.33.180",
                 packet_delay_us: float = 25.0, work_dir: Path = WORK_DIR, progress=print):
        self.host_ip, self.dca_ip, self.packet_delay_us = host_ip, dca_ip, packet_delay_us
        self.work_dir = Path(work_dir)
        self.config_path = self.work_dir / "mmwaveconfig.txt"
        self.progress = progress
        self.fw = None
        self.dca: Dca1000 | None = None
        self.wf: Waveform | None = None
        self.period: float | None = None
        self.assembler: FrameAssembler | None = None
        self.powered = self.sensor_on = self._running = False
        self.remaining: int | None = None
        self.finished = True

    def _lib(self):
        if self.fw is None:
            try:
                import fpga_udp
            except ImportError as e:
                raise RuntimeError("fpga_udp is not installed in this Python: build the patched copy (README.md)") from e
            self.fw = fpga_udp
        return self.fw

    # -- control ---------------------------------------------------------------------------------
    def configure(self, wf: Waveform, frame_period_s: float):
        """Power on, firmware to RAM, profile / chirps / frame; then DCA1000 connect and capture config."""
        if not wf.ok:
            raise ValueError("invalid waveform: " + "; ".join(wf.issues))
        if frame_period_s < wf.min_frame_period_s:
            raise ValueError(f"frame period {frame_period_s * 1e3:.2f} ms below the minimum "
                             f"{wf.min_frame_period_s * 1e3:.2f} ms")
        fw = self._lib()
        if self.powered:
            self._poweroff()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(render(wf, frame_period_s, frame_count=0, download_fw=True), encoding="ascii")
        self.progress("radar: SPI init (power on, firmware to RAM, configuration); Studio must be closed")
        t0 = time.monotonic()
        with _cwd(self.work_dir):
            ret = fw.AWR2243_init(str(self.config_path), True)
        self.powered = True
        if ret != 0:
            self._poweroff()
            raise RuntimeError(f"AWR2243_init returned {ret} (-8: no SPI answer: SOP jumpers 001? Studio closed? "
                               f"board powered?). C log in {self.work_dir}")
        self.progress(f"radar: SPI init done in {time.monotonic() - t0:.1f} s")
        if needs_phase_shifter(wf):
            codes = [list(c) for c in TX_PHASE_CODES[wf.request.tx_mode]]
            ret = fw.AWR2243_setPerChirpPhase(codes)
            if ret != 0:
                raise RuntimeError(f"AWR2243_setPerChirpPhase returned {ret}")
            self.progress(f"radar: per-chirp phase codes {codes} (5.625 deg units)")
        if self.dca is None:
            self.dca = Dca1000(self.host_ip, self.dca_ip)
        status = self.dca.command(CMD_SYSTEM_CONNECT)
        if status != 0:
            raise RuntimeError(f"DCA1000 system connect status {status}")
        self.dca.configure_capture(self.packet_delay_us)
        self.wf, self.period = wf, frame_period_s

    def start(self, frames: int | None = None):
        """frames=None: continuous; otherwise that many frames."""
        fw = self._lib()
        self.assembler = FrameAssembler(self.wf.bytes_per_frame)
        self.remaining, self.finished = frames, False
        self.dca.flush()
        status = self.dca.command(CMD_RECORD_START)
        if status != 0:
            raise RuntimeError(f"DCA1000 record start failed (status {status})")
        self._running = True
        try:
            for name, ret in (("setFrameCfg", fw.AWR2243_setFrameCfg(0 if frames is None else int(frames))),
                              ("sensorStart", fw.AWR2243_sensorStart())):
                if ret != 0:
                    raise RuntimeError(f"AWR2243_{name} returned {ret}")
            self.sensor_on = True
        except Exception:
            self.stop()
            raise

    def read_frame(self, timeout: float = 0.5):
        """-> (raw bytes, frame index) or None on timeout / end."""
        if not self._running:
            self.finished = True
            return None
        deadline = time.monotonic() + timeout
        sock = self.dca.data
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                if self.remaining is not None and self.assembler.complete + self.assembler.dropped >= self.remaining:
                    self.finished = True
                return None
            sock.settimeout(left)
            try:
                pkt = sock.recv(65536)
            except TimeoutError:
                continue
            frames = self.assembler.feed(*parse_data_packet(pkt))
            if frames:
                fi, data = frames[-1]
                if self.remaining is not None and self.assembler.complete >= self.remaining:
                    self.finished = True
                    self._running = False
                return data, fi

    @property
    def stats(self) -> dict:
        a = self.assembler
        return {} if a is None else dict(complete=a.complete, dropped=a.dropped, lost_packets=a.lost_packets)

    def stop(self):
        """Sensor stop over SPI (if started) and DCA1000 record stop. Errors are logged, not raised."""
        self._running, self.finished = False, True
        if self.sensor_on and self.fw is not None:
            try:
                ret = self.fw.AWR2243_sensorStop()
                if ret != 0:
                    log.info("AWR2243_sensorStop returned %s (frames may already have ended)", ret)
            except Exception as e:  # noqa: BLE001
                log.warning("sensorStop: %s", e)
            self.sensor_on = False
        if self.dca is not None:
            try:
                self.dca.command(CMD_RECORD_STOP)
            except Exception as e:  # noqa: BLE001
                log.warning("DCA1000 stop: %s", e)

    def _poweroff(self):
        if self.powered and self.fw is not None:
            try:
                self.fw.AWR2243_poweroff()
            except Exception as e:  # noqa: BLE001
                log.warning("AWR2243_poweroff: %s", e)
        self.powered = False

    def close(self):
        if self._running or self.sensor_on:
            self.stop()
        self._poweroff()
        if self.dca is not None:
            self.dca.close()
            self.dca = None

    # -- data ------------------------------------------------------------------------------------
    def parse(self, raw: bytes) -> np.ndarray:
        return parse_complex_1x(raw, self.wf.request.chirps_per_frame, self.wf.num_samples)

    def describe(self) -> dict:
        wf, r = self.wf, self.wf.request
        return dict(
            device="AWR2243BOOST", capture="DCA1000", control="spi (fpga_udp, DFP 02.02.05.00 firmware in RAM)",
            adc_format="complex_16bit_1x", adc_full_scale=ADC_FULL_SCALE, num_rx=NUM_RX,
            frame_layout="chirp > sample > [I rx0..3, Q rx0..3], int16 LE",
            tx_mode=r.tx_mode, tx_per_chirp=[list(t) for t in TX_MODES[r.tx_mode]],
            tx_phase_codes_5p625deg=[list(c) for c in TX_PHASE_CODES.get(r.tx_mode, ())],
            start_freq_hz=wf.start_freq_hz, carrier_hz=wf.center_freq_hz, slope_hz_per_s=wf.slope_hz_per_s,
            sample_rate_hz=wf.fs_hz, num_samples=wf.num_samples, chirps_per_frame=r.chirps_per_frame,
            chirp_period_s=wf.chirp_period_s, frame_period_s=self.period, range_bin_m=wf.range_bin_m,
            tx_backoff_db=r.tx_backoff_db, rx_gain_code=r.rx_gain_code, dca_packet_delay_us=self.packet_delay_us,
            waveform=wf.as_dict(),
            spi_config=self.config_path.read_text(encoding="ascii") if self.config_path.exists() else None)
