"""Capture N frames from AWR2243BOOST + DCA1000 over SPI (no mmWave Studio) and print a per-TX quick look.

    python awr2243_spi/spi_capture.py --tx-mode tx0|tx1|tx2|tdm|tdm3|ddm [--frames 16] [--period-ms 50]
        [--backoff-db 0] [--rx-gain 94] [--range-res 0.5] [--max-range 20] [--chirps 128 (tdm3: 126)] [--out DIR] [--no-save]

Board: SOP2 open, SOP1 open, SOP0 closed (functional mode, read at power-up); Studio closed; host NIC
192.168.33.30, DCA1000 192.168.33.180, inbound UDP 4096 / 4098 allowed. Firmware goes to RAM on every run.

Output (default awr2243_spi/captures/<YYYYMMDD_HHMMSS>_<mode>/): adc_data.bin (complete frames back to back, DCA1000
byte layout; dropped frames are left out, see meta.json frame_indices), meta.json, mmwaveconfig.txt.

Quick look (range FFT only, Hann): per TX the per-chirp SNR at the strongest return per RX, noise per RX
(static-removed, per chirp and bin), ADC peak. TX separation: TDM by slot; DDM by projecting each 4-chirp phase
cycle onto 0 / 90 / 180 / 270 deg per chirp. Measured on the bench (2026-12-14): the TX2 phase code step of
+90 deg/chirp shows up at -90 deg/chirp in the IF data, so TX2 is the 270 deg component.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from spi_waveform import C0, TX_MODES, TX_PHASE_CODES, Request, derive  # noqa: E402

HERE = Path(__file__).parent
DDM_TX2_COMPONENT = 3          # -90 deg per chirp (measured; see module docstring)


def tx_components(cube: np.ndarray, mode: str) -> tuple[dict, np.ndarray]:
    """cube [F, K, rx, n] -> ({label: chirp-mean signal [F, rx, n]}, residual [F, K', rx, n] for the noise)."""
    entries = TX_MODES[mode]
    names = {(1, 0, 0): "TX0", (0, 1, 0): "TX1", (0, 0, 1): "TX2"}
    x = cube - cube.mean(-1, keepdims=True)
    if mode in TX_PHASE_CODES:
        m = len(entries)
        f, k = x.shape[:2]
        y = x.reshape(f, k // m, m, *x.shape[2:])
        comp = np.fft.fft(y.mean(1), axis=1) / m               # component c: phase step -2 pi c / m per chirp
        model = np.fft.ifft(comp * m, axis=1)[:, None]
        resid = (y - model).reshape(x.shape)
        out = {"TX0": comp[:, 0]}
        for c in range(1, m):
            label = "TX2" if c == DDM_TX2_COMPONENT else f"empty {360 * c // m} deg/chirp"
            out[label] = comp[:, c]
        return out, resid * np.sqrt(k / (k - m))
    n = len(entries)
    out, resid = {}, []
    for s, e in enumerate(entries):
        sub = x[:, s::n]
        out[names[tuple(e)]] = sub.mean(1)
        resid.append((sub - sub.mean(1, keepdims=True)) * np.sqrt(sub.shape[1] / (sub.shape[1] - 1)))
    return out, np.concatenate(resid, axis=1)


def quick_look(cube: np.ndarray, mode: str, range_bin_m: float, min_range_m: float = 1.0) -> dict:
    n = cube.shape[-1]
    w = np.hanning(n)
    comps, resid = tx_components(cube.astype(np.complex128), mode)
    noise = (np.abs(np.fft.fft(resid * w, axis=-1)) ** 2).mean(axis=(0, 1))       # per chirp, [rx, bin]
    ref = np.arange(3, int(0.9 * n))
    noise_rx = np.median(noise[:, ref], axis=-1)
    lo = max(1, int(np.ceil(min_range_m / range_bin_m)))
    hi = int(0.9 * n)
    res = {"noise_db": (10 * np.log10(noise_rx)).round(1).tolist(), "tx": {}}
    for label, s in comps.items():
        p = (np.abs(np.fft.fft(s * w, axis=-1)) ** 2).mean(0)                         # [rx, bin]
        k = lo + int(np.argmax(p[:, lo:hi].sum(0)))
        snr = 10 * np.log10(p[:, k] / noise_rx)
        res["tx"][label] = dict(range_m=round(k * range_bin_m, 2), snr_db=snr.round(1).tolist(),
                                mean_db=round(float(10 * np.log10(np.mean(10 ** (snr / 10)))), 1))
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tx-mode", default="tx0", choices=list(TX_MODES))
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--period-ms", type=float, default=50.0)
    ap.add_argument("--chirps", type=int, default=None, help="physical chirps per frame (default 128, tdm3 126)")
    ap.add_argument("--range-res", type=float, default=0.5, help="m")
    ap.add_argument("--max-range", type=float, default=20.0, help="m")
    ap.add_argument("--backoff-db", type=int, default=0)
    ap.add_argument("--rx-gain", type=int, default=94, help="profile rxGain code")
    ap.add_argument("--host-ip", default="192.168.33.30")
    ap.add_argument("--dca-ip", default="192.168.33.180")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args(argv)

    wf = derive(Request(range_res_m=a.range_res, max_range_m=a.max_range, tx_mode=a.tx_mode,
                        chirps_per_frame=a.chirps or (126 if a.tx_mode == "tdm3" else 128), tx_backoff_db=a.backoff_db, rx_gain_code=a.rx_gain))
    if not wf.ok:
        print("invalid waveform: " + "; ".join(wf.issues))
        return 2
    from spi_radar import ADC_FULL_SCALE, SpiRadar   # imports numpy only; fpga_udp is loaded at configure

    radar = SpiRadar(a.host_ip, a.dca_ip)
    raw, idx = [], []
    try:
        radar.configure(wf, a.period_ms / 1e3)
        radar.start(a.frames)
        t_end = time.monotonic() + a.frames * a.period_ms / 1e3 + 5.0
        while not radar.finished and time.monotonic() < t_end:
            got = radar.read_frame(0.5)
            if got is not None:
                raw.append(got[0])
                idx.append(got[1])
        radar.stop()
        meta = radar.describe()
    finally:
        radar.close()
    meta.update(stats=radar.stats, frame_indices=idx, frames_requested=a.frames,
                start_time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    print(f"frames {len(raw)}/{a.frames}, {radar.stats}")
    if not raw:
        return 1
    cube = np.stack([radar.parse(r) for r in raw])                         # [F, chirp, rx, sample]
    peak = max(np.abs(cube.real).max(), np.abs(cube.imag).max())
    ql = quick_look(cube, a.tx_mode, C0 * wf.fs_hz / (2 * wf.slope_hz_per_s * wf.num_samples))
    meta.update(adc_peak_dbfs=round(float(20 * np.log10(max(peak, 1) / ADC_FULL_SCALE)), 1), quick_look=ql)
    print(f"ADC peak {meta['adc_peak_dbfs']} dBFS, noise RX0..3 {ql['noise_db']} dB re 1 count^2 per bin")
    for label, t in ql["tx"].items():
        print(f"  {label:22s} R {t['range_m']:5.2f} m  per-chirp SNR RX0..3 {t['snr_db']}  mean {t['mean_db']} dB")
    if not a.no_save:
        out = a.out or HERE / "captures" / f"{time.strftime('%Y%m%d_%H%M%S')}_{a.tx_mode}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "adc_data.bin").write_bytes(b"".join(raw))
        (out / "mmwaveconfig.txt").write_text(meta.pop("spi_config") or "", encoding="ascii")
        (out / "meta.json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")
        print(f"saved {out}")
    return 0 if len(raw) == a.frames and not radar.stats.get("lost_packets") else 1


if __name__ == "__main__":
    sys.exit(main())
