# awr2243_spi: AWR2243BOOST + DCA1000EVM without mmWave Studio

Self-contained capture path: the host programs the AWR2243 over SPI (TI mmWaveLink through the BOOST's FTDI)
and configures and reads the DCA1000 over UDP. No mmWave Studio, no RSTD and no Lua. The firmware patch is
downloaded to **RAM** on every run; the AWR2243 serial flash and the DCA1000 EEPROM are never written.

Verified on the bench 2026-12-14 (AWR2243BOOST + DCA1000EVM, DFP 02.02.05.00): modes tx0, tx1, tx2, tdm,
tdm3 and ddm, 16/16 frames with 0 lost packets in each, all four RX clean.

## Files

| File | Purpose |
|------|---------|
| `spi_capture.py` | CLI: configure, capture N frames, save raw data + metadata, print a per-TX quick look |
| `spi_radar.py` | `SpiRadar`: power on, firmware to RAM, configure, start / read_frame / stop, describe |
| `spi_config.py` | Waveform → `mmwaveconfig.txt` for the mmWaveLink example's config parser |
| `spi_waveform.py` | Waveform derivation (range resolution, max range → N, Fs, slope, timings) and TX mode tables |
| `spi_dca1000.py` | DCA1000 UDP commands (connect, FPGA / packet config, record start / stop), frame assembly; EEPROM command refused |
| `test_awr2243_spi.py` | Hardware-free tests (config rendering, EEPROM guard, TDM / DDM separation) |

## TX modes

| Mode | Chirp RAM entries (TX0, TX1, TX2) | Notes |
|------|-----------------------------------|-------|
| `tx0`, `tx1`, `tx2` | one TX | |
| `tdm` | TX0, TX2 alternating | 4 × 2 azimuth virtual array |
| `tdm3` | TX0, TX1, TX2 | chirps per frame must be a multiple of 3 (default 126) |
| `ddm` | TX0 + TX2 together, 4 entries | TX2 per-chirp phase 0 / 90 / 180 / 270° (codes 0, 16, 32, 48 × 5.625°) |

**DDM sign (measured):** a TX2 phase step of +90° per chirp shows up at **−90° per chirp** in the IF data. In a
Doppler FFT, TX2 sits 3/4 of the band away from TX0, not 1/4. `spi_capture.py` uses this (`DDM_TX2_COMPONENT = 3`).

## Board and host setup

- **SOP jumpers** on the AWR2243BOOST: SOP2 open, **SOP1 open**, SOP0 closed (functional mode 001, read at
  power-up). mmWave Studio needs SOP1 closed (011); power-cycle after any change.
- **mmWave Studio closed:** it holds the FTDI device.
- Host NIC 192.168.33.30; DCA1000 192.168.33.180; firewall allows inbound UDP 4096 and 4098.
- DCA1000 switches as for Studio capture (no change needed).

## Build `fpga_udp` (once per PC)

`fpga_udp` is a pybind11 module around TI's mmWaveLink SingleChip NonOS example with an FTDI port layer, from
[tig-elec/mmwave-udp-capture](https://github.com/tig-elec/mmwave-udp-capture) @ a155a8b. That repo is
**GPL-3.0**: its code is not included here. Build a patched local copy; keep it out of this repo.

1. Install Visual Studio 2022 Build Tools with "Desktop development with C++", and TI mmWave DFP 02.02.05.00
   (`C:\ti\mmwave_dfp_02_02_05_00`).
2. Clone the repo and check out a155a8b. Copy `mmwave2243_bringup/fpga_udp` to a build folder outside this
   repo (or under a gitignored `local/`).
3. Patch the copy:
   - **Firmware to RAM, not flash.** As cloned, the download uses file type 4 (sFlash), which **erases and
     writes the AWR2243 serial flash**. Set `MMWL_FILETYPE_META_IMG` to 0 in `mmw_example_nonos.h` and replace
     `MMWL_fileDownload` with the DFP's RAM version
     (`ti/example/mmWaveLink_SingleChip_NonOS_Example/mmw_example_nonos.c`).
   - Copy the DFP 02.02.05.00 meta image (`firmware/`, `.h` and `.bin`) over the bundled one.
   - `main.cpp`:
     - make the separate firmware-download binding return −1 (disabled);
     - `AWR2243_init(config, downloadFw)` downloads to RAM when `downloadFw` is true;
     - add the binding `AWR2243_setPerChirpPhase(list of (tx0, tx1, tx2) codes)`. It programs
       `rlSetDynPerChirpPhShifterCfg` in 16-chirp segments with the codes shifted left by 2. Include
       `pybind11/stl.h`.
   - Config parser (`mmw_config.c/.h`): new key `PerChirpPhaseShifter`, read **before** `IsFlashConnected`
     (the global section ends there). In the basic configuration, when it is set, call `rlRfSetMiscConfig` with
     `miscCtl = 1` before RF init.
4. `python -m pip install --force-reinstall --no-deps <build folder>`.

## Use

```powershell
python awr2243_spi/spi_capture.py --tx-mode tx0          # 16 frames, 50 ms, 0.5 m / 20 m waveform, 128 chirps
python awr2243_spi/spi_capture.py --tx-mode ddm --frames 64 --backoff-db 6 --out data/my_run
python -m pytest awr2243_spi                         # no hardware
```

The init prints the firmware versions: RF patch 2.2.5.1 and MSS patch 2.2.2.0 after the RAM download (the
ROM reads 0.0.0.0 when the flash holds no patch). The C library's log files go to `awr2243_spi/_work/`.

Output (`awr2243_spi/captures/<YYYYMMDD_HHMMSS>_<mode>/` unless `--out`; gitignored):

| File | Content |
|------|---------|
| `adc_data.bin` | complete frames back to back, DCA1000 byte layout: chirp > sample > [I rx0..3, Q rx0..3], int16 LE (complex 1x). Dropped frames are left out; `meta.json` `frame_indices` gives the index of each saved frame |
| `meta.json` | waveform (all derived values), TX mode and per-chirp TX / phase codes, frame period, gain, backoff, packet stats, ADC peak, quick look |
| `mmwaveconfig.txt` | the exact config file the init used |

`SpiRadar.parse(raw)` / `spi_radar.parse_complex_1x` return `complex64 [chirp, rx, sample]`.

## Quick look and bench reference

`spi_capture.py` prints, per TX, the per-chirp SNR at the strongest return (range FFT with a Hann window, no
Doppler gain) and the noise per RX, using static-removed per-chirp noise per bin. One scene, 2026-12-14,
return at about 2.2 m, 0 dB backoff, rxGain 94:

| Mode | Mean per-chirp SNR | Noise RX0..3 (dB re 1 count²/bin) |
|------|--------------------|-----------------------------------|
| tx0 / tx1 / tx2 | 44.8 / 46.2 / 46.8 dB | 38.2–38.6, RX3 39.1–39.8 |
| tdm, tdm3 | each slot within 0.2 dB of the single-TX run | same |
| ddm | TX0 44.5, TX2 46.2 dB; empty components 36 / 41 dB below TX2 | same; ADC peak +3 dB |

RX3 noise is about 1.2 dB above RX0..RX2 on this board.

## Compared with the mmWave Studio path

- Same receive chain: the noise floor agrees within 0.3 dB.
- On the same board, Studio-controlled TDM (TX0 / TX2) corrupted RX3 in every chirp unless the per-chirp phase
  shifter was enabled at bring-up (`SetMiscConfig(1)` before `RfInit`). Over SPI, TDM is clean without it.
  The cause on the Studio side was not investigated.
- A run here, including the firmware download, takes under 10 s; a Studio bring-up takes about 37 s.
- Not implemented: advanced frame / subframes, multiple profiles, test source, calibration data store and
  restore. Each init runs the boot-time calibrations again.

## In this repo

- An alternative control path for the same hardware as `radar_doa_gui/radar.py` (Studio RSTD + Lua). The GUI
  does not use it yet. `spi_dca1000.py` and `spi_waveform.py` are derived from `radar_doa_gui/radar.py` and
  `params.py` @ 082265e. Changes: FPGA / packet configuration (Studio no longer sends it), the EEPROM guard,
  TX1, and the `tx0` … `ddm` mode tables.
- DDM sign: the same as `ddm_tx2_sign = -1` in `radar_doa_gui/processing.py` (measured there with Studio). The
  SPI path confirms it independently.
- The RX3 fault in Studio TDM without the phase shifter does not affect the GUI: its bring-up always enables the
  per-chirp phase shifter.
- Board in SPI mode (SOP1 open) cannot be used by the Studio GUI until SOP1 is closed again and the board is
  power-cycled.
