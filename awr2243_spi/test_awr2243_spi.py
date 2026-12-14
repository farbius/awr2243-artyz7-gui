"""Hardware-free tests: config file rendering, DCA1000 EEPROM guard, TX separation in the quick look."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from spi_capture import quick_look  # noqa: E402
from spi_dca1000 import CMD_CONFIG_EEPROM, Dca1000  # noqa: E402
from spi_config import render  # noqa: E402
from spi_waveform import C0, TX_MODES, Request, derive  # noqa: E402


def keys(text):
    return [line.split("=")[0] for line in text.splitlines() if "=" in line and not line.startswith("#")]


def test_render_tx0_values():
    wf = derive(Request(tx_mode="tx0"))
    text = render(wf, 0.05)
    assert "startFreqConst=1418606820;" in text          # 76.1 GHz / (3.6e9 / 2^26)
    assert "channelTx=1;" in text and "PerChirpPhaseShifter=0;" in text
    assert text.count("#chirp config") == 1
    k = keys(text)
    assert k.index("PerChirpPhaseShifter") < k.index("IsFlashConnected")   # global parse stops there


@pytest.mark.parametrize("mode,mask,entries", [("tx1", 2, 1), ("tdm", 5, 2), ("tdm3", 7, 3), ("ddm", 5, 4)])
def test_render_modes(mode, mask, entries):
    text = render(derive(Request(tx_mode=mode, chirps_per_frame=126 if mode == "tdm3" else 128)), 0.05)
    assert f"channelTx={mask};" in text
    assert text.count("#chirp config") == entries
    assert f"chirpEndIdxFCF={entries - 1};" in text
    assert ("PerChirpPhaseShifter=1;" in text) == (mode == "ddm")


def test_eeprom_command_refused():
    dca = Dca1000.__new__(Dca1000)                 # no sockets: the guard fires before any I/O
    with pytest.raises(PermissionError):
        dca.command(CMD_CONFIG_EEPROM, b"")


def _scene(mode, amps, phase_step_deg, k=128, n=64, seed=0):
    """One target at bin 8 per TX; TX i gets an extra phase step per chirp (DDM) or its own slots (TDM)."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    cube = (rng.standard_normal((4, k, 4, n)) + 1j * rng.standard_normal((4, k, 4, n))) * 10
    tone = np.exp(2j * np.pi * 8 * t / n)
    entries = TX_MODES[mode]
    for c in range(k):
        e = entries[c % len(entries)]
        for tx, on in enumerate(e):
            if on:
                cube[:, c] += amps[tx] * tone * np.exp(1j * np.deg2rad(phase_step_deg[tx] * c))
    return cube


def test_quick_look_tdm_slots():
    cube = _scene("tdm", (1000, 0, 2000), (0, 0, 0))
    ql = quick_look(cube, "tdm", range_bin_m=0.25)
    assert set(ql["tx"]) == {"TX0", "TX2"}
    assert ql["tx"]["TX2"]["mean_db"] - ql["tx"]["TX0"]["mean_db"] == pytest.approx(6.0, abs=0.5)
    assert ql["tx"]["TX0"]["range_m"] == 2.0


def test_quick_look_ddm_sign():
    cube = _scene("ddm", (1000, 0, 2000), (0, 0, -90))     # TX2 measured at -90 deg per chirp
    ql = quick_look(cube, "ddm", range_bin_m=0.25)
    tx = ql["tx"]
    assert tx["TX2"]["mean_db"] - tx["TX0"]["mean_db"] == pytest.approx(6.0, abs=0.5)
    assert tx["TX0"]["mean_db"] - tx["empty 90 deg/chirp"]["mean_db"] > 30
    assert tx["TX0"]["mean_db"] - tx["empty 180 deg/chirp"]["mean_db"] > 30
