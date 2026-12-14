"""DCA1000EVM UDP link: commands on port 4096, ADC data on port 4098.

From awr2243-artyz7-gui @ 082265e, radar_doa_gui/radar.py (dca_command, parse_dca_response, parse_data_packet,
FrameAssembler, Dca1000); added: configure_capture and the EEPROM guard.

Studio's recorder is not used: this module binds both ports on the host IP itself and sends RECORD_START /
RECORD_STOP. Without Studio it also sends the FPGA and packet configuration that Studio's
CaptureCardConfig_Mode / _PacketDelay send (configure_capture). Command 0x04 (CONFIG_EEPROM, writes the DCA1000
EEPROM) is refused: nothing here writes DCA1000 non-volatile memory.
Frames are rebuilt from the 48-bit byte counter in each packet; a frame with a missing packet
never completes and is dropped, never zero-filled.
"""
from __future__ import annotations

import logging
import socket
import struct
import time

log = logging.getLogger(__name__)

CFG_PORT, DATA_PORT = 4096, 4098
DCA_HEADER, DCA_FOOTER = 0xA55A, 0xEEAA
CMD_RECORD_START, CMD_RECORD_STOP, CMD_SYSTEM_CONNECT, CMD_READ_FPGA_VERSION = 0x05, 0x06, 0x09, 0x0E
CMD_CONFIG_FPGA, CMD_CONFIG_PACKET = 0x03, 0x0B
CMD_CONFIG_EEPROM = 0x04          # refused by Dca1000.command
MAX_BYTES_PER_PACKET = 1470
FPGA_CLK_PERIOD_NS = 8            # packet delay register unit
# Studio CaptureCardConfig_Mode(1, 1, 1, 2, 3, 30): raw logging, 4-lane LVDS (AR12xx/22xx), LVDS capture,
# Ethernet stream, 16 bit, timer 30 s (0x1e)
FPGA_CONFIG_STUDIO = bytes([0x01, 0x01, 0x01, 0x02, 0x03, 0x1E])
DCA_PACKET_HEADER = 10            # u32 sequence number + u48 byte count


def dca_command(code: int, data: bytes = b"") -> bytes:
    return struct.pack("<HHH", DCA_HEADER, code, len(data)) + data + struct.pack("<H", DCA_FOOTER)


def parse_dca_response(msg: bytes):
    """-> (command code, status); status 0 = success."""
    if len(msg) < 8:
        raise ValueError(f"short DCA1000 response {msg.hex()}")
    header, code, status = struct.unpack("<HHH", msg[:6])
    if header != DCA_HEADER:
        raise ValueError(f"bad DCA1000 response {msg.hex()}")
    return code, status


def parse_data_packet(pkt: bytes):
    """-> (sequence number, byte count before this packet, payload)."""
    seq = struct.unpack_from("<I", pkt, 0)[0]
    byte_count = int.from_bytes(pkt[4:10], "little")
    return seq, byte_count, memoryview(pkt)[DCA_PACKET_HEADER:]


class FrameAssembler:
    """Rebuild fixed-size frames from (byte_count, payload); incomplete frames are dropped."""

    def __init__(self, frame_bytes: int):
        self.fb = frame_bytes
        self.buf = bytearray(frame_bytes)
        self.cur, self.filled = 0, 0
        self.complete = self.dropped = self.late = 0
        self.last_seq = None
        self.lost_packets = 0

    def feed(self, seq, byte_count, payload):
        """Returns a list of (frame_index, bytes) completed by this packet."""
        if self.last_seq is not None and seq > self.last_seq + 1:
            self.lost_packets += seq - self.last_seq - 1
        self.last_seq = seq if self.last_seq is None else max(seq, self.last_seq)
        out, off, data = [], byte_count, payload
        while len(data):
            fi = off // self.fb
            if fi < self.cur:
                self.late += 1
                skip = min(len(data), (self.cur * self.fb) - off)
                off, data = off + skip, data[skip:]
                continue
            if fi > self.cur:
                if self.filled:
                    self.dropped += 1
                self.dropped += fi - self.cur - 1 if fi - self.cur > 1 else 0
                self.cur, self.filled = fi, 0
            pos = off - fi * self.fb
            n = min(len(data), self.fb - pos)
            self.buf[pos:pos + n] = data[:n]
            self.filled += n
            off, data = off + n, data[n:]
            if self.filled >= self.fb:
                out.append((fi, bytes(self.buf)))
                self.complete += 1
                self.cur, self.filled = fi + 1, 0
        return out


class Dca1000:
    def __init__(self, host_ip: str, dca_ip: str):
        self.dca = (dca_ip, CFG_PORT)
        self.cfg = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.data = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.cfg.bind((host_ip, CFG_PORT))
            self.data.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16 << 20)
            self.data.bind((host_ip, DATA_PORT))
        except OSError as e:
            self.close()
            raise RuntimeError(f"cannot bind UDP {host_ip}:{CFG_PORT}/{DATA_PORT} "
                               f"(is Studio's recorder or another tool holding them?): {e}") from e

    def command(self, code: int, data: bytes = b"", timeout: float = 1.0, retries: int = 3) -> int:
        """Send a command and return its status. Retries: the first packet after an idle period
        can be lost while Windows re-resolves the DCA1000's ARP entry."""
        if code == CMD_CONFIG_EEPROM:
            raise PermissionError("DCA1000 CONFIG_EEPROM (0x04) is refused: it writes the DCA1000 EEPROM")
        for attempt in range(retries):
            self.cfg.sendto(dca_command(code, data), self.dca)
            deadline = time.monotonic() + timeout
            while (left := deadline - time.monotonic()) > 0:
                self.cfg.settimeout(left)
                try:
                    msg, _ = self.cfg.recvfrom(2048)
                except socket.timeout:
                    break
                rc, status = parse_dca_response(msg)
                if rc == code:
                    return status
                # 0x0A: asynchronous DCA1000 message (e.g. record stopped / error), not our answer
                log.info("DCA1000 async message 0x%02x status 0x%04x while waiting for 0x%02x", rc, status, code)
            log.info("DCA1000 command 0x%02x: no answer (attempt %d)", code, attempt + 1)
        raise RuntimeError(f"DCA1000 did not answer command 0x{code:02x} ({retries} attempts); "
                           "check the host IP, the firewall (inbound UDP 4096/4098) and the DCA1000 power")

    def configure_capture(self, packet_delay_us: float = 25.0):
        """FPGA mode and packet size / delay, as Studio's CaptureCardConfig_Mode and _PacketDelay(25)."""
        for code, data in ((CMD_CONFIG_FPGA, FPGA_CONFIG_STUDIO),
                           (CMD_CONFIG_PACKET, struct.pack("<HHH", MAX_BYTES_PER_PACKET,
                                                           int(round(packet_delay_us * 1000 / FPGA_CLK_PERIOD_NS)), 0))):
            status = self.command(code, data)
            if status != 0:
                raise RuntimeError(f"DCA1000 command 0x{code:02x} status {status}")

    def flush(self) -> int:
        self.data.setblocking(False)
        n = 0
        try:
            while True:
                self.data.recv(65536)
                n += 1
        except (BlockingIOError, OSError):
            pass
        self.data.setblocking(True)
        return n

    def close(self):
        for s in (self.cfg, self.data):
            try:
                s.close()
            except OSError:
                pass
