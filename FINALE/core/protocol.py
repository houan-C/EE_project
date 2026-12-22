"""Protocol, FEC (GF(2^8) Cauchy RS MDS), AES-GCM 256-bit AEAD, and CC1352R1 v8 parser.

Matches every specification in the final report (專題報告書_v2.tex):
  - Video encoding: 480x270 (1920x1080 / 4), H.265 (libx265 ultrafast, zerolatency, info=0), fixed GOP=3.
  - Three iso-bandwidth integer CRF modes (~66% video payload ~74.6 pps, ~34-35% saturating RS FEC):
      * Quality     : CRF=34, 2.45 fps TX -> 14.7 fps RIFE 6x (slot budget = 138 pkts/GOP)
      * Balanced    : CRF=36, 5.00 fps TX -> 30.0 fps RIFE 6x (slot budget =  67 pkts/GOP) [default]
      * Performance : CRF=38, 9.80 fps TX -> 58.8 fps RIFE 6x (slot budget =  34 pkts/GOP)
  - RF packet: 230 bytes = 8-byte FEC header (w/ YOLO Alert bit + CRC16-CCITT) + 222-byte payload @ 113 pps.
  - Per-frame encryption: 12-byte record header (AAD) + 12-byte Nonce + ciphertext + 16-byte Tag = 40 B overhead.
  - CC1352R1 v8 RX firmware framing: [len L (1B)] [payload (L B)] [RSSI (1B signed)] [status (1B)].
"""

from __future__ import annotations

import binascii
import math
import os
import struct
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Link & Codec Constants (Report Ch. 2.3 & Ch. 3)
# ---------------------------------------------------------------------------
PKT_LEN = 230
PKT_HDR_LEN = 8
PAY_LEN = PKT_LEN - PKT_HDR_LEN  # 222 bytes
PPS = 113                        # 923 MHz CC1352R1 fixed packet rate (pkts/s)
RS_MAX_N = 255                   # GF(2^8) single-codeword block ceiling

ENC_W = 480                      # 1920 / 4
ENC_H = 270                      # 1080 / 4
OUT_W = 1920
OUT_H = 1080
GOP_SIZE = 3
RIFE_MULT = 6                    # K = 5 intermediate frames per keyframe pair

# Fixed GOP=3 x265 options: repeat-headers=1 ensures every I-frame carries VPS/SPS/PPS
X265_PARAMS = (
    f"keyint={GOP_SIZE}:min-keyint={GOP_SIZE}:bframes=0:scenecut=0:"
    "info=0:repeat-headers=1:log-level=error"
)

AES_KEY = b"this_is_a_32_byte_secret_key_!!!"  # 32 bytes -> AES-256-GCM

# Three equal-bandwidth integer CRF modes (~66% video + ~34-35% saturating RS FEC)
@dataclass(frozen=True)
class TxMode:
    mode_id: int
    key: str
    name_zh: str
    name_en: str
    crf: int
    tx_fps: float
    gop: int = GOP_SIZE
    rife_mult: int = RIFE_MULT

    @property
    def slot_budget(self) -> int:
        return int(math.floor(PPS * self.gop / self.tx_fps))

    @property
    def rife_fps(self) -> float:
        return self.tx_fps * self.rife_mult


MODES: tuple[TxMode, ...] = (
    TxMode(0, "quality",     "高畫質", "QUALITY",     crf=34, tx_fps=2.45),
    TxMode(1, "balanced",    "平衡預設", "BALANCED",  crf=36, tx_fps=5.00),
    TxMode(2, "performance", "高流暢", "PERFORMANCE", crf=38, tx_fps=9.80),
)
MODE_BY_KEY = {m.key: m for m in MODES}
MODE_BY_ID = {m.mode_id: m for m in MODES}
DEFAULT_MODE_ID = 1  # Balanced (CRF 36, 5.00 fps -> 30.0 fps)


def compute_r_sat(k: int, mode_id: int, fec_enabled: bool = True) -> int:
    """TX-saturating RS parity count r_sat filling remaining 113 pps GOP slots (N <= 255)."""
    if not fec_enabled or k <= 0:
        return 0
    budget = MODE_BY_ID[mode_id].slot_budget
    return max(0, min(budget - k, RS_MAX_N - k))


# ---------------------------------------------------------------------------
# 230-Byte FEC Packet Format (8-Byte Header w/ YOLO Alert Bit + 222-Byte Payload)
#   magic (1B: 0xC5 normal, 0xC6 YOLO alert) | blk (2B) | idx (1B) | k (1B) | r (1B) | crc16 (2B)
# ---------------------------------------------------------------------------
PKT_MAGIC_NORMAL = 0xC5
PKT_MAGIC_ALERT = 0xC6
PKT_MAGICS = (PKT_MAGIC_NORMAL, PKT_MAGIC_ALERT)
_PKT_FMT = "<BHBBB"  # 6 bytes before 2-byte CRC16 -> 8 bytes total
FILLER_PAYLOAD = bytes(PAY_LEN)


def _crc16(b: bytes) -> int:
    return binascii.crc_hqx(b, 0xFFFF)


def build_fec_packet(
    blk: int,
    idx: int,
    k: int,
    r: int,
    payload: bytes,
    yolo_alert: bool = False,
) -> bytes:
    if len(payload) != PAY_LEN:
        raise ValueError(f"Expected {PAY_LEN}-byte payload, got {len(payload)}")
    magic = PKT_MAGIC_ALERT if yolo_alert else PKT_MAGIC_NORMAL
    hdr = struct.pack(_PKT_FMT, magic, blk & 0xFFFF, idx & 0xFF, k & 0xFF, r & 0xFF)
    crc = struct.pack("<H", _crc16(hdr + payload))
    return hdr + crc + payload


def build_filler(counter: int, yolo_alert: bool = False) -> bytes:
    """Keep continuous 113 pps stream so CC1352R1 v8 TX firmware never pauses >100 ms."""
    return build_fec_packet(counter & 0xFFFF, 0, 0, 0, FILLER_PAYLOAD, yolo_alert=yolo_alert)


def parse_fec_packet(pkt: bytes | bytearray):
    """Validate 230-byte FEC packet. Returns (blk, idx, k, r, yolo_alert, payload) or None."""
    if len(pkt) != PKT_LEN:
        return None
    magic = pkt[0]
    if magic not in PKT_MAGICS:
        return None
    h = bytes(pkt[:6])
    payload = bytes(pkt[8:])
    if struct.unpack("<H", pkt[6:8])[0] != _crc16(h + payload):
        return None
    _, blk, idx, k, r = struct.unpack(_PKT_FMT, h)
    return blk, idx, k, r, (magic == PKT_MAGIC_ALERT), payload


# ---------------------------------------------------------------------------
# GF(2^8) Cauchy Systematic MDS Reed-Solomon Erasure Coding
# ---------------------------------------------------------------------------
_EXP = np.zeros(512, np.int32)
_LOG = np.zeros(256, np.int32)
_x = 1
for _i in range(255):
    _EXP[_i] = _x
    _LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _EXP[_i] = _EXP[_i - 255]

MUL = np.zeros((256, 256), np.uint8)
for _c in range(1, 256):
    MUL[_c, 1:] = _EXP[(_LOG[_c] + _LOG[np.arange(1, 256)]) % 255]


def gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return int(_EXP[_LOG[a] + _LOG[b]])


def gf_inv(a: int) -> int:
    if a == 0:
        raise ZeroDivisionError("GF(2^8) inverse of 0")
    return int(_EXP[255 - _LOG[a]])


def cauchy_row(j: int, k: int) -> list[int]:
    return [gf_inv((k + j) ^ i) for i in range(k)]


def rs_encode(data_pkts: list[bytes], r: int) -> list[bytes]:
    k = len(data_pkts)
    if r <= 0:
        return []
    if k < 1 or k + r > 256:
        raise ValueError(f"Invalid RS parameters k={k}, r={r}")
    D = np.frombuffer(b"".join(data_pkts), np.uint8).reshape(k, -1)
    out = []
    for j in range(r):
        acc = np.zeros(D.shape[1], np.uint8)
        for i, c in enumerate(cauchy_row(j, k)):
            acc ^= MUL[c][D[i]]
        out.append(acc.tobytes())
    return out


def _gf_mat_inv(A: list[list[int]]) -> list[list[int]]:
    n = len(A)
    M = [list(row) + [1 if i == j else 0 for j in range(n)] for i, row in enumerate(A)]
    for col in range(n):
        piv = next(i for i in range(col, n) if M[i][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        inv = gf_inv(M[col][col])
        M[col] = [gf_mul(v, inv) for v in M[col]]
        for i in range(n):
            if i != col and M[i][col] != 0:
                f = M[i][col]
                M[i] = [a ^ gf_mul(f, b) for a, b in zip(M[i], M[col])]
    return [row[n:] for row in M]


def rs_decode(received: dict[int, bytes], k: int, r: int) -> list[bytes] | None:
    if len(received) < k:
        return None
    if all(i in received for i in range(k)):
        return [received[i] for i in range(k)]
    use = sorted(i for i in received if i < k)
    use += sorted(i for i in received if i >= k)[: k - len(use)]
    A = [
        [1 if c == i else 0 for c in range(k)] if i < k else cauchy_row(i - k, k)
        for i in use
    ]
    Ainv = _gf_mat_inv(A)
    R = [np.frombuffer(received[i], np.uint8) for i in use]
    out = []
    for i in range(k):
        if i in received:
            out.append(received[i])
            continue
        acc = np.zeros(len(R[0]), np.uint8)
        for j, c in enumerate(Ainv[i]):
            if c:
                acc ^= MUL[c][R[j]]
        out.append(acc.tobytes())
    return out


# ---------------------------------------------------------------------------
# Per-Frame Encrypted Record (12 B header AAD + 12 B Nonce + CT + 16 B Tag = 40 B overhead)
# ---------------------------------------------------------------------------
REC_MAGIC = b"HV"
REC_FMT = "<2sBBII"
REC_HDR_LEN = struct.calcsize(REC_FMT)  # 12 bytes
T_I, T_P = 1, 2
ALERT_FLAG_BIT = 0x80


class Crypto:
    def __init__(self, key: bytes = AES_KEY):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        self._g = AESGCM(key)

    def seal(self, typ: int, mode_id: int, seq: int, data: bytes, yolo_alert: bool = False) -> bytes:
        flags = (typ & 0x0F) | (ALERT_FLAG_BIT if yolo_alert else 0)
        clen = 12 + len(data) + 16
        hdr = struct.pack(REC_FMT, REC_MAGIC, flags, mode_id & 0xFF, seq & 0xFFFFFFFF, clen)
        nonce = os.urandom(12)
        return hdr + nonce + self._g.encrypt(nonce, data, hdr)

    def open_block(self, data: bytes):
        """Decrypt all frame records in a GOP block. Returns [(typ, mode_id, seq, alert, pt)] or None."""
        out, pos = [], 0
        n = len(data)
        while pos + REC_HDR_LEN <= n:
            hdr = data[pos : pos + REC_HDR_LEN]
            magic, flags, mode_id, seq, clen = struct.unpack(REC_FMT, hdr)
            if magic != REC_MAGIC:
                break  # zero padding at end of block
            body = data[pos + REC_HDR_LEN : pos + REC_HDR_LEN + clen]
            if len(body) != clen or clen < 28:
                return None
            try:
                pt = self._g.decrypt(body[:12], body[12:], hdr)
            except Exception:
                return None
            typ = flags & 0x0F
            alert = bool(flags & ALERT_FLAG_BIT)
            out.append((typ, mode_id, seq, alert, pt))
            pos += REC_HDR_LEN + clen
        return out if out else None


def block_to_packets(
    blk: int,
    records: list[bytes],
    mode_id: int,
    fec_enabled: bool = True,
    yolo_alert: bool = False,
) -> tuple[list[bytes], int, int]:
    """Pack encrypted GOP records into (k + r_sat) 230-byte packets. Returns (pkts, k, r)."""
    data = b"".join(records)
    k = max(1, -(-len(data) // PAY_LEN))
    if k > RS_MAX_N:
        # Pathological flash exceeding GF(2^8) limit: cannot fit in single RS block
        return [], k, 0
    r = compute_r_sat(k, mode_id, fec_enabled=fec_enabled)
    data += bytes(k * PAY_LEN - len(data))
    dp = [data[i * PAY_LEN : (i + 1) * PAY_LEN] for i in range(k)]
    allp = dp + rs_encode(dp, r)
    pkts = [build_fec_packet(blk, i, k, r, p, yolo_alert=yolo_alert) for i, p in enumerate(allp)]
    return pkts, k, r


# ---------------------------------------------------------------------------
# CC1352R1 v8 RX Firmware Parser + Stream Reassembler + Block Assembler
# ---------------------------------------------------------------------------
MAX_FW_LEN = 240


def wrap_fw_record(payload: bytes, rssi_dbm: int = -55, status: int = 0) -> bytes:
    """Wrap a 230B RF packet into exact CC1352R1 v8 RX firmware wire format."""
    rssi_clamped = max(-128, min(127, int(round(rssi_dbm))))
    return struct.pack("<B", len(payload)) + payload + struct.pack("<bB", rssi_clamped, status & 0xFF)


class FirmwareParser:
    """Parse CC1352R1 v8 RX firmware records: [len L (1B)][payload L B][RSSI (1B signed)][status (1B)]."""

    def __init__(self):
        self.buf = bytearray()
        self.synced = False
        self.resyncs = 0

    def _plausible(self, pos: int, depth: int = 3):
        # Fast & exact lock when aligned: L == 230 and payload passes CRC16-CCITT!
        if pos >= len(self.buf):
            return None
        L0 = self.buf[pos]
        if L0 == PKT_LEN:
            if len(self.buf) < pos + PKT_LEN + 3:
                return None
            if parse_fec_packet(self.buf[pos + 1 : pos + 1 + PKT_LEN]) is not None:
                return True

        # Fallback for misaligned RF byte streams (3 consecutive plausible v8 records with L==230 & valid RSSI)
        hit = False
        for _ in range(depth):
            if pos >= len(self.buf):
                return None
            L = self.buf[pos]
            if L == 0 or L > MAX_FW_LEN:
                return False
            if len(self.buf) < pos + L + 3:
                return None
            rssi_raw = self.buf[pos + 1 + L]
            rssi = rssi_raw - 256 if rssi_raw > 127 else rssi_raw
            if not (-125 <= rssi <= 0):
                return False
            seg = self.buf[pos + 1 : pos + 1 + L]
            if L == PKT_LEN and (PKT_MAGIC_NORMAL in seg or PKT_MAGIC_ALERT in seg):
                hit = True
            pos += L + 3
        return hit

    def feed(self, data: bytes) -> list[tuple[bytes, int]]:
        self.buf.extend(data)
        out = []
        while True:
            if not self.synced:
                while len(self.buf) > 0:
                    ok = self._plausible(0)
                    if ok is None:
                        break
                    if ok:
                        self.synced = True
                        break
                    del self.buf[:1]
                if not self.synced:
                    break
            if not self.buf:
                break
            L = self.buf[0]
            if L == 0 or L > MAX_FW_LEN:
                self.synced = False
                self.resyncs += 1
                del self.buf[:1]
                continue
            if len(self.buf) < L + 3:
                break
            payload = bytes(self.buf[1 : 1 + L])
            rssi = self.buf[1 + L]
            rssi = rssi - 256 if rssi > 127 else rssi
            del self.buf[: L + 3]
            out.append((payload, rssi))
        return out


class PacketReassembler:
    """Reassemble CRC16-validated 230-byte FEC packets from RF byte stream (misalignment-resilient)."""

    def __init__(self):
        self.buf = bytearray()
        self.bad_crc = 0

    def _find_magic(self) -> int:
        i0 = self.buf.find(PKT_MAGIC_NORMAL)
        i1 = self.buf.find(PKT_MAGIC_ALERT)
        if i0 < 0:
            return i1
        if i1 < 0:
            return i0
        return min(i0, i1)

    def feed(self, payload: bytes):
        self.buf.extend(payload)
        out = []
        while True:
            i = self._find_magic()
            if i < 0:
                self.buf.clear()
                break
            if len(self.buf) < i + PKT_LEN:
                if i > 0:
                    del self.buf[:i]
                break
            p = parse_fec_packet(self.buf[i : i + PKT_LEN])
            if p is None:
                self.bad_crc += 1
                del self.buf[: i + 1]
                continue
            out.append(p)
            del self.buf[: i + PKT_LEN]
        if len(self.buf) > 4 * PKT_LEN:
            del self.buf[: len(self.buf) - 2 * PKT_LEN]
        return out


def _newer(a: int, b: int) -> bool:
    return 0 < ((a - b) & 0xFFFF) < 0x8000


class BlockAssembler:
    """Collect packets per GOP block; RS-recover upon receiving any k of (k+r) packets and decrypt."""

    def __init__(self, crypto: Crypto):
        self.c = crypto
        self.pend: dict[int, dict] = {}
        self.last_done: int | None = None
        self.st = dict(
            blocks_ok=0,
            blocks_fec=0,
            blocks_lost=0,
            auth_fail=0,
            fillers=0,
            packets=0,
            alert_packets=0,
        )

    def reset(self):
        self.pend.clear()
        self.last_done = None
        for k in self.st:
            self.st[k] = 0

    def feed(self, blk: int, idx: int, k: int, r: int, yolo_alert: bool, payload: bytes):
        self.st["packets"] += 1
        if yolo_alert:
            self.st["alert_packets"] += 1
        if k == 0:
            self.st["fillers"] += 1
            return None
        if self.last_done is not None and not _newer(blk, self.last_done):
            return None
        b = self.pend.setdefault(blk, dict(k=k, r=r, pkts={}))
        if b["k"] != k or b["r"] != r or idx >= k + r:
            return None
        b["pkts"][idx] = payload
        if len(b["pkts"]) < k:
            return None

        data = rs_decode(b["pkts"], k, r)
        used_fec = any(i not in b["pkts"] for i in range(k))
        for o in [o for o in self.pend if o != blk and not _newer(o, blk)]:
            self.st["blocks_lost"] += 1
            del self.pend[o]
        del self.pend[blk]
        self.last_done = blk

        if data is None:
            return None
        recs = self.c.open_block(b"".join(data))
        if recs is None:
            self.st["auth_fail"] += 1
            return None
        self.st["blocks_ok"] += 1
        if used_fec:
            self.st["blocks_fec"] += 1
        return recs
