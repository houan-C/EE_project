#!/usr/bin/env python3
"""
h265fec_common.py — v4.1 TX / RX 共用：封包格式、Reed-Solomon 抹除碼（FEC）、區塊組裝、AES-GCM、H.265 NAL 處理。

整體流程（與報告第四章一致）：
  TX：H.265 GOP2 編碼 → 每一組 I+P 為一個區塊 → 每一幀各自 AES-GCM 加密（12 B 標頭 + 28 B 加密開銷）
      → 區塊資料切成 k 個 222 B 資料包 → RS 編碼產生 r 個冗餘包 → 每包加 8 B 標頭成為 230 B，每秒 113 包送出
  RX：韌體紀錄 → 依 8 B 標頭（含 CRC16）找出 230 B 封包 → 收到任意 k 包即可還原區塊
      → AES-GCM 解密並驗證 → H.265 解碼（每個 I 幀都附有參數集，每組 I+P 可獨立解碼）

兩種壓縮模式（報告 4.2、4.4 節）：
  高畫質模式：CRF 34，r = 1
  高流暢模式：CRF 38，r = 2
"""
import binascii
import os
import struct

import numpy as np

# ---------------------------------------------------------------------------
# 系統參數
# ---------------------------------------------------------------------------
PKT_LEN = 230            # 每個 RF 封包（= 每個 FEC 封包）的長度
PKT_HDR_LEN = 8          # FEC 封包標頭
PAY_LEN = PKT_LEN - PKT_HDR_LEN   # 222 B
PPS = 113                # 每秒送出的封包數（11/29 實測設定）
ENC_W = 320              # 編碼寬度；高度依來源比例計算（16:9 → 180）

MODES = [  # 由 '-' 往 '+' 排列
    dict(name='高流暢', name_en='SMOOTH', crf=38, r=2),
    dict(name='高畫質', name_en='QUALITY', crf=34, r=1),
]
DEFAULT_MODE = 0

# 不要加 repeat-headers=0：FFmpeg/PyAV 的 libx265 在沒有 global header 時，會在每個 I 幀前附上 VPS/SPS/PPS，
# 每組 I+P 才能獨立解碼（報告中的每幀大小也是在這個設定下量的）。
X265_PARAMS = 'keyint=2:min-keyint=2:bframes=0:scenecut=0:info=0:log-level=error'

AES_KEY = b'this_is_a_32_byte_secret_key_!!!'   # 與 v4.0.x 相同；正式使用請更換

# ---------------------------------------------------------------------------
# FEC 封包（230 B）
#   magic 1 B (0xC5) | blk 2 B | idx 1 B | k 1 B | r 1 B | crc16 2 B | payload 222 B
#   crc16 = CRC-CCITT(標頭前 6 B + payload)
#   k = 0 代表填充封包（TX 沒資料時也要維持每秒 113 包，避免韌體切出短包、造成錯位改變）
# ---------------------------------------------------------------------------
PKT_MAGIC = 0xC5
_PKT_FMT = '<BHBBB'      # magic, blk, idx, k, r（6 B）


def _crc16(b):
    return binascii.crc_hqx(b, 0xFFFF)


def build_fec_packet(blk, idx, k, r, payload):
    assert len(payload) == PAY_LEN
    h = struct.pack(_PKT_FMT, PKT_MAGIC, blk & 0xFFFF, idx, k, r)
    return h + struct.pack('<H', _crc16(h + payload)) + payload


FILLER_PAYLOAD = bytes(PAY_LEN)


def build_filler(counter):
    return build_fec_packet(counter, 0, 0, 0, FILLER_PAYLOAD)


def parse_fec_packet(pkt):
    """pkt 為 230 B；CRC 正確回傳 (blk, idx, k, r, payload)，否則 None。"""
    if len(pkt) != PKT_LEN or pkt[0] != PKT_MAGIC:
        return None
    h = pkt[:6]
    if struct.unpack('<H', pkt[6:8])[0] != _crc16(bytes(h) + bytes(pkt[8:])):
        return None
    magic, blk, idx, k, r = struct.unpack(_PKT_FMT, h)
    return blk, idx, k, r, bytes(pkt[8:])


# ---------------------------------------------------------------------------
# GF(2^8) 與 Reed-Solomon（Cauchy 系統碼，MDS：任意 k 包即可還原）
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


def gf_mul(a, b):
    if a == 0 or b == 0:
        return 0
    return int(_EXP[_LOG[a] + _LOG[b]])


def gf_inv(a):
    assert a != 0
    return int(_EXP[255 - _LOG[a]])


# 乘法表：MUL[c] 是「乘以 c」的 256 項查表，向量化處理整個封包
MUL = np.zeros((256, 256), np.uint8)
for _c in range(1, 256):
    MUL[_c, 1:] = _EXP[(_LOG[_c] + _LOG[np.arange(1, 256)]) % 255]


def cauchy_row(j, k):
    """第 j 個冗餘包的係數：C[j][i] = 1 / (x_j XOR y_i)，x_j = k + j、y_i = i（兩組數值不重疊）。"""
    return [gf_inv((k + j) ^ i) for i in range(k)]


def rs_encode(data_pkts, r):
    """data_pkts：k 個等長的 bytes。回傳 r 個冗餘包。"""
    k = len(data_pkts)
    assert 1 <= k and k + r <= 256
    D = np.frombuffer(b''.join(data_pkts), np.uint8).reshape(k, -1)
    out = []
    for j in range(r):
        acc = np.zeros(D.shape[1], np.uint8)
        for i, c in enumerate(cauchy_row(j, k)):
            acc ^= MUL[c][D[i]]
        out.append(acc.tobytes())
    return out


def _gf_mat_inv(A):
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


def rs_decode(received, k, r):
    """
    received：{封包編號: bytes}，編號 0..k-1 為資料包、k..k+r-1 為冗餘包。
    收到至少 k 包時回傳 k 個資料包，否則 None。
    """
    if len(received) < k:
        return None
    if all(i in received for i in range(k)):
        return [received[i] for i in range(k)]
    use = sorted(i for i in received if i < k)
    use += sorted(i for i in received if i >= k)[:k - len(use)]
    A = []
    for i in use:
        A.append([1 if c == i else 0 for c in range(k)] if i < k else cauchy_row(i - k, k))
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
# 區塊內容：每幀一筆紀錄（I 幀本身已含 VPS/SPS/PPS）
#   紀錄標頭 12 B：magic 'HV' | type 1 B | mode 1 B | seq 4 B | clen 4 B
#   之後是 clen bytes：nonce 12 B + 密文 + tag 16 B（標頭當作 AAD 一併驗證）
#   → 每幀開銷 12 + 28 = 40 B（報告 4.4 節 k 的公式）
# ---------------------------------------------------------------------------
REC_MAGIC = b'HV'
REC_FMT = '<2sBBII'
REC_HDR_LEN = struct.calcsize(REC_FMT)   # 12
T_I, T_P = 1, 2


class Crypto:
    def __init__(self, key=AES_KEY):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        self.g = AESGCM(key)

    def seal(self, typ, mode, seq, data):
        clen = 12 + len(data) + 16
        hdr = struct.pack(REC_FMT, REC_MAGIC, typ, mode, seq & 0xFFFFFFFF, clen)
        nonce = os.urandom(12)
        return hdr + nonce + self.g.encrypt(nonce, data, hdr)

    def open_block(self, data):
        """解析區塊內容，回傳 [(type, mode, seq, 明文)]；任何一筆驗證失敗就丟掉整個區塊（回傳 None）。"""
        out, pos = [], 0
        while pos + REC_HDR_LEN <= len(data):
            hdr = data[pos:pos + REC_HDR_LEN]
            magic, typ, mode, seq, clen = struct.unpack(REC_FMT, hdr)
            if magic != REC_MAGIC:
                break                      # 後面是補零
            body = data[pos + REC_HDR_LEN:pos + REC_HDR_LEN + clen]
            if len(body) != clen or clen < 28:
                return None
            try:
                pt = self.g.decrypt(body[:12], body[12:], hdr)
            except Exception:
                return None
            out.append((typ, mode, seq, pt))
            pos += REC_HDR_LEN + clen
        return out if out else None


def block_to_packets(blk, records, r):
    """records：已加密的紀錄 bytes 串列。回傳 k + r 個 230 B 封包與 k。"""
    data = b''.join(records)
    k = max(1, -(-len(data) // PAY_LEN))
    assert k + r <= 255, f'區塊太大（k={k}）'
    data += bytes(k * PAY_LEN - len(data))
    dp = [data[i * PAY_LEN:(i + 1) * PAY_LEN] for i in range(k)]
    allp = dp + rs_encode(dp, r)
    return [build_fec_packet(blk, i, k, r, p) for i, p in enumerate(allp)], k


# ---------------------------------------------------------------------------
# H.265 Annex-B NAL 處理（自我測試用）
# ---------------------------------------------------------------------------
def split_nals(buf):
    """回傳 [(nal_type, 含起始碼的 bytes)]。"""
    b = bytes(buf)
    idx = []
    i = 0
    n = len(b)
    while i + 3 <= n:
        if b[i] == 0 and b[i + 1] == 0 and b[i + 2] == 1:
            s = i - 1 if i > 0 and b[i - 1] == 0 else i
            idx.append((s, i + 3))
            i += 3
        else:
            i += 1
    out = []
    for j, (s, h) in enumerate(idx):
        e = idx[j + 1][0] if j + 1 < len(idx) else n
        if h < n:
            out.append(((b[h] >> 1) & 0x3F, b[s:e]))
    return out


# ---------------------------------------------------------------------------
# RX：韌體紀錄解析與 230 B 封包重組
# ---------------------------------------------------------------------------
MAX_FW_LEN = 240


class FirmwareParser:
    """
    RX 韌體輸出：[長度 L] [內容 L B] [RSSI 1 B（有號）] [狀態 1 B]（v8 韌體，與 11_29_test 相同）。
    失去同步時往後找：連續 3 筆長度合理、且至少一筆內容含 FEC 封包標頭。
    """

    def __init__(self):
        self.buf = bytearray()
        self.synced = False
        self.resyncs = 0

    def _plausible(self, pos, depth=3):
        hit = False
        for _ in range(depth):
            if pos >= len(self.buf):
                return None
            L = self.buf[pos]
            if L == 0 or L > MAX_FW_LEN:
                return False
            if len(self.buf) < pos + L + 3:
                return None
            if PKT_MAGIC in self.buf[pos + 1:pos + 1 + L]:
                hit = True
            pos += L + 3
        return hit

    def feed(self, data):
        self.buf.extend(data)
        out = []
        while True:
            if not self.synced:
                ok = None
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
            payload = bytes(self.buf[1:1 + L])
            rssi = self.buf[1 + L]
            rssi = rssi - 256 if rssi > 127 else rssi
            del self.buf[:L + 3]
            out.append((payload, rssi))
        return out


class PacketReassembler:
    """
    把 RF 封包內容接成位元組流，找出通過 CRC16 的 230 B FEC 封包。
    RF 封包邊界和 230 B 對齊時，掉一個 RF 封包 = 掉一個 FEC 封包；
    若韌體造成錯位，掉一個 RF 封包會毀掉兩個 FEC 封包（仍可正確運作，只是損失較多）。
    """

    def __init__(self):
        self.buf = bytearray()
        self.bad_crc = 0

    def feed(self, payload):
        self.buf.extend(payload)
        out = []
        while True:
            i = self.buf.find(bytes([PKT_MAGIC]))
            if i < 0:
                self.buf.clear()
                break
            if len(self.buf) < i + PKT_LEN:
                if i > 0:
                    del self.buf[:i]
                break
            p = parse_fec_packet(self.buf[i:i + PKT_LEN])
            if p is None:
                self.bad_crc += 1
                del self.buf[:i + 1]
                continue
            out.append(p)
            del self.buf[:i + PKT_LEN]
        if len(self.buf) > 4 * PKT_LEN:
            del self.buf[:len(self.buf) - 2 * PKT_LEN]
        return out


def _newer(a, b):
    """16-bit 區塊編號：a 是否比 b 新。"""
    return 0 < ((a - b) & 0xFFFF) < 0x8000


class BlockAssembler:
    """收集同一區塊的封包；收滿 k 包就 RS 還原並解密。"""

    def __init__(self, crypto):
        self.c = crypto
        self.pend = {}            # blk -> dict(k, r, pkts{idx: payload})
        self.last_done = None
        self.st = dict(blocks_ok=0, blocks_fec=0, blocks_lost=0, auth_fail=0, fillers=0, packets=0)

    def feed(self, blk, idx, k, r, payload):
        self.st['packets'] += 1
        if k == 0:
            self.st['fillers'] += 1
            return None
        if self.last_done is not None and not _newer(blk, self.last_done):
            return None
        b = self.pend.setdefault(blk, dict(k=k, r=r, pkts={}))
        if b['k'] != k or b['r'] != r or idx >= k + r:
            return None
        b['pkts'][idx] = payload
        if len(b['pkts']) < k:
            return None
        data = rs_decode(b['pkts'], k, r)
        used_fec = any(i not in b['pkts'] for i in range(k))
        # 比這個區塊舊、收到部分封包但沒收齊的都算遺失（完全沒收到的區塊不會出現在這裡）
        for o in [o for o in self.pend if o != blk and not _newer(o, blk)]:
            self.st['blocks_lost'] += 1
            del self.pend[o]
        del self.pend[blk]
        self.last_done = blk
        recs = self.c.open_block(b''.join(data))
        if recs is None:
            self.st['auth_fail'] += 1
            return None
        self.st['blocks_ok'] += 1
        if used_fec:
            self.st['blocks_fec'] += 1
        return recs
