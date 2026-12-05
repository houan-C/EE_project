#!/usr/bin/env python3
"""
field_common.py — 11/29 戶外實測共用的封包格式與解析（field_tx.py、field_rx.py、analyze_field.py 都 import 這支）

為什麼要換格式（相對於 link_test/seq_tx.py）：
    10/16 發現 TX 端以 32 bytes 為單位把 UART 資料交給韌體，開始時若有卡住的位元組，
    RF 封包邊界就會和 Python 寫入的 230 bytes 錯開，舊格式（magic 只在開頭、CRC 蓋整包）
    一錯位整份數據就不能用，只能拔插 TX 板重來。戶外 TX、RX 相隔好幾公里，不可能這樣做。

新格式的做法：
    每個 230 bytes 的測試封包裡放「兩份」32 bytes 的標頭，位置在 0 和 115。
    TX 是連續寫入的位元組流，所以不管 RF 封包從哪個位置切，
    任何連續 230 bytes 的視窗裡一定至少包含一份完整標頭（間隔 115 + 長度 32 <= 230）。
    RX 找到標頭後，用「這份標頭在 TX 位元組流中的位置 - 它在 RF 封包中的位置」
    算出這個 RF 封包是從 TX 位元組流哪裡開始的，再除以 230 四捨五入，得到 RF 封包的編號（slot）。
    錯位時 slot 依然是連續整數，所以掉包序列（loss trace）照樣算得準。

    前提（10/16 實測吻合的韌體行為）：TX 韌體把收到的位元組依序湊滿 230 bytes 發一包，
    約 100 ms 沒新資料就把已收到的部分先發出去。所以 TX 必須「連續送、速率 >= 20 包/秒」，
    中途不能停超過 100 ms，否則會切出短包（短包會被記成 unidentified，不影響其他封包）。

標頭（32 bytes，little-endian）：
    magic     3 B  A7 46 44 ('\\xA7FD')
    half      1 B  0 = 封包內第一份（offset 0），1 = 第二份（offset 115）
    seq       4 B  全域序號（整個 run 從 0 開始，包含暖機與收尾封包）
    seg_id    2 B  段落編號；0xFFFE = 暖機、0xFFFF = 收尾（RX 不列入統計）
    rate      2 B  該段速率（包/秒）
    seg_index 4 B  段落內編號
    seg_total 4 B  該段應送包數
    tx_time   8 B  TX 送出時間（Unix 秒）
    run_id    1 B  每次執行 field_tx.py 隨機產生，用來分開不同次的發送
    n_segs    1 B  這次 run 一共幾個正式段落（RX 用來判斷何時結束）
    crc16     2 B  前 30 bytes 的 CRC-CCITT
"""

import binascii
import struct

PKT_LEN = 230
HALF_OFFSET = 115
MAGIC3 = b'\xA7FD'
HDR_FMT = '<3sBIHHIIdBB'                 # 不含 crc
HDR_BODY_LEN = struct.calcsize(HDR_FMT)  # 30
HDR_LEN = HDR_BODY_LEN + 2               # 32
SEG_WARMUP = 0xFFFE
SEG_TAIL = 0xFFFF

FILL_LEN = HALF_OFFSET - HDR_LEN         # 83
FILL = bytes(((i * 73 + 41) & 0xFF) for i in range(FILL_LEN))
assert MAGIC3 not in FILL
assert 2 * HALF_OFFSET == PKT_LEN
assert HALF_OFFSET + HDR_LEN <= PKT_LEN - 0  # 任何 230 bytes 視窗必含一份完整標頭的條件

MAX_FW_LEN = 240        # RX 韌體回報長度的上限（v8 韌體 MAX_LENGTH）
RAW_CHUNK_HDR = '<dI'   # raw.bin：(收到時間, 長度) + 資料，與 link_test 相同
RAW_CHUNK_HDR_LEN = struct.calcsize(RAW_CHUNK_HDR)


def _crc16(b):
    return binascii.crc_hqx(b, 0xFFFF)


def build_header(half, seq, seg_id, rate, seg_index, seg_total, tx_time, run_id, n_segs):
    body = struct.pack(HDR_FMT, MAGIC3, half, seq, seg_id, rate, seg_index, seg_total,
                       tx_time, run_id, n_segs)
    return body + struct.pack('<H', _crc16(body))


def build_packet(seq, seg_id, rate, seg_index, seg_total, tx_time, run_id, n_segs):
    h0 = build_header(0, seq, seg_id, rate, seg_index, seg_total, tx_time, run_id, n_segs)
    h1 = build_header(1, seq, seg_id, rate, seg_index, seg_total, tx_time, run_id, n_segs)
    pkt = h0 + FILL + h1 + FILL
    assert len(pkt) == PKT_LEN
    return pkt


def find_headers(payload):
    """回傳 payload 裡所有通過 CRC 的完整標頭：[(在 payload 中的位置, dict), ...]"""
    out = []
    start = 0
    while True:
        i = payload.find(MAGIC3, start)
        if i == -1 or i + HDR_LEN > len(payload):
            break
        blk = payload[i:i + HDR_LEN]
        if struct.unpack('<H', blk[-2:])[0] == _crc16(blk[:-2]):
            (_, half, seq, seg_id, rate, seg_index, seg_total, tx_time, run_id,
             n_segs) = struct.unpack(HDR_FMT, blk[:-2])
            if half in (0, 1):
                out.append((i, dict(half=half, seq=seq, seg_id=seg_id, rate=rate,
                                    seg_index=seg_index, seg_total=seg_total,
                                    tx_time=tx_time, run_id=run_id, n_segs=n_segs)))
        start = i + 1
    return out


def identify(payload):
    """
    判斷這個 RF 封包是 TX 位元組流中的第幾個 230-byte 區塊（slot）。
    回傳 (slot, 標頭 dict, offset)；找不到完整標頭時回傳 None。
    offset = 這個 RF 封包起點相對於「對齊位置」偏了幾個 byte（正常應為 0，錯位時是固定值）。
    """
    hs = find_headers(payload)
    if not hs:
        return None
    i, h = hs[0]
    stream_pos = h['seq'] * PKT_LEN + h['half'] * HALF_OFFSET - i
    slot = (stream_pos + PKT_LEN // 2) // PKT_LEN
    offset = stream_pos - slot * PKT_LEN
    return slot, h, offset


class FirmwareStreamParser:
    """
    把 RX 韌體輸出切成一筆一筆的紀錄：[長度 L (1 B)] [內容 (L B)] [RSSI (1 B, 有號)] [狀態 (1 B)]
    （格式依 link_test 10/16 對 v8 韌體的實測。）
    失去同步時，往後找一個「內容裡有合法標頭」的位置重新對齊。
    """

    def __init__(self):
        self.buf = bytearray()
        self.synced = False
        self.skipped_bytes = 0
        self.resyncs = 0
        self.last_offset = None
        self.last_full = False

    def feed(self, data):
        self.buf.extend(data)
        out = []
        while True:
            if not self.synced:
                if not self._try_sync():
                    break
            if len(self.buf) < 1:
                break
            L = self.buf[0]
            if L == 0 or L > MAX_FW_LEN:
                self._lose_sync()
                continue
            if len(self.buf) < L + 3:
                break
            payload = bytes(self.buf[1:1 + L])
            ident = identify(payload)
            if ident is not None:
                # 錯位量只會在「TX 停頓 > 100 ms 切出短包」之後改變；
                # 兩筆完整封包之間錯位量突然變了，代表其實是我們切錯紀錄邊界。
                if (self.last_offset is not None and ident[2] != self.last_offset and
                        L == PKT_LEN and self.last_full):
                    self._lose_sync()
                    continue
                self.last_offset = ident[2]
            self.last_full = (L == PKT_LEN)
            if ident is None:
                # 沒有合法標頭：可能是短包、別人的封包，或我們失去同步了。
                # 用下一筆紀錄的長度位元組判斷：合理就當成一筆無法辨識的紀錄，否則重新對齊。
                if len(self.buf) < L + 4:
                    break
                nxt = self.buf[L + 3]
                if nxt == 0 or nxt > MAX_FW_LEN:
                    self._lose_sync()
                    continue
            rssi = self.buf[1 + L]
            rssi = rssi - 256 if rssi > 127 else rssi
            status = self.buf[2 + L]
            del self.buf[:L + 3]
            out.append((payload, rssi, status, ident))
        return out

    def _try_sync(self):
        # 找 MAGIC3，往前試可能的長度位元組位置（標頭可能在 payload 的 0..L-32）
        search_from = 0
        while True:
            idx = self.buf.find(MAGIC3, search_from)
            if idx == -1:
                keep = MAX_FW_LEN + 3
                if len(self.buf) > keep:
                    self.skipped_bytes += len(self.buf) - keep
                    del self.buf[:len(self.buf) - keep]
                return False
            # 標頭每 115 bytes 就有一份，錯的起點也常常「看起來合法」，所以要求
            # 連續 SYNC_CHAIN 筆紀錄都能辨識、run_id 相同、slot 遞增、錯位量（offset）相同才算對齊成功。
            need_more = False
            for start in range(idx - 1, max(-1, idx - PKT_LEN - 1), -1):
                L = self.buf[start]
                if L == 0 or L > MAX_FW_LEN or idx + HDR_LEN > start + 1 + L:
                    continue
                res = self._check_chain(start)
                if res is None:
                    need_more = True
                    continue
                if res:
                    self.skipped_bytes += start
                    del self.buf[:start]
                    self.synced = True
                    return True
            if need_more:
                return False          # 資料還不夠，等下一批再試
            search_from = idx + 1

    SYNC_CHAIN = 3

    def _check_chain(self, start):
        """True = 從 start 開始連續 SYNC_CHAIN 筆一致；False = 不一致；None = 資料不夠判斷。"""
        pos, prev = start, None
        for _ in range(self.SYNC_CHAIN):
            if len(self.buf) < pos + 1:
                return None
            L = self.buf[pos]
            if L == 0 or L > MAX_FW_LEN:
                return False
            if len(self.buf) < pos + L + 3:
                return None
            a = identify(bytes(self.buf[pos + 1:pos + 1 + L]))
            if a is None:
                return False
            if prev is not None and (a[0] <= prev[0] or a[1]['run_id'] != prev[1]['run_id'] or a[2] != prev[2]):
                return False
            prev = a
            pos += L + 3
        return True

    def _lose_sync(self):
        self.synced = False
        self.last_offset = None
        self.last_full = False
        self.resyncs += 1
        self.skipped_bytes += 1
        del self.buf[:1]


def find_port(explicit, role):
    """role = 'TX' 或 'RX'。RX 優先找 CP210x（自製 RX 板），TX 優先找 LaunchPad。"""
    if explicit:
        explicit = explicit.strip()
        if explicit.isdigit():          # --port 6 → COM6
            explicit = 'COM' + explicit
        return explicit
    import sys
    import serial.tools.list_ports
    ports = list(serial.tools.list_ports.comports())
    desc = lambda p: (p.description or '') + ' ' + (p.hwid or '')
    cp = [p for p in ports if 'CP210' in desc(p)]
    lp = [p for p in ports if 'Application/User UART' in desc(p)]
    xds = [p for p in ports if 'XDS110' in desc(p) and p not in lp]
    order = [cp, lp, xds] if role == 'RX' else [lp, xds, cp]
    for group in order:
        if len(group) == 1:
            return group[0].device
        if len(group) > 1:
            break
    print(f"[錯誤] 無法自動判斷 {role} 板的 COM port，請用 --port 指定。目前的 COM port：")
    for p in ports:
        print(f"  {p.device:8s}  {p.description}")
    sys.exit(1)
