"""Hardware Serial (CC1352R1 v8 @ 921600) and Localhost UDP Simulator Transports."""

from __future__ import annotations

import socket
from typing import Protocol

from FINALE.core.protocol import wrap_fw_record

DEFAULT_BAUD = 921600
DEFAULT_SIM_HOST = "127.0.0.1"
DEFAULT_SIM_PORT = 5500


def list_serial_ports() -> list[tuple[str, str]]:
    """Return [(device, description), ...] across Windows and Linux."""
    try:
        import serial.tools.list_ports
    except ImportError:
        return []
    out = []
    for p in serial.tools.list_ports.comports():
        out.append((p.device, p.description or p.hwid or ""))
    return out


def find_serial_port(explicit: str | None = None, role: str = "TX") -> str:
    """Resolve explicit port ('6' -> 'COM6' on Windows, or '/dev/ttyACM0') or auto-detect CC1352R1."""
    if explicit:
        explicit = explicit.strip()
        if explicit.isdigit():
            return f"COM{explicit}"
        return explicit

    try:
        import serial.tools.list_ports
    except ImportError as exc:
        raise RuntimeError("pyserial not installed: pip install pyserial") from exc

    ports = list(serial.tools.list_ports.comports())
    desc = lambda p: f"{p.description or ''} {p.hwid or ''}"
    keys = (
        ("Application/User UART", "XDS110", "USB", "UART", "ACM")
        if role.upper() == "TX"
        else ("CP210", "Application/User UART", "XDS110", "USB", "UART", "ACM")
    )
    for key in keys:
        cand = [p for p in ports if key.lower() in desc(p).lower()]
        if cand:
            return cand[0].device
    if ports:
        return ports[0].device
    raise RuntimeError("No serial COM/tty port found. Connect CC1352R1 board or specify --port.")


class TxTransport(Protocol):
    def send_packet(self, pkt_230b: bytes) -> bool: ...
    def close(self) -> None: ...
    @property
    def label(self) -> str: ...


class RxTransport(Protocol):
    def read(self, nbytes: int = 2048) -> bytes: ...
    def close(self) -> None: ...
    @property
    def label(self) -> str: ...


class SerialTxTransport:
    """Write raw 230-byte RF packets continuously to CC1352R1 v8 TX firmware over UART."""

    def __init__(self, port: str | None = None, baud: int = DEFAULT_BAUD):
        import serial
        self.port_name = find_serial_port(port, role="TX")
        self.baud = baud
        self._ser = serial.Serial(self.port_name, baud, timeout=1.0, write_timeout=2.0)

    def send_packet(self, pkt_230b: bytes) -> bool:
        self._ser.write(pkt_230b)
        return True

    def close(self) -> None:
        try:
            self._ser.close()
        except Exception:
            pass

    @property
    def label(self) -> str:
        return f"{self.port_name} @ {self.baud}"


class SerialRxTransport:
    """Read CC1352R1 v8 RX firmware stream ([len][payload][RSSI][status]) over UART."""

    def __init__(self, port: str | None = None, baud: int = DEFAULT_BAUD):
        import serial
        self.port_name = find_serial_port(port, role="RX")
        self.baud = baud
        self._ser = serial.Serial(self.port_name, baud, timeout=0.05)

    def read(self, nbytes: int = 2048) -> bytes:
        return self._ser.read(nbytes)

    def close(self) -> None:
        try:
            self._ser.close()
        except Exception:
            pass

    @property
    def label(self) -> str:
        return f"{self.port_name} @ {self.baud}"


class UdpSimTxTransport:
    """Pass 230B packets through ChannelSimulator; wrap survivors in v8 RX firmware framing over UDP."""

    def __init__(self, channel_sim, host: str = DEFAULT_SIM_HOST, port: int = DEFAULT_SIM_PORT):
        self.channel_sim = channel_sim
        self.host = host
        self.port = int(port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send_packet(self, pkt_230b: bytes) -> bool:
        ok, sim_rssi = self.channel_sim.step()
        if not ok:
            return False
        fw_bytes = wrap_fw_record(pkt_230b, rssi_dbm=sim_rssi, status=0)
        self._sock.sendto(fw_bytes, (self.host, self.port))
        return True

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass

    @property
    def label(self) -> str:
        return f"UDP SIM -> {self.host}:{self.port}"


class UdpSimRxTransport:
    """Receive CC1352R1 v8 firmware-framed UDP datagrams from sim_tx.py."""

    def __init__(self, host: str = "0.0.0.0", port: int = DEFAULT_SIM_PORT):
        self.host = host
        self.port = int(port)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.settimeout(0.05)

    def read(self, nbytes: int = 4096) -> bytes:
        try:
            data, _ = self._sock.recvfrom(nbytes)
            return data
        except socket.timeout:
            return b""
        except OSError:
            return b""

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass

    @property
    def label(self) -> str:
        return f"UDP SIM :{self.port}"
