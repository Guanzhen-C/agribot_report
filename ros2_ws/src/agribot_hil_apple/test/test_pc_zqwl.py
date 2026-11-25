import errno
import socket
from types import SimpleNamespace

import pytest

from agribot_hil_apple import pc_zqwl
from agribot_hil_apple.isobus_can_mux import CAN_FRAME, Frame, packet


def test_cdc_plant_filters_and_transmits_only_its_classic_frames(monkeypatch):
    port, adapter = socket.socketpair()
    port.setblocking(False)
    link = SimpleNamespace(fd=port.fileno(), connect=lambda: True,
                           _write_all=port.sendall, close=lambda send_stop: port.close())
    driver = SimpleNamespace(CanLink=lambda path, bitrate: link,
        encode_can_packet=lambda identifier, data: bytes((0x5a, len(data), 0)) +
            identifier.to_bytes(4, 'big') + data + b'\xa5',
        make_zqwl_channel_control_packet=lambda *_: b'disable')
    monkeypatch.setattr(pc_zqwl, 'load_driver', lambda: driver)
    monkeypatch.setattr(pc_zqwl, 'verify_port', lambda serial: '/test/tty')
    bus = pc_zqwl.PcZqwlSocket('8479A4970539', 1000000, (0x181,), (0x101, 0x102, 0x103))
    zero = bytes(8)
    inbound = packet(Frame(0x181, zero))
    with adapter:
        try:
            adapter.sendall(packet(Frame(0x181, zero, extended=True)) +
                            packet(Frame(0x181, b'short')) +
                            packet(Frame(0x101, zero)) + inbound[:7])
            with pytest.raises(BlockingIOError):
                bus.recv(CAN_FRAME.size)
            adapter.sendall(inbound[7:])
            assert CAN_FRAME.unpack(bus.recv(CAN_FRAME.size)) == (0x181, 8, zero)
            with pytest.raises(ValueError):
                bus.send_frame(0x181, zero)
            bus.send(CAN_FRAME.pack(0x101, 8, zero))
            assert adapter.recv(16) == bytes.fromhex('5a0800000001010000000000000000a5')
            monkeypatch.setattr(pc_zqwl.os, 'write', lambda *_: 2)
            with pytest.raises(OSError, match='short serial write') as failure:
                bus.send_frame(0x101, zero)
            assert failure.value.errno == errno.EIO
        finally:
            bus.close()
        assert adapter.recv(16) == b'disable'


def test_cdc_rejects_a_disconnected_adapter(monkeypatch):
    port, adapter = socket.socketpair()
    with port, adapter:
        link = SimpleNamespace(fd=port.fileno(), connect=lambda: True)
        monkeypatch.setattr(pc_zqwl, 'load_driver', lambda: SimpleNamespace(CanLink=lambda *_a, **_k: link))
        monkeypatch.setattr(pc_zqwl, 'verify_port', lambda serial: '/test/tty')
        bus = pc_zqwl.PcZqwlSocket('8479A4970539', 250000, (0x514,), (0x532,))
        adapter.close()
        with pytest.raises(OSError, match='disconnected'):
            bus.receive_frame()
