"""Single physical USB owner for legacy tracked drive and 29-bit ISOBUS frames."""
import argparse
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import select
import signal
import socket
import struct
import sys
import time


CAN_FRAME = struct.Struct('=IB3x8s')
EFF = 0x80000000
STATUS_PACKET_SIZES = {0xfe: 32, 0xff: 17}
BENCH_USB_PRODUCTS = {'966960660237': '0105', '9C7C777C0630': '0100'}
DEFAULT_SERIAL = '9C7C777C0630'
CLIENT_NAME = bytes.fromhex('610ae0ff008200a0')
GATEWAY_NAME = bytes.fromhex('620ae0ff008200a0')
ALLOWED_PGNS = {0xea00, 0xee00, 0xef00, 0xec00, 0xeb00, 0xc800, 0xc700,
                0xff50, 0xff52, 0xff53, 0xff54, 0xff60, 0xff61}


@dataclass(frozen=True)
class Frame:
    identifier: int
    data: bytes
    extended: bool = False

    def __post_init__(self):
        if not 0 <= self.identifier <= (0x1fffffff if self.extended else 0x7ff):
            raise ValueError('Invalid CAN identifier')
        if not 0 <= len(self.data) <= 8:
            raise ValueError('Only classic CAN is permitted')


def pgn(identifier):
    result = (identifier >> 8) & 0x3ffff
    return result & 0x3ff00 if ((identifier >> 16) & 255) < 240 else result


def packet(frame):
    # Manufacturer CDC protocol: byte2 bit2=extended, bit6=single-shot send.
    return bytes((0x5a, len(frame.data), 0x40 | (4 if frame.extended else 0))) + \
        frame.identifier.to_bytes(4, 'big') + frame.data + b'\xa5'


def allowed(frame, outbound):
    if frame.extended:
        return pgn(frame.identifier) in ALLOWED_PGNS
    return frame.identifier in ({0x514} if outbound else {0x532, 0x533, 0x534}) and len(frame.data) == 8


class AddressClaimRetry:
    """Recover from a handshake lost while the physical gateways open their channels."""

    def __init__(self):
        self.client = None
        self.gateway_address = None
        self.next_retry = 0.
        self.complete = False

    def observe(self, frame, now, outbound):
        if not frame.extended:
            return
        group, source = pgn(frame.identifier), frame.identifier & 0xff
        if group == 0xee00 and len(frame.data) == 8:
            if outbound and frame.data == CLIENT_NAME:
                self.client = frame if source < 0xfe else None
                self.next_retry = now + 1.
            elif not outbound:
                if frame.data == GATEWAY_NAME:
                    self.gateway_address = source if source < 0xfe else None
                elif source == self.gateway_address:
                    self.gateway_address = None
                if (self.client is not None and source == (self.client.identifier & 0xff) and
                        frame.data != CLIENT_NAME):
                    self.client = None
        if not outbound and group == 0xff60 and source == self.gateway_address:
            data = frame.data
            check = 0
            for byte in data:
                check ^= byte
            if len(data) == 8 and not check and data[:2] == b'\x01\x01' and data[3] == source:
                self.complete = True

    def due(self, now):
        if self.complete or self.client is None or now < self.next_retry:
            return ()
        self.next_retry = now + 1.
        source = self.client.identifier & 0xff
        # Repeat only the actual stack announcement and the ISO Request for PGN EE00.
        return self.client, Frame(0x18eaff00 | source, b'\x00\xee\x00', True)


class Decoder:
    def __init__(self):
        self.buffer = bytearray()
        self.invalid = 0

    def feed(self, chunk):
        self.buffer.extend(chunk)
        if len(self.buffer) > 65536:
            raise ValueError('Unbounded CDC input')
        frames = []
        while self.buffer:
            if self.buffer[0] != 0x5a:
                del self.buffer[0]
                continue
            if len(self.buffer) < 2:
                break
            length = self.buffer[1]
            if length in STATUS_PACKET_SIZES:
                size = STATUS_PACKET_SIZES[length]
                if len(self.buffer) < size:
                    break
                if self.buffer[size - 1] != 0xa5:
                    del self.buffer[0]; self.invalid += 1
                else:
                    del self.buffer[:size]
                continue
            if length > 8:
                del self.buffer[0]; self.invalid += 1
                continue
            if len(self.buffer) < length + 8:
                break
            raw = bytes(self.buffer[:length + 8])
            if raw[-1] != 0xa5:
                del self.buffer[0]; self.invalid += 1
                continue
            del self.buffer[:length + 8]
            # Only channel0 classic data frames; no RTR, FD or reserved flag.
            if raw[2] & 0xbb or raw[3] & 0xe0:
                self.invalid += 1
                continue
            try:
                frames.append(Frame(int.from_bytes(raw[3:7], 'big'), raw[7:-1], bool(raw[2] & 4)))
            except ValueError:
                self.invalid += 1
        return frames


def open_virtual(name):
    links = json.loads(__import__('subprocess').check_output(['ip', '-j', '-d', 'link', 'show', name]))
    if len(links) != 1 or links[0]['linkinfo']['info_kind'] != 'vcan' or 'UP' not in links[0]['flags']:
        raise ValueError('The internal interface must be an UP virtual CAN, never a physical output')
    bus = socket.socket(socket.PF_CAN, socket.SOCK_RAW | socket.SOCK_NONBLOCK, socket.CAN_RAW)
    bus.bind((name,))
    return bus


def open_zqwl(port, serial):
    import os
    device = (Path('/sys/class/tty')/Path(port).resolve().name/'device').resolve()
    usb = next((item for item in (device, *device.parents) if (item/'idVendor').is_file()), None)
    if usb is None or (usb/'serial').read_text().strip() != serial or \
            (usb/'idVendor').read_text().strip() != '3562' or (usb/'idProduct').read_text().strip() != BENCH_USB_PRODUCTS.get(serial):
        raise ValueError('Unexpected physical USB-CAN identity')
    from ament_index_python.packages import get_package_prefix
    module_path = Path(get_package_prefix('agribot_hardware_bringup'))/'lib/agribot_hardware_bringup/wheeltec_car_gui.py'
    spec = importlib.util.spec_from_file_location('hil_shared_zqwl_driver', module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    link = module.CanLink(port, bitrate=250000, command_id=0x514, telemetry_ids={0x532, 0x533, 0x534})
    if not link.connect():
        raise RuntimeError(link.last_error)
    os.set_blocking(link.fd, False)
    return link, module


def main():
    import os
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interface', default='vcan73')
    parser.add_argument('--port')
    parser.add_argument('--serial', choices=BENCH_USB_PRODUCTS, default=DEFAULT_SERIAL)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.port = args.port or f'/dev/serial/by-id/usb-ZQWL-CANFD_ZQWL-CANFD_{args.serial}-if00'
    if args.output.exists():
        raise FileExistsError(args.output)
    bus = open_virtual(args.interface)
    link, driver = open_zqwl(args.port, args.serial)
    decoder = Decoder()
    claims = AddressClaimRetry()
    running = True

    def stop(*_):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop); signal.signal(signal.SIGTERM, stop)
    start = time.monotonic()
    report = dict(scope='Single real ZQWL CDC owner; internal vcan is not a CAN bypass',
                  port=args.port, serial=args.serial, bitrate=250000,
                  sent=[], received=[], address_claim_retries=0, blocked=0, errors=[])

    def send(frame):
        link._write_all(packet(frame))
        report['sent'].append([time.monotonic()-start, frame.identifier, frame.extended, frame.data.hex()])

    print(json.dumps(dict(ready=True, interface=args.interface, physical_serial=args.serial)), flush=True)
    try:
        while running:
            readable, _, _ = select.select([bus, link.fd], [], [], .02)
            if link.fd in readable:
                raw = os.read(link.fd, 4096)
                if not raw:
                    raise OSError('USB-CAN disconnected')
                for frame in decoder.feed(raw):
                    if not allowed(frame, False):
                        report['blocked'] += 1
                        continue
                    claims.observe(frame, time.monotonic(), outbound=False)
                    bus.send(CAN_FRAME.pack(frame.identifier | (EFF if frame.extended else 0),
                                            len(frame.data), frame.data.ljust(8, b'\0')))
                    report['received'].append([time.monotonic()-start, frame.identifier,
                                                frame.extended, frame.data.hex()])
            if bus in readable:
                for _ in range(64):
                    try:
                        raw = bus.recv(CAN_FRAME.size)
                    except BlockingIOError:
                        break
                    identifier, length, data = CAN_FRAME.unpack(raw)
                    if identifier & 0x60000000 or length > 8:
                        report['blocked'] += 1
                        continue
                    frame = Frame(identifier & 0x1fffffff, data[:length], bool(identifier & EFF))
                    if not allowed(frame, True):
                        report['blocked'] += 1
                        continue
                    claims.observe(frame, time.monotonic(), outbound=True)
                    send(frame)
            retry = claims.due(time.monotonic())
            if retry:
                report['address_claim_retries'] += 1
                for frame in retry:
                    send(frame)
    except BaseException as error:
        report['errors'].append(str(error))
        raise
    finally:
        report.update(wall_seconds=time.monotonic()-start, decoder_invalid=decoder.invalid)
        try:
            link._write_all(driver.make_zqwl_channel_control_packet(False, False))
        except OSError as error:
            report['errors'].append('Channel disable after disconnect: '+str(error))
        finally:
            try:
                link.close(send_stop=False)
            finally:
                bus.close()
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
