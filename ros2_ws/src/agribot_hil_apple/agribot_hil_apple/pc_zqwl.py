"""Serial-bound ZQWL transport for the isolated PC HIL plant."""
from collections import deque
import errno
import os
from pathlib import Path
import re
import select

from .isobus_can_mux import CAN_FRAME, Decoder


SERIAL_ENV = 'AGRIBOT_HIL_PC_ZQWL_SERIAL'


def verify_port(serial):
    if not re.fullmatch(r'[0-9A-F]{12}', serial):
        raise ValueError('Invalid PC HIL ZQWL serial')
    port = Path('/dev/serial/by-id')/f'usb-ZQWL-CANFD_ZQWL-CANFD_{serial}-if00'
    tty = port.resolve(strict=True)
    device = (Path('/sys/class/tty')/tty.name/'device').resolve(strict=True)
    usb = next((p for p in device.parents if (p/'idVendor').is_file()), None)
    if ((device/'driver').resolve(strict=True).name != 'cdc_acm' or usb is None or
            tuple((usb/key).read_text().strip() for key in ('idVendor', 'idProduct', 'serial'))
            != ('3562', '0100', serial)):
        raise ValueError('Unexpected physical PC HIL ZQWL USB-CAN identity')
    if not os.access(port, os.R_OK | os.W_OK):
        raise PermissionError(f'PC HIL user requires read/write access to {port}')
    return port


def load_driver():
    import importlib.util
    import sys
    from ament_index_python.packages import get_package_prefix

    path = (Path(get_package_prefix('agribot_hardware_bringup'))/'lib'/
            'agribot_hardware_bringup/wheeltec_car_gui.py')
    spec = importlib.util.spec_from_file_location('hil_pc_zqwl_driver', path)
    driver = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = driver
    spec.loader.exec_module(driver)
    return driver


class PcZqwlSocket:
    """Carry only the plant's standard eight-byte CAN frames over CDC."""

    def __init__(self, serial, bitrate, receive_ids, send_ids):
        port = verify_port(serial)
        self.receive_ids, self.send_ids = set(receive_ids), set(send_ids)
        self.driver = load_driver()
        self.link = self.driver.CanLink(str(port), bitrate=bitrate)
        self.decoder, self.pending = Decoder(), deque()
        if not self.link.connect():
            raise OSError(errno.EIO, f'Cannot start PC HIL ZQWL {serial}: {self.link.last_error}')
        self.poll = select.poll()
        self.poll.register(self.link.fd, select.POLLERR | select.POLLHUP | select.POLLNVAL)
        print(f'PC HIL ZQWL CDC {serial} opened at {bitrate} bit/s', flush=True)

    def check(self):
        if self.poll.poll(0):
            raise OSError(errno.EIO, 'PC HIL ZQWL USB-CAN disconnected')

    def send_frame(self, identifier, data):
        if identifier not in self.send_ids or len(data) != 8:
            raise ValueError('Unexpected PC HIL ZQWL output frame')
        packet = self.driver.encode_can_packet(identifier, data)
        try:
            if os.write(self.link.fd, packet) != len(packet):
                raise OSError(errno.EIO, 'short serial write')
        except OSError as error:
            # A partial serial write cannot be treated as a retryable CAN enqueue.
            raise OSError(errno.EIO, f'PC HIL ZQWL write failed: {error}') from error

    def receive_frame(self):
        self.check()
        if not self.pending:
            try:
                raw = os.read(self.link.fd, 4096)
            except BlockingIOError:
                return None
            if not raw:
                raise OSError(errno.EIO, 'PC HIL ZQWL USB-CAN disconnected')
            self.pending.extend((frame.identifier, frame.data) for frame in self.decoder.feed(raw)
                                if not frame.extended and len(frame.data) == 8
                                and frame.identifier in self.receive_ids)
        return self.pending.popleft() if self.pending else None

    def send(self, raw):
        identifier, length, data = CAN_FRAME.unpack(raw)
        if length != 8:
            raise ValueError('Expected eight bytes in the PC HIL ZQWL output frame')
        self.send_frame(identifier, data)

    def recv(self, _size):
        frame = self.receive_frame()
        if frame is None:
            raise BlockingIOError(errno.EAGAIN, 'No PC HIL CAN frame available')
        return CAN_FRAME.pack(frame[0], 8, frame[1])

    def close(self):
        try:
            if self.link.fd is not None:
                self.link._write_all(self.driver.make_zqwl_channel_control_packet(False, False))
        except (OSError, RuntimeError):
            pass
        finally:
            self.link.close(send_stop=False)


def open_configured(bitrate, receive_ids, send_ids):
    serial = os.environ.get(SERIAL_ENV)
    return PcZqwlSocket(serial, bitrate, receive_ids, send_ids) if serial else None


if __name__ == '__main__':
    print(verify_port(os.environ[SERIAL_ENV]))
    load_driver()
