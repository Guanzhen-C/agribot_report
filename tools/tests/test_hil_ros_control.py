import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]/'hil'))
from ros_control import Control


@pytest.mark.parametrize('implement,mask,expected', [
    ('sprayer', 3, True), ('sprayer', 4, False), ('sprayer', 1, False),
    ('shredder', 4, True), ('shredder', 3, False), ('shredder', 0, False),
    ('unknown', 7, False)])
def test_readiness_requires_the_installed_implement_channels(implement, mask, expected):
    values = {'/clock': 5., '/fastlivo_rtk/ready': True,
        '/fastlivo_rtk/odometry': [2., 36., .2],
        '/hil/tracked_can/status': {'implement_kind': implement, 'fault': None,
                                    'truth_fresh': True, 'motors_fresh': True, 'feedback_fresh': True,
                                    'drive_lease_fresh': True, 'work_lease_fresh': True},
        '/hil/isobus/events': {'data': bytes([1, 1, mask, 0x91, 0, 0, 0, 0]).hex()}}
    node = SimpleNamespace(car='Car3', fresh=lambda name, *args: values.get(name))
    assert Control.physical_ready(node) is expected
    values['/hil/tracked_can/status']['motors_fresh'] = False
    assert Control.physical_ready(node) is False


@pytest.mark.parametrize('car', ['Car3', 'Car4'])
def test_other_hil_readiness_requires_fresh_native_feedback(car):
    native = {'fault': '', 'feedback_fresh': True, 'truth_fresh': True,
              'motors_fresh': True, 'implement_kind': 'sprayer',
              'drive_lease_fresh': True, 'work_lease_fresh': True}
    values = {'/clock': 5., '/fastlivo_rtk/ready': True,
        '/fastlivo_rtk/odometry': [2., 36., .2], '/odometry/filtered_navsat': [2., 3., .2],
        '/hil/tracked_can/status': native, '/hil_hitch/can/status': native,
        '/hil_hitch/plant_state': [0.]*9,
        '/hil/isobus/events': {'data': bytes([1, 1, 3, 0x91, 0, 0, 0, 0]).hex()},
        '/hil_hitch/isobus/events': {'data': bytes([0x21, 1, 1, 0, 0, 0, 0, 0]).hex()}}
    node = SimpleNamespace(car=car, fresh=lambda name, *args: values.get(name))
    assert Control.physical_ready(node) is True
    native['feedback_fresh'] = False
    assert Control.physical_ready(node) is False
    native.update(feedback_fresh=True, fault='physical TX stalled')
    assert Control.physical_ready(node) is False


@pytest.mark.parametrize('missing', ['drive_lease_fresh', 'work_lease_fresh'])
def test_tracked_requires_recent_forwarded_commands_on_pc(missing):
    status = dict(implement_kind='sprayer', fault='', truth_fresh=True,
                  motors_fresh=True, feedback_fresh=True, drive_lease_fresh=True, work_lease_fresh=True)
    values = {'/clock': 5., '/fastlivo_rtk/ready': True, '/fastlivo_rtk/odometry': [2., 36., .2],
              '/hil/tracked_can/status': status, '/hil/isobus/events': {'data': '0101039100000092'}}
    node = SimpleNamespace(car='Car3', fresh=lambda name, *_: values.get(name))
    assert Control.physical_ready(node) is True
    status[missing] = False
    assert Control.physical_ready(node) is False


@pytest.mark.parametrize('field', ['feedback_fresh', 'truth_fresh', 'command_fresh'])
def test_ackermann_ready_requires_recent_complete_feedback(field):
    status = {'fault': '', 'feedback_fresh': True, 'truth_fresh': True, 'command_fresh': True}
    values = {'/clock': 5., '/fastlivo_rtk/ready': True,
              '/fastlivo_rtk/odometry': [2., 36., .2], '/hil/can/status': status}
    node = SimpleNamespace(car='Car0', fresh=lambda name, *args: values.get(name))
    assert Control.physical_ready(node) is True
    status[field] = False
    assert Control.physical_ready(node) is False


def test_ackermann_pc_cdc_requires_physical_feedback_on_x5(monkeypatch):
    from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue

    monkeypatch.setenv('AGRIBOT_HIL_PC_ZQWL_SERIAL', '8479A4970539')
    values = {'/clock': 5., '/fastlivo_rtk/ready': True,
              '/fastlivo_rtk/odometry': [2., 36., .2],
              '/hil/can/status': dict(truth_fresh=True, command_fresh=True, feedback_fresh=True)}
    node = SimpleNamespace(car='Car0', data={}, fresh=lambda name, *_:
                           values.get(name, node.data.get(name, (0, None))[1]))
    assert Control.physical_ready(node) is False
    status = DiagnosticStatus(name='agribot/chassis_can/ackermann', hardware_id='can0',
        values=[KeyValue(key='can_transport', value='zqwl_cdc'),
                KeyValue(key='feedback_fresh', value='true')])
    Control.receive_chassis_diagnostics(node, DiagnosticArray(status=[status]))
    assert Control.physical_ready(node) is False
    status.hardware_id = '/dev/serial/by-id/usb-ZQWL-CANFD_ZQWL-CANFD_9C7C777C0630-if00'
    Control.receive_chassis_diagnostics(node, DiagnosticArray(status=[status]))
    assert Control.physical_ready(node) is True
    status.values[1].value = 'false'
    Control.receive_chassis_diagnostics(node, DiagnosticArray(status=[status]))
    assert Control.physical_ready(node) is False
