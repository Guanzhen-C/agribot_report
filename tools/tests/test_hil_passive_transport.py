"""Keep passive ROS recording available without claiming a second CAN capture."""
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest


SCRIPT = (Path(__file__).resolve().parents[2] /
          'docs/deliverables/20261116_hil_retest/passive_profiles.py')


@pytest.mark.parametrize('serial', ['8479A4970539', None])
def test_ros_observer_selects_only_the_configured_capture_backend(tmp_path, monkeypatch, serial):
    if serial:
        monkeypatch.setenv('AGRIBOT_HIL_PC_ZQWL_SERIAL', serial)
    else:
        monkeypatch.delenv('AGRIBOT_HIL_PC_ZQWL_SERIAL', raising=False)
    state = tmp_path/'.local/hil/state.json'
    state.parent.mkdir(parents=True)
    state.write_text(json.dumps(dict(run_id='fixture', phase='running')))
    output = tmp_path/'observer'
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), '--root', str(tmp_path), '--run', 'fixture',
                                      '--profile', 'tractor_cvt', '--output', str(output)])

    def finish(node, timeout_sec):
        state.write_text(json.dumps(dict(run_id='fixture', phase='completed')))

    main = runpy.run_path(str(SCRIPT))['main']
    bus = Mock()
    bus.recv.side_effect = BlockingIOError
    raw_socket = MagicMock()
    raw_socket.return_value.__enter__.return_value = bus
    main.__globals__.update(Node=Mock(), rclpy=SimpleNamespace(init=Mock(), spin_once=finish,
                            try_shutdown=Mock()), socket=SimpleNamespace(socket=raw_socket,
                            PF_CAN=29, SOCK_RAW=3, SOCK_NONBLOCK=2048, CAN_RAW=1))
    main()
    record = json.loads((output/'independent.json').read_text())
    assert record['terminal_state']['phase'] == 'completed'
    if serial:
        raw_socket.assert_not_called()
        assert record['pc_zqwl_serial'] == serial
        assert not (output/'native-can.jsonl').exists()
    else:
        bus.bind.assert_called_once_with(('can0',))
        assert (output/'native-can.jsonl').is_file()
