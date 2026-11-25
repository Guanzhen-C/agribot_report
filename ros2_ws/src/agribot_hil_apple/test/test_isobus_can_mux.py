import pytest

from agribot_hil_apple.isobus_can_mux import AddressClaimRetry, CLIENT_NAME, GATEWAY_NAME, Decoder, Frame, allowed, packet, pgn


def test_manufacturer_extended_data_layout():
    frame = Frame(0x18eeff90, bytes.fromhex('123456789abcdef0'), True)
    assert packet(frame).hex() == '5a084418eeff90123456789abcdef0a5'
    decoder = Decoder()
    raw = packet(frame)
    assert decoder.feed(raw[:6]) == []
    assert decoder.feed(raw[6:]) == [frame]


def test_drive_and_isobus_coexist_without_identifier_truncation():
    drive = Frame(0x514, bytes(8))
    claim = Frame(0x18eeff90, bytes(8), True)
    request = Frame(0x18ea9190, bytes.fromhex('00ee00'), True)
    decoder = Decoder()
    assert decoder.feed(packet(drive) + packet(claim) + packet(request)) == [drive, claim, request]
    assert allowed(drive, True) and allowed(claim, True) and allowed(request, True)
    assert pgn(0x18ef9190) == 0xef00
    assert pgn(0x18ff5291) == 0xff52
    assert not allowed(Frame(0x580, bytes(8)), True)
    assert not allowed(drive, False)
    assert allowed(Frame(0x532, bytes(8)), False)


def test_fd_remote_and_wrong_channel_are_not_farm_commands():
    frame = packet(Frame(0x18ef9190, bytes(8), True))
    for position, mask in ((2, 1), (2, 2), (2, 8), (2, 128), (3, 128)):
        malformed = bytearray(frame); malformed[position] |= mask
        decoder = Decoder()
        assert decoder.feed(malformed) == [] and decoder.invalid == 1


def test_status_and_resynchronization():
    heartbeat = bytes((0x5a, 0xfe)) + bytes(29) + b'\xa5'
    frame = Frame(0x533, bytes(8))
    decoder = Decoder()
    assert decoder.feed(b'garbage' + heartbeat + packet(frame)) == [frame]
    with pytest.raises(ValueError):
        Frame(0x1800, bytes(8))


def test_short_status_from_pc_adapter_preserves_the_following_can_frame():
    heartbeat = bytes.fromhex('5aff00030000000000002c0700110000a5')
    frame = Frame(0x514, bytes(7) + b'\xa5')
    decoder = Decoder()
    assert decoder.feed(heartbeat[:13]) == []
    assert decoder.feed(heartbeat[13:] + packet(frame)) == [frame]
    assert decoder.invalid == 0


def test_retries_a_lost_claim_until_authenticated_gateway_is_ready():
    retry = AddressClaimRetry()
    client = Frame(0x18eeff90, CLIENT_NAME, True)
    gateway = Frame(0x18eeff91, GATEWAY_NAME, True)
    ready = Frame(0x18ff6091, bytes.fromhex('0101039100000092'), True)
    assert retry.due(10.) == ()
    retry.observe(client, 1., outbound=True)
    retry.observe(client, 1., outbound=False)  # Local CAN echo is not an address conflict.
    assert retry.due(1.99) == ()
    assert retry.due(2.) == (client, Frame(0x18eaff90, b'\x00\xee\x00', True))
    retry.observe(ready, 2.1, outbound=False)
    assert retry.due(2.99) == ()
    assert len(retry.due(3.)) == 2  # A status packet alone does not prove the identity.
    retry.observe(gateway, 3.1, outbound=False)
    retry.observe(ready, 3.2, outbound=False)
    assert retry.due(4.) == ()


def test_claim_retry_respects_conflicts_and_does_not_replay_work_commands():
    retry = AddressClaimRetry()
    retry.observe(Frame(0x18ef9190, bytes(8), True), 0., outbound=True)
    assert retry.due(5.) == ()
    retry.observe(Frame(0x18eeff90, CLIENT_NAME, True), 1., outbound=True)
    retry.observe(Frame(0x18eeff90, GATEWAY_NAME, True), 1.5, outbound=False)
    assert retry.due(3.) == ()
