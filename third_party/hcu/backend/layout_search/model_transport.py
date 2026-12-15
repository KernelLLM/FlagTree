"""Bounded private control frames for the persistent TTGIR worker."""
import json
import struct

from .budget import remaining
from .contracts import ContractError

MAX_FRAME = 1 << 20


def _read_exact(sock, size, deadline=None):
    value = bytearray()
    while len(value) < size:
        if deadline is not None:sock.settimeout(remaining(deadline))
        block = sock.recv(size - len(value))
        if not block: raise EOFError('TTGIR control channel closed')
        value.extend(block)
    return bytes(value)


def send_frame(sock, value, *, deadline=None):
    data = json.dumps(value, separators=(',', ':'), allow_nan=False).encode()
    if len(data) > MAX_FRAME: raise ContractError('Oversized TTGIR control frame')
    if deadline is not None:sock.settimeout(remaining(deadline))
    sock.sendall(struct.pack('!Q', len(data)) + data)


def receive_frame(sock, *, deadline=None):
    size = struct.unpack('!Q', _read_exact(sock, 8, deadline))[0]
    if size > MAX_FRAME: raise ContractError('Oversized TTGIR control frame')
    return json.loads(_read_exact(sock, size, deadline))
