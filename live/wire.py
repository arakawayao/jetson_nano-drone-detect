"""JSON metadata plus up to two negotiated JPEG or Annex B access units."""
import json
import struct

HEADER = struct.Struct('!4sIII')
MAX_JPEG = 4 << 20


def readn(sock, size):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        n = sock.recv_into(view)
        if not n:
            raise EOFError('Connection closed mid-message')
        view = view[n:]
    return bytes(data)


def check(magic, size, left, right):
    if magic != b'NXF1' or not 0 < size <= 131072 or max(left, right) > MAX_JPEG:
        raise ValueError('Invalid message or size')


def send(sock, meta, a=b'', b=b''):
    raw = json.dumps(meta, separators=(',',':'), allow_nan=False).encode()
    sizes = (b'NXF1', len(raw), len(a), len(b))
    check(*sizes)
    sock.sendall(HEADER.pack(*sizes)+raw+a+b)


def recv(sock, with_size=False):
    header = HEADER.unpack(readn(sock, HEADER.size))
    check(*header)
    _, size, left, right = header
    meta = json.loads(readn(sock, size))
    if not isinstance(meta, dict) or 'op' not in meta:
        raise ValueError('Invalid message type')
    result = meta, readn(sock,left), readn(sock,right)
    if with_size:
        return (*result,HEADER.size+size+left+right)
    return result


SAMPLES = ('visible_h264.mp4','infrared_h264.mp4','visible.json','infrared.json')
