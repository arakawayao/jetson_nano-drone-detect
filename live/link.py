"""Windows TCP listener. SSH -R keeps both endpoints on loopback, across the wired interface."""
import hashlib
import io
import json
import secrets
import socket
import subprocess
import tarfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from wire import recv, send, readn, SAMPLES

HERE = Path(__file__).resolve().parent
FILES = ('native.cpp','tracking.hpp','frame_plan.hpp','live/engine.hpp','live/nvdec.hpp','live/node.py',
         'live/fusion.py','live/test_fusion.py','live/wire.py','live/sample.json','live/start.sh',
         'live/local_video.cpp','live/local_node.py')
BOARD = '/home/zxn/nx_multimodal_03/opt_IMo4Y9hY/long_KOYTRIOE'


def archive(token, port):
    output = io.BytesIO()
    with tarfile.open(fileobj=output,mode='w') as tar:
        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o600
            tar.addfile(info,io.BytesIO(data))
        for name in FILES:
            add(name,(HERE.parent/name).read_bytes().replace(b'\r\n',b'\n'))
        add('live/session.json',json.dumps(dict(token=token,remote_port=port)).encode())
    return output.getvalue()


def launch(port, token, log, notify=None):
    remote = 22761
    data = archive(token,remote)
    cmd = ['ssh.exe','-T','-b','169.254.148.99','-o','ConnectTimeout=10',
           '-o','StrictHostKeyChecking=yes','-o','UpdateHostKeys=no','-o','ForwardAgent=no',
           '-o','ExitOnForwardFailure=yes','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3',
           '-R',f'127.0.0.1:{remote}:127.0.0.1:{port}','zxn@169.254.148.100',
           f'set -eu; umask 077; cd {BOARD}; job=$(mktemp -d live_XXXXXXXX); cd "$job"; '
           'tar -xf -; bash live/start.sh 2>&1']
    print('SSH: enter the NX password in this console if prompted. Building in a new directory.',flush=True)
    proc = subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE)

    def transfer():
        try:
            with proc.stdin as stream:
                stream.write(data)
        except BrokenPipeError:
            pass
        with log.open('wb') as f, proc.stdout as out:
            for line in out:
                f.write(line)
                f.flush()
                if notify and line.startswith(b'NX live build:'):
                    notify('build')
                print(line.decode('utf8','replace').rstrip(),flush=True)
    thread = threading.Thread(target=transfer,daemon=True)
    thread.start()
    return proc,thread


@contextmanager
def connect(folder, replay=None, cancel=None, notify=None):
    proc = None
    sock = None
    token = secrets.token_hex(24)
    with socket.socket() as server:
        server.bind(('127.0.0.1',0))
        server.listen(1)
        server.settimeout(.4)
        port = server.getsockname()[1]
        if replay:
            from node import serve
            def mock():
                with socket.create_connection(('127.0.0.1',port)) as client:
                    serve(client,replay,token)
            thread = threading.Thread(target=mock,daemon=True)
            thread.start()
        else:
            proc,thread = launch(port,token,folder/'nx.log',notify)
        try:
            deadline = time.monotonic()+240
            while True:
                if cancel is not None and cancel.is_set():
                    raise InterruptedError('Stopped before NX startup')
                if proc and proc.poll() is not None:
                    raise RuntimeError('NX disconnected before startup. Check SSH and nx.log')
                if time.monotonic() > deadline:
                    raise TimeoutError('Waiting for NX after SSH login')
                try:
                    sock,_ = server.accept()
                    break
                except socket.timeout:
                    continue
            with sock:
                sock.settimeout(15)
                sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
                hello,_,_ = recv(sock)
                if hello['op']!='hello' or not secrets.compare_digest(hello.get('token',''),token):
                    raise RuntimeError('Unexpected client')
                yield sock
        finally:
            if proc:
                if cancel is not None and cancel.is_set() and proc.poll() is None and sock is None:
                    proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=5)
            thread.join(2)
        if proc and proc.returncode:
            raise RuntimeError(f'SSH exited with code {proc.returncode}')


def fetch(sock, folder):
    folder.mkdir(exist_ok=True)
    send(sock,{'op':'samples'})
    for name in SAMPLES:
        meta,_,_ = recv(sock)
        if meta['op']!='file' or meta['name']!=name or not 0 < meta['size'] < 512*1024*1024:
            raise ValueError('Invalid demo file')
        n = meta['size']
        print('Sample:',name,n,'bytes',flush=True)
        tmp = folder/(name+'.part')
        digest = hashlib.sha256()
        with tmp.open('xb') as out:
            while n:
                chunk = readn(sock,min(n,262144))
                digest.update(chunk)
                out.write(chunk)
                n -= len(chunk)
        check,_,_ = recv(sock)
        if check['op']!='digest' or check['sha256']!=digest.hexdigest():
            raise ValueError('Demo transfer checksum failed')
        tmp.rename(folder/name)
