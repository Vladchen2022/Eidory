"""Pass one short-lived preview URL to Google Lens in the user's browser."""
from __future__ import annotations

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import secrets
import selectors
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock, Thread, Timer
import time
from urllib.parse import urlencode

import requests


_HOST = 'free.pinggy.io'
# Published at https://pinggy.io/help/ and verified against the observed key.
_HOST_KEY = (
    'AAAAB3NzaC1yc2EAAAADAQABAAACAQDF0YJigZJU62vn4rsKGRjIRTtMe/suc3d4YDe0iIvFzLMuaN78oxhWn9Uqefe1gN++dYVssspsgsvTXTTBcxxo3WoFeNr1z/+osJ45+Yxoa0pbaJdAwbr8CqjDa96r9/AhAXHoKncAByEOSiXfdWCXf84YC+Hu48/gZOqSZ3VqPz+nNGFByJcqYJ+jSELSqCNWVLWFxx7vH270Kymw2XkdOW47zzDNO7X4uByxHfaZMgI6phoaNglGizM0VNMQPL5GbspVGejFQE85QJbX3oF8vuCYnM+OMkwopHG+muh6Tro8+fm6G/fcmu34YJNbU3oaTdW1YPqvcKFX1AuIY9CA5lLZR9A1rOJ+fd4JEYaoTxwUN2ZPcrf7JEnvHmcV9hmupTSllJzLk4smDpl5PSknDm68/h/z/ZmaDlunGsHnn397fwCwS7sO9Q1yIuZ+Bri0td7+N2EK1mvM/qsnrSauOymcmqYVy6TLiejHdoVl8+lKqatkTxyFf/3MP8ylCKSoP0SJZratcU1n+0EciG+IjEzdPZ/1tuJZhBWqOUbYfUl+WgovH+J+AQKtoNzPP+fLtLNcmLEhx99N2y5l7A8IOlyy41Minq4N7V5X8Q7QHhEoocatNNn5JRYe/25P9aQelF0ItMD0PEmf8rIHWMqbwnwQ8pVVdDhE6mwhDskBIw=='
)
_RELAY_URL = re.compile(rb'https://[a-z0-9-]+\.(?:free\.pinggy\.net|run\.pinggy-free\.link)(?=\s|$)')
_START_TIMEOUT = 14
_LINK_LIFETIME = 120


def google_lens_url(image_url: str) -> str:
    return 'https://lens.google.com/uploadbyurl?' + urlencode({'url': image_url})


def _serve_preview(upload, path, expires):
    class PreviewRequest(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_HEAD(self):
            self._send_preview(False)

        def do_GET(self):
            self._send_preview(True)

        def _send_preview(self, body):
            if self.path != path or time.monotonic() >= expires:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(upload)))
            self.send_header('Cache-Control', 'private, no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            if body:
                try:
                    self.wfile.write(upload)
                except (BrokenPipeError, ConnectionResetError):
                    pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), PreviewRequest)
    Thread(target=server.serve_forever, kwargs={'poll_interval': .1},
           name='lens-preview-http', daemon=True).start()
    return server


class BrowserImageSearch:
    def __init__(self, upload: bytes, cancelled=lambda: False):
        self._scratch = TemporaryDirectory(prefix='eidory-lens-')
        self._lock = Lock()
        self._closed = False
        self._server = self._ssh = self._timer = None
        self._expires = time.monotonic() + _LINK_LIFETIME
        self.image_url = ''
        path = '/' + secrets.token_urlsafe(24) + '.jpg'
        try:
            self._server = _serve_preview(upload, path, self._expires)
            self._ssh = self._start_tunnel(self._server.server_port)
            deadline = time.monotonic() + _START_TIMEOUT
            origin = self._read_tunnel_origin(deadline, cancelled)
            self.image_url = origin + path
            self._verify_preview(upload, deadline, cancelled)
            self._timer = Timer(max(0, self._expires - time.monotonic()), self.close)
            self._timer.daemon = True
            self._timer.start()
        except (OSError, subprocess.SubprocessError):
            self.close()
            raise ValueError('无法启动临时图片连接，请检查网络后重试。') from None
        except (Exception, KeyboardInterrupt):
            self.close()
            raise

    @property
    def url(self):
        return google_lens_url(self.image_url)

    def _start_tunnel(self, port):
        directory = Path(self._scratch.name)
        key = directory / 'session-key'
        known_hosts = directory / 'known_hosts'
        known_hosts.write_text(f'[{_HOST}]:443 ssh-rsa {_HOST_KEY}\n', encoding='ascii')
        subprocess.run(
            ['/usr/bin/ssh-keygen', '-q', '-t', 'ed25519', '-N', '', '-f', str(key)],
            check=True, timeout=3, stdin=subprocess.DEVNULL, capture_output=True,
        )
        return subprocess.Popen(
            ['/usr/bin/ssh', '-F', '/dev/null', '-T', '-p', '443',
             '-o', 'ConnectTimeout=7', '-o', 'BatchMode=yes',
             '-o', 'IdentityAgent=none', '-o', 'IdentitiesOnly=yes', '-i', str(key),
             '-o', 'StrictHostKeyChecking=yes', '-o', f'UserKnownHostsFile={known_hosts}',
             '-o', 'GlobalKnownHostsFile=/dev/null', '-o', 'ExitOnForwardFailure=yes',
             '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=2',
             '-R', f'0:127.0.0.1:{port}', '-l', 'eidory', _HOST],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0,
        )

    def _read_tunnel_origin(self, deadline, cancelled):
        with selectors.DefaultSelector() as selector:
            selector.register(self._ssh.stdout, selectors.EVENT_READ)
            output = b''
            while time.monotonic() < deadline and not cancelled():
                if not selector.select(.2):
                    continue
                data = self._ssh.stdout.read(4096)
                if not data:
                    break
                output = (output + data)[-16384:]
                if match := _RELAY_URL.search(output):
                    return match.group().decode('ascii')
        if cancelled():
            raise InterruptedError()
        raise ValueError('无法建立临时图片连接，请检查网络后重试。')

    def _verify_preview(self, upload, deadline, cancelled):
        expected = hashlib.sha256(upload).digest()
        while time.monotonic() < deadline and not cancelled():
            try:
                remaining = max(.1, deadline - time.monotonic())
                with requests.get(self.image_url, timeout=min(2, remaining), stream=True,
                                  allow_redirects=False) as response:
                    if (response.status_code == 200
                            and response.headers.get('Content-Type', '').split(';', 1)[0].strip() == 'image/jpeg'):
                        # Also rejects placeholder pages that arrive with HTTP 200.
                        total, observed = 0, hashlib.sha256()
                        for chunk in response.iter_content(65536):
                            total += len(chunk)
                            if total > len(upload) or time.monotonic() >= deadline or cancelled():
                                break
                            observed.update(chunk)
                        if total == len(upload) and observed.digest() == expected:
                            return
            except (requests.RequestException, OSError):
                pass
            time.sleep(.2)
        if cancelled():
            raise InterruptedError()
        raise ValueError('临时图片网址未能访问，请检查网络后重试。')

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if self._timer:
            self._timer.cancel()
        if self._ssh:
            if self._ssh.poll() is None:
                self._ssh.terminate()
                try:
                    self._ssh.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    self._ssh.kill()
                    self._ssh.wait()
            self._ssh.stdout.close()
        if self._server:
            self._server.shutdown()
            self._server.server_close()
        self._scratch.cleanup()


def start_browser_image_search(upload, cancelled):
    if cancelled():
        raise InterruptedError()
    return BrowserImageSearch(upload, cancelled)
