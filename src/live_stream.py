from __future__ import annotations

import platform

import cv2
import numpy as np
import requests


class MjpegStream:
    """Read DroidCam's multipart MJPEG stream one complete JPEG at a time."""

    def __init__(self, url: str):
        self.url = url
        try:
            self.response = requests.get(
                url, stream=True, timeout=(4, 10),
                headers={"Accept": "multipart/x-mixed-replace,image/jpeg,*/*"},
            )
        except requests.exceptions.ConnectTimeout as exc:
            raise RuntimeError(
                f"Timed out connecting to {url}. Check the phone's current Wi-Fi IP, "
                "port 4747, and that DroidCam is open on the same network."
            ) from exc
        except requests.exceptions.ConnectionError as exc:
            raise RuntimeError(
                f"Could not reach {url}. Check the phone IP and port, same-Wi-Fi connection, "
                "and whether the phone firewall allows DroidCam."
            ) from exc
        except requests.exceptions.RequestException as exc:
            raise RuntimeError(f"DroidCam request failed: {exc}") from exc
        self.response.raise_for_status()
        content_type = self.response.headers.get("Content-Type", "").lower()
        if "image" not in content_type and "multipart" not in content_type:
            self.response.close()
            raise RuntimeError(
                f"DroidCam returned {content_type or 'no content type'} instead of an MJPEG camera stream. "
                "Use the phone's /video URL."
            )
        self.buffer = bytearray()
        # Smaller chunks let low-resolution streams yield frames promptly.
        self.iterator = self.response.iter_content(chunk_size=4_096)

    def is_opened(self) -> bool:
        return self.response is not None and not self.response.raw.closed

    def read(self):
        while True:
            start = self.buffer.find(b"\xff\xd8")
            if start >= 0:
                end = self.buffer.find(b"\xff\xd9", start + 2)
                if end >= 0:
                    jpeg = bytes(self.buffer[start:end + 2])
                    del self.buffer[:end + 2]
                    frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if frame is not None:
                        return True, frame
                elif start:
                    del self.buffer[:start]
            elif len(self.buffer) > 2_000_000:
                # Discard junk or boundary text while retaining any possible JPEG prefix.
                self.buffer.clear()
            try:
                chunk = next(self.iterator)
            except StopIteration:
                return False, None
            if chunk:
                self.buffer.extend(chunk)

    def release(self):
        if self.response is not None:
            self.response.close()
            self.response = None


def open_stream(source):
    if isinstance(source, str) and source.lower().startswith(("http://", "https://")):
        return MjpegStream(source)
    if isinstance(source, int):
        backends = {
            "Windows": ("CAP_DSHOW", "CAP_MSMF"),
            "Darwin": ("CAP_AVFOUNDATION",),
            "Linux": ("CAP_V4L2",),
        }.get(platform.system(), ())
        for name in (*backends, "CAP_ANY"):
            backend = getattr(cv2, name, None)
            if backend is None:
                continue
            cap = cv2.VideoCapture(source, backend)
            if cap.isOpened():
                return cap
            cap.release()
        return cap
    return cv2.VideoCapture(source)
