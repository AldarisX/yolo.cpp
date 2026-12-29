"""yolocpp - Python binding for the yolo.cpp inference engine.

The API mirrors ultralytics so existing code ports with minimal edits::

    from yolocpp import YOLO
    model = YOLO("yolov8n.pt", backend="cpu", threads=16)
    results = model("bus.jpg", conf=0.25)
    for r in results:
        print(r.boxes.xyxy, r.boxes.conf, r.boxes.cls)
        r.plot()          # BGR ndarray with boxes drawn
        r.names           # {0: 'person', ...}

Nothing but ctypes is needed: the engine ships as ``yolocpp.dll`` (C ABI) and image decoding
stays on the Python side (cv2 / PIL / PPM), so no build-time coupling to an interpreter.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from importlib.metadata import PackageNotFoundError, version as _package_version
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

__all__ = ["YOLO", "Results", "Boxes", "DeviceInfo", "list_devices"]

try:
    __version__ = _package_version("yolocpp")
except PackageNotFoundError:
    __version__ = "0+unknown"

_DLL_ENV = "YOLO_CPP_DLL"
_DLL_DIRS_ENV = "YOLO_CPP_DLL_DIRS"

# name prefixes of the third-party runtimes the shared library imports; only used to pick the
# few PATH entries worth handing to the loader
_RUNTIME_PREFIXES = ("amdhip64", "hipblas", "miopen", "hipdnn", "vulkan-1", "rocblas")


def _register_runtime_dirs() -> list:
    """Make the ROCm / Vulkan runtime DLLs findable on Windows.

    ``ctypes.CDLL`` loads with an altered search path, which does not consult ``PATH`` for the
    *dependencies* of the loaded library, so a HIP build of ``yolocpp.dll`` fails with
    "could not find module (or one of its dependencies)" unless the ROCm bin directory is
    registered explicitly. Returns the handles, which must stay alive for the search to work.
    """
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return []
    dirs: list[str] = []
    here = Path(__file__).resolve().parent
    if here.is_dir():
        dirs.append(str(here))
    for extra in os.environ.get(_DLL_DIRS_ENV, "").split(os.pathsep):
        if extra and os.path.isdir(extra):
            dirs.append(extra)
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if not entry or not os.path.isdir(entry):
            continue
        try:
            names = [n.lower() for n in os.listdir(entry)]
        except OSError:
            continue
        if any(n.startswith(p) for n in names for p in _RUNTIME_PREFIXES):
            dirs.append(entry)
    handles = []
    for d in dict.fromkeys(dirs):
        try:
            handles.append(os.add_dll_directory(d))
        except OSError:
            pass
    return handles


def _find_dll() -> str:
    env = os.environ.get(_DLL_ENV)
    if env:
        if not os.path.isfile(env):
            raise FileNotFoundError(f"{_DLL_ENV}={env} does not exist")
        return env
    here = Path(__file__).resolve().parent
    repo_root = here.parent.parent
    names = ["yolocpp.dll", "libyolocpp.so", "libyolocpp.dylib"]
    roots = [
        here,
        repo_root / "build" / "Release",
        repo_root / "build",
        repo_root / "build-ci" / "Release",
        repo_root / "build-ci",
        repo_root / "build-vk" / "Release",
        repo_root / "build-vk",
        repo_root / "build-hip" / "Release",
        repo_root / "build-hip",
        repo_root / "build-hip-104" / "Release",
        Path.cwd() / "build" / "Release",
        Path.cwd() / "build-vk" / "Release",
    ]
    for root in roots:
        for n in names:
            p = root / n
            if p.is_file():
                return str(p)
    raise FileNotFoundError(
        "yolocpp shared library not found. Build it with `cmake --build build --config Release "
        "--target yolo_capi` or point YOLO_CPP_DLL at it."
    )


class _Api:
    """Thin ctypes wrapper around the C ABI."""

    def __init__(self) -> None:
        self._dll_dirs = _register_runtime_dirs()  # must outlive the CDLL call
        lib = ctypes.CDLL(_find_dll())
        self.lib = lib
        p = ctypes.c_void_p
        cp = ctypes.c_char_p
        up = ctypes.POINTER(ctypes.c_ubyte)
        fp = ctypes.POINTER(ctypes.c_float)
        ip = ctypes.POINTER(ctypes.c_int)
        lib.yolo_open.argtypes = [cp, cp, ctypes.c_int, ctypes.c_int]
        lib.yolo_open.restype = p
        lib.yolo_open_ex.argtypes = [cp, cp, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.yolo_open_ex.restype = p
        lib.yolo_open_ex2.argtypes = [cp, cp, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.yolo_open_ex2.restype = p
        lib.yolo_open_ex3.argtypes = [cp, cp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.yolo_open_ex3.restype = p
        lib.yolo_list_devices.argtypes = [cp, ctypes.c_int]
        lib.yolo_list_devices.restype = ctypes.c_int
        lib.yolo_cpu_targets.argtypes = [cp, ctypes.c_int]
        lib.yolo_cpu_targets.restype = ctypes.c_int
        lib.yolo_close.argtypes = [p]
        lib.yolo_close.restype = None
        lib.yolo_names.argtypes = [p]
        lib.yolo_names.restype = cp
        lib.yolo_meta.argtypes = [p, ip]
        lib.yolo_meta.restype = None
        lib.yolo_output_count.argtypes = [p]
        lib.yolo_output_count.restype = ctypes.c_int
        lib.yolo_output_shape.argtypes = [p, ctypes.c_int, ip]
        lib.yolo_output_shape.restype = ctypes.c_int
        lib.yolo_output_data.argtypes = [p, ctypes.c_int, fp, ctypes.c_int]
        lib.yolo_output_data.restype = ctypes.c_int
        lib.yolo_detect.argtypes = [p, up, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
                                    ctypes.c_float, ctypes.c_int, fp, ctypes.c_int]
        lib.yolo_detect.restype = ctypes.c_int
        lib.yolo_detect_draw.argtypes = list(lib.yolo_detect.argtypes)
        lib.yolo_detect_draw.restype = ctypes.c_int
        lib.yolo_bench.argtypes = [p, up, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int]
        lib.yolo_bench.restype = ctypes.c_double
        lib.yolo_last_error.argtypes = []
        lib.yolo_last_error.restype = cp
        lib.yolo_version.argtypes = []
        lib.yolo_version.restype = cp

    def error(self) -> str:
        msg = self.lib.yolo_last_error()
        return msg.decode("utf-8", "replace") if msg else "unknown error"


_api: _Api | None = None


def _lib() -> _Api:
    global _api
    if _api is None:
        _api = _Api()
    return _api


def _check_ret(n: int) -> int:
    if n < 0:
        raise RuntimeError(f"yolo.cpp: {_lib().error()}")
    return n


class DeviceInfo:
    """One inference target returned by :func:`list_devices`."""

    __slots__ = ("backend", "index", "name", "type", "isa", "api", "subgroup", "vram_gb",
                 "cooperative_matrix", "shader_float16", "storage_16bit",
                 "subgroup_rotate", "memory_priority")

    def __init__(self, fields: list[str], backend: str = "vulkan", isa: str = "") -> None:
        (idx, name, typ, api, sgs, vram, caps) = (fields + [""] * 7)[:7]
        self.backend = backend
        self.index = int(idx)
        self.name = name
        self.type = typ
        self.isa = isa
        self.api = api
        self.subgroup = int(sgs)
        self.vram_gb = float(vram)
        c = [c == "1" for c in caps.split()]
        (self.cooperative_matrix, self.shader_float16, self.storage_16bit,
         self.subgroup_rotate, self.memory_priority) = (c + [False] * 5)[:5]

    @classmethod
    def cpu(cls, index: int, name: str, isa: str) -> "DeviceInfo":
        """Return one CPU target descriptor accepted by :class:`YOLO`."""
        return cls([str(index), name, "cpu", "", "0", "0.0", ""], backend="cpu", isa=isa)

    def __repr__(self) -> str:
        isa = f", isa={self.isa!r}" if self.isa else ""
        return (f"DeviceInfo(backend={self.backend!r}, index={self.index}, {self.name!r}, {self.type}{isa}, "
                f"subgroup={self.subgroup}, coopmat={self.cooperative_matrix}, vram={self.vram_gb:.1f}GiB)")


def _cpu_targets() -> list[DeviceInfo]:
    """Enumerate the explicit CPU targets compiled into the loaded library."""
    api = _lib()
    buf = ctypes.create_string_buffer(4096)
    n = api.lib.yolo_cpu_targets(buf, len(buf))
    if n < 0:
        raise RuntimeError(f"yolo.cpp: {api.error()}")
    text = buf.value.decode("utf-8", "replace")
    targets: list[DeviceInfo] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) < 3:
            continue
        targets.append(DeviceInfo.cpu(int(fields[0]), fields[1], fields[2]))
    return targets


def list_devices(include_cpu: bool = False) -> list[DeviceInfo]:
    """Return Vulkan devices visible to the loader.

    The C ABI enumerates Vulkan devices.  When ``include_cpu`` is true, the explicit CPU targets
    compiled into the library are appended: x86 builds expose AVX-512/AVX2/SSE4.2 and AArch64
    builds expose NEON.  CPU ``device=-1`` remains auto selection.
    """
    devices: list[DeviceInfo] = []
    api = _lib()
    buf = ctypes.create_string_buffer(8192)
    n = api.lib.yolo_list_devices(buf, len(buf))
    if n >= 0:
        text = buf.value.decode("utf-8", "replace")
        devices.extend(DeviceInfo(line.split("\t"), backend="vulkan") for line in text.splitlines() if line.strip())
    if include_cpu:
        devices.extend(_cpu_targets())
    return devices


class Boxes:
    """Detection boxes, shaped like ``ultralytics.engine.results.Boxes``."""

    def __init__(self, data: np.ndarray, names: dict[int, str] | None = None):
        # data: (N, 6) -> x1,y1,x2,y2,conf,cls
        self.data = np.ascontiguousarray(data, dtype=np.float32).reshape(-1, 6)
        self.names = names or {}
        self.orig_shape: tuple[int, int] | None = None

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __repr__(self) -> str:
        return f"Boxes(n={len(self)}, xyxy={self.xyxy.shape})"

    def __getitem__(self, i):
        sub = Boxes(self.data[i] if self.data.ndim > 1 else self.data)
        sub.names = self.names
        return sub

    @property
    def xyxy(self) -> np.ndarray:
        return self.data[:, 0:4]

    @property
    def conf(self) -> np.ndarray:
        return self.data[:, 4]

    @property
    def cls(self) -> np.ndarray:
        return self.data[:, 5].astype(np.int64)

    @property
    def xywh(self) -> np.ndarray:
        b = self.xyxy
        out = np.empty_like(b)
        out[:, 0] = (b[:, 0] + b[:, 2]) * 0.5
        out[:, 1] = (b[:, 1] + b[:, 3]) * 0.5
        out[:, 2] = b[:, 2] - b[:, 0]
        out[:, 3] = b[:, 3] - b[:, 1]
        return out

    def cpu(self):
        return self

    def numpy(self):
        return self.data

    def tolist(self) -> list[list[float]]:
        return self.data.tolist()


class Results:
    """One image worth of results, shaped like ``ultralytics.engine.results.Results``."""

    def __init__(self, boxes: Boxes, orig_shape: tuple[int, int], names: dict[int, str],
                 orig_img: np.ndarray | None = None, speed: dict[str, float] | None = None):
        self.boxes = boxes
        self.orig_shape = orig_shape
        self.names = names
        self.orig_img = orig_img
        self.speed = speed or {}
        self.boxes.orig_shape = orig_shape

    def __len__(self) -> int:
        return len(self.boxes)

    def __repr__(self) -> str:
        return f"Results(n={len(self.boxes)}, shape={self.orig_shape})"

    def plot(self, line_width: int = 2) -> np.ndarray:
        """Return a BGR ndarray with the boxes drawn (same convention as ultralytics)."""
        if self.orig_img is None:
            raise ValueError("no image kept; pass keep_img=True to YOLO()")
        img = np.ascontiguousarray(self.orig_img)
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("orig_img must be HWC 3-channel")
        h, w = img.shape[:2]
        # draw from the cached boxes so plot() never costs a second inference
        palette = [(0, 255, 0), (255, 128, 0), (0, 128, 255), (255, 0, 255),
                   (255, 255, 0), (0, 255, 255), (128, 0, 255), (255, 0, 0)]
        try:
            import cv2  # type: ignore
        except Exception:
            cv2 = None
        for row in self.boxes.data:
            x1, y1, x2, y2, _s, c = row
            col = palette[int(c) & 7]
            if cv2 is not None:
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), col, line_width)
            else:  # numpy-only fallback
                for y in range(max(0, int(y1)), min(h, int(y2) + 1)):
                    for x in (int(x1), int(x2)):
                        if 0 <= x < w:
                            img[y, x] = col
                for x in range(max(0, int(x1)), min(w, int(x2) + 1)):
                    for y in (int(y1), int(y2)):
                        if 0 <= y < h:
                            img[y, x] = col
        return img

    def save(self, path: str, **kw) -> None:
        img = self.plot(**kw)
        try:
            import cv2  # type: ignore
            cv2.imwrite(path, img)
        except Exception:
            from PIL import Image as _PILImage  # type: ignore
            _PILImage.fromarray(np.ascontiguousarray(img[:, :, ::-1])).save(path)

    def verbose(self) -> str:
        lines = [f"image {self.orig_shape[1]}x{self.orig_shape[0]}, {len(self.boxes)} detections"]
        for row in self.boxes.data:
            x1, y1, x2, y2, s, c = row
            lines.append(f"  {self.names.get(int(c), int(c)):<15s} {s:.3f} [{x1:7.1f}, {y1:7.1f}, {x2:7.1f}, {y2:7.1f}]")
        return "\n".join(lines)


def _to_rgb_array(source: Any) -> tuple[np.ndarray, bool]:
    """Return (HWC uint8 array, is_bgr)."""
    if isinstance(source, (str, os.PathLike)):
        p = str(source)
        if p.lower().endswith(".ppm"):
            return _load_ppm(p), False
        try:
            import cv2  # type: ignore
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(p)
            return img, True
        except ImportError:
            from PIL import Image as _PILImage  # type: ignore
            img = np.asarray(_PILImage.open(p).convert("RGB"))
            return img, False
    if isinstance(source, np.ndarray):
        return source, True  # numpy input is BGR, matching cv2/ultralytics convention
    try:  # PIL image
        return np.asarray(source.convert("RGB")), False
    except Exception as exc:  # pragma: no cover
        raise TypeError(f"unsupported image source: {type(source)!r}") from exc


def _load_ppm(path: str) -> np.ndarray:
    with open(path, "rb") as f:
        magic = f.readline().strip()
        if magic != b"P6":
            raise ValueError(f"{path}: not a binary PPM (P6)")
        line = f.readline()
        while line.startswith(b"#"):
            line = f.readline()
        w, h = (int(x) for x in line.split())
        f.readline()
        buf = f.read(w * h * 3)
    return np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy()


class YOLO:
    """Engine handle, API-compatible with ``ultralytics.YOLO`` for detection."""

    def __init__(self, model: str | os.PathLike, backend: str = "cpu", threads: int = 0,
                 fp16: bool = False, device: int | DeviceInfo = -1,
                 cpu_mask: int | str | None = None, quant: str = "none"):
        self.model_path = str(model)
        self.cpu_mask = cpu_mask
        self.threads = int(threads)
        self.fp16 = bool(fp16)
        self.quant = str(quant).strip().lower()
        if self.quant not in ("none", "w8a8"):
            raise ValueError(f"unsupported quant mode: {quant!r}; use 'none' or 'w8a8'")
        self._lock = threading.Lock()  # one native handle cannot be entered by two threads

        backend_name = str(backend if backend is not None else "cpu").strip().lower()
        backend_name = {"vk": "vulkan", "dnnl": "onednn", "rknn": "rknpu",
                        "cpu-int8": "cpu8", "int8": "cpu8"}.get(backend_name, backend_name)
        if backend_name in ("cuda", "ncnn"):
            raise ValueError(
                f"backend {backend!r} is not supported by yolocpp; use backend='vulkan' or 'hip' "
                "and select a target with yolocpp.list_devices()"
            )
        if backend_name not in ("cpu", "cpu8", "vulkan", "hip", "onednn", "rknpu"):
            raise ValueError(f"unsupported backend: {backend!r}")
        if backend_name == "rknpu":
            # The RK356x NPU has no FP32 compute path: the backend always runs FP16.
            self.fp16 = True
        if isinstance(device, DeviceInfo):
            if device.backend != backend_name:
                raise ValueError(
                    f"device target belongs to backend {device.backend!r}, not {backend_name!r}"
                )
            device_index = device.index
        elif device is None:
            device_index = -1
        else:
            device_index = int(device)
        if backend_name == "cpu":
            targets = _cpu_targets()
            valid = {-1} | {d.index for d in targets}
            if device_index not in valid:
                raise ValueError(
                    f"invalid CPU device index {device_index}; use -1 (auto) or one of "
                    f"{[d.index for d in targets]} from list_devices(include_cpu=True)"
                )
        self.backend = backend_name
        self.device = device_index

        api = _lib()
        # A non-zero process mask overrides the oneDNN thread count on the C++ side.
        old_mask = os.environ.get("YOLO_CPU_MASK")
        if cpu_mask is not None:
            os.environ["YOLO_CPU_MASK"] = hex(cpu_mask) if isinstance(cpu_mask, int) else str(cpu_mask)
        try:
            # For Vulkan, device < 0 selects automatically.  For CPU, device is the ISA target
            # index from list_devices(include_cpu=True).
            self._h = api.lib.yolo_open_ex3(self.model_path.encode(), self.backend.encode(),
                                            self.threads, int(self.fp16), device_index,
                                            1 if self.quant == "w8a8" else 0)
        finally:
            if cpu_mask is not None:
                if old_mask is None:
                    os.environ.pop("YOLO_CPU_MASK", None)
                else:
                    os.environ["YOLO_CPU_MASK"] = old_mask
        if not self._h:
            raise RuntimeError(f"failed to open {self.model_path}: {api.error()}")
        names = api.lib.yolo_names(self._h)
        raw = names.decode("utf-8", "replace").split("\n") if names else []
        self.names: dict[int, str] = {i: n for i, n in enumerate(raw) if n}
        meta = (ctypes.c_int * 4)()
        api.lib.yolo_meta(self._h, meta)
        self.nc, self.imgsz, self.max_det_default, self.end2end = meta[0], meta[1], meta[2], bool(meta[3])

    # -- lifecycle ---------------------------------------------------------
    def __del__(self):
        h = getattr(self, "_h", None)
        if h:
            try:
                _lib().lib.yolo_close(h)
            except Exception:
                pass
            self._h = None

    def __enter__(self) -> "YOLO":
        return self

    def __exit__(self, *exc) -> None:
        self.__del__()

    # -- inference ---------------------------------------------------------
    def _check_predict_device(self, device: Any) -> None:
        if device is None:
            return
        if isinstance(device, DeviceInfo):
            if device.backend != self.backend:
                raise ValueError(
                    f"predict(device=...) targets backend {device.backend!r}, but this model uses "
                    f"{self.backend!r}"
                )
            if self.device >= 0 and device.index != self.device:
                raise ValueError(
                    f"predict(device=...) targets index {device.index}, but this model was opened "
                    f"on index {self.device}; create a new YOLO object to switch devices"
                )
            return
        if isinstance(device, str):
            value = device.strip().lower()
            if value in ("", "auto"):
                return
            if value == "cpu":
                if self.backend != "cpu":
                    raise ValueError(
                        f"predict(device='cpu') does not match constructor backend={self.backend!r}"
                    )
                return
            if ":" in value:
                name, idx_text = value.rsplit(":", 1)
                if name != self.backend or not idx_text.isdigit():
                    raise ValueError(
                        f"predict(device={device!r}) does not match backend={self.backend!r}; "
                        "use a target returned by list_devices()"
                    )
                idx = int(idx_text)
            else:
                try:
                    idx = int(value)
                except ValueError as exc:
                    raise ValueError(
                        f"predict(device={device!r}) is incompatible with backend={self.backend!r}; "
                        "use a target returned by list_devices()"
                    ) from exc
            if idx < 0:
                return
            if self.backend == "cpu" or (self.device >= 0 and idx != self.device):
                raise ValueError(
                    f"predict(device={device!r}) does not match the device bound at construction "
                    f"(backend={self.backend!r}, device={self.device})"
                )
            return
        if isinstance(device, (int, np.integer)):
            idx = int(device)
            if idx < 0:
                return
            if self.backend == "cpu" or (self.device >= 0 and idx != self.device):
                raise ValueError(
                    f"predict(device={device!r}) does not match the device bound at construction "
                    f"(backend={self.backend!r}, device={self.device})"
                )
            return
        raise TypeError(f"unsupported device value: {device!r}")

    def _validate_predict_args(self, imgsz: Any, device: Any, half: bool | None,
                               classes: int | Sequence[int] | None, agnostic_nms: bool) -> None:
        if imgsz is not None:
            if isinstance(imgsz, (tuple, list)):
                if len(imgsz) != 2 or any(int(v) != self.imgsz for v in imgsz):
                    raise ValueError(
                        f"yolocpp engine is prepared for imgsz={self.imgsz}; got {imgsz!r}. "
                        "A different inference size requires rebuilding the engine."
                    )
            elif int(imgsz) != self.imgsz:
                raise ValueError(
                    f"yolocpp engine is prepared for imgsz={self.imgsz}; got {imgsz!r}. "
                    "A different inference size requires rebuilding the engine."
                )
        self._check_predict_device(device)
        if half is not None and bool(half) != self.fp16:
            raise ValueError(
                f"half={bool(half)} differs from the constructor fp16={self.fp16}; "
                "dtype is fixed when the YOLO object is created"
            )
        if classes is not None:
            raise NotImplementedError("classes= filtering is not implemented in yolocpp yet")
        if agnostic_nms:
            raise NotImplementedError("agnostic_nms=True is not implemented in yolocpp yet")

    def output_shapes(self) -> list[tuple[int, int, int, int]]:
        """Raw graph output shapes after the most recent predict()/call()."""
        api = _lib()
        count = api.lib.yolo_output_count(self._h)
        if count < 0:
            raise RuntimeError(f"yolo.cpp: {api.error()}")
        shapes = []
        for i in range(count):
            dims = (ctypes.c_int * 4)()
            if api.lib.yolo_output_shape(self._h, i, dims) != 1:
                raise RuntimeError(f"yolo.cpp: invalid output index {i}")
            shapes.append(tuple(int(x) for x in dims))
        return shapes

    def raw_outputs(self) -> list[np.ndarray]:
        """Raw graph outputs after the most recent predict()/call()."""
        api = _lib()
        with self._lock:
            out = []
            for shape in self.output_shapes():
                n = int(np.prod(shape, dtype=np.int64))
                buf = np.empty(n, dtype=np.float32)
                ptr = buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                got = api.lib.yolo_output_data(self._h, len(out), ptr, int(n))
                if got < 0:
                    raise RuntimeError(f"yolo.cpp: {api.error()}")
                out.append(buf.reshape(shape).copy())
            return out

    def bench(self, source: Any, reps: int = 20, warmup: int = 2) -> float:
        """Return backend run() milliseconds per call, excluding pre/post processing."""
        api = _lib()
        arr, is_bgr = _to_rgb_array(source)
        arr = np.ascontiguousarray(arr, dtype=np.uint8)
        h, w = arr.shape[:2]
        ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte))
        with self._lock:
            ms = api.lib.yolo_bench(self._h, ptr, int(w), int(h), int(is_bgr), int(reps), int(warmup))
        if ms < 0:
            raise RuntimeError(f"yolo.cpp: {api.error()}")
        return float(ms)

    def _predict_one(self, source: Any, conf: float, iou: float, max_det: int,
                     keep_img: bool, verbose: bool) -> Results:
        api = _lib()
        img, bgr = _to_rgb_array(source)
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        img = np.ascontiguousarray(img)
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"expected HWC 3-channel image, got {img.shape}")
        h, w = img.shape[:2]
        out = np.zeros((int(max_det), 6), dtype=np.float32)
        with self._lock:
            n = _check_ret(api.lib.yolo_detect(
                self._h, img.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)), w, h, int(bool(bgr)),
                float(conf), float(iou), int(max_det),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(out.shape[0])))
        boxes = Boxes(out[:n].copy(), self.names)
        r = Results(boxes, (h, w), self.names, orig_img=img if keep_img else None)
        if verbose:
            print(r.verbose())
        return r

    def predict(
        self,
        source: Any,
        conf: float = 0.25,
        iou: float = 0.7,
        max_det: int = 300,
        keep_img: bool = True,
        verbose: bool = False,
        *,
        imgsz: int | tuple[int, int] | list[int] | None = None,
        device: Any = None,
        half: bool | None = None,
        classes: int | Sequence[int] | None = None,
        agnostic_nms: bool = False,
        stream: bool = False,
        predictor: Any = None,
        **kwargs: Any,
    ) -> list[Results] | Iterable[Results]:
        """Run detection with an Ultralytics-like keyword signature.

        The engine binds backend, device, input size and fp16 at construction.  This method
        accepts the common Ultralytics keyword names and validates values it cannot change
        dynamically instead of silently ignoring them.
        """
        if predictor is not None:
            raise NotImplementedError("yolocpp does not support a custom predictor")
        if kwargs:
            names = ", ".join(sorted(kwargs))
            raise TypeError(f"unsupported predict argument(s): {names}")
        if int(max_det) < 1:
            raise ValueError("max_det must be >= 1")
        self._validate_predict_args(imgsz, device, half, classes, agnostic_nms)
        items = _iter_sources(source)

        def run() -> Iterable[Results]:
            for item in items:
                yield self._predict_one(item, float(conf), float(iou), int(max_det),
                                        bool(keep_img), bool(verbose))

        return run() if stream else list(run())

    def __call__(self, source: Any, *args: Any, **kwargs: Any):
        return self.predict(source, *args, **kwargs)


def _iter_sources(source: Any) -> Iterable[Any]:
    if isinstance(source, (str, os.PathLike, np.ndarray)):
        return (source,)
    try:
        from PIL import Image as _PILImage  # type: ignore
        if isinstance(source, _PILImage.Image):
            return (source,)
    except Exception:
        pass
    if source is None or isinstance(source, (bytes, bytearray)):
        raise TypeError("source must be an image path, numpy array, PIL image, or iterable of sources")
    try:
        iter(source)
    except TypeError as exc:
        raise TypeError(
            "source must be an image path, numpy array, PIL image, or iterable of sources"
        ) from exc
    return source
