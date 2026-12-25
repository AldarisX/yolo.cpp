import ctypes
import os
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import yolocpp  # noqa: E402


class FakeLib:
    def __init__(self):
        self.open_args = None
        self.last_detect = None
        self.closed = []
        self._state_lock = threading.Lock()
        self.detect_delay = 0.0
        self.active_detects = 0
        self.max_active_detects = 0

    def yolo_open_ex2(self, model, backend, threads, fp16, device):
        self.open_args = (model, backend, threads, fp16, device)
        return 1

    def yolo_close(self, handle):
        self.closed.append(handle)

    def yolo_names(self, handle):
        return b"fish_black\nbar"

    def yolo_meta(self, handle, out):
        out[0] = 2
        out[1] = 640
        out[2] = 300
        out[3] = 0

    def yolo_list_devices(self, buf, buflen):
        text = b"0\tFake GPU\tdiscrete\t1.4.0\t32\t8.0\t1 1 1 1 1\n"
        n = min(len(text), buflen - 1)
        ctypes.memmove(buf, text, n)
        ctypes.memmove(ctypes.addressof(buf) + n, b"\0", 1)
        return n

    def yolo_cpu_targets(self, buf, buflen):
        text = b"0\tCPU (AVX-512)\tavx512\n1\tCPU (AVX2)\tavx2\n2\tCPU (SSE4.2)\tsse4.2\n"
        n = min(len(text), buflen - 1)
        ctypes.memmove(buf, text, n)
        ctypes.memmove(ctypes.addressof(buf) + n, b"\0", 1)
        return n

    def yolo_detect(self, handle, data, w, h, bgr, conf, iou, max_det, out, cap):
        with self._state_lock:
            self.active_detects += 1
            self.max_active_detects = max(self.max_active_detects, self.active_detects)
        try:
            if self.detect_delay:
                time.sleep(self.detect_delay)
            self.last_detect = {
                "w": w, "h": h, "bgr": bgr, "conf": conf, "iou": iou,
                "max_det": max_det, "cap": cap,
            }
            vals = (ctypes.c_float * 6)(1.0, 2.0, 11.0, 12.0, 0.9, 1.0)
            ctypes.memmove(out, vals, ctypes.sizeof(vals))
            return 1
        finally:
            with self._state_lock:
                self.active_detects -= 1

    def yolo_output_count(self, handle):
        return 0

    def yolo_bench(self, handle, data, w, h, bgr, reps, warmup):
        return 1.0

    def yolo_last_error(self):
        return b"fake error"


class FakeApi:
    def __init__(self):
        self.lib = FakeLib()

    def error(self):
        return "fake error"


class BindingTests(unittest.TestCase):
    def setUp(self):
        self.old_api = yolocpp._api
        self.api = FakeApi()
        yolocpp._api = self.api
        self.model = yolocpp.YOLO("fake.pt", backend="vulkan", device=0)
        self.img = np.zeros((16, 16, 3), dtype=np.uint8)

    def tearDown(self):
        self.model.__del__()
        yolocpp._api = self.old_api

    def test_device_list_and_backend_normalization(self):
        targets = yolocpp.list_devices(include_cpu=True)
        self.assertEqual(
            [(d.backend, d.index, d.isa) for d in targets],
            [("vulkan", 0, ""), ("cpu", 0, "avx512"), ("cpu", 1, "avx2"), ("cpu", 2, "sse4.2")],
        )

        model = yolocpp.YOLO("fake.pt", backend="vk", device=targets[0])
        try:
            self.assertEqual(model.backend, "vulkan")
            self.assertEqual(model.device, 0)
            self.assertEqual(self.api.lib.open_args[1], b"vulkan")
            self.assertEqual(self.api.lib.open_args[4], 0)
        finally:
            model.__del__()

    def test_cpu_device_target_passthrough(self):
        old = os.environ.pop("YOLO_CPU", None)
        try:
            targets = yolocpp.list_devices(include_cpu=True)
            cpu512 = next(d for d in targets if d.backend == "cpu" and d.isa == "avx512")
            cpu2 = next(d for d in targets if d.backend == "cpu" and d.isa == "avx2")
            sse42 = next(d for d in targets if d.backend == "cpu" and d.isa == "sse4.2")
            self.assertEqual([d.name for d in targets if d.backend == "cpu"],
                             ["CPU (AVX-512)", "CPU (AVX2)", "CPU (SSE4.2)"])
            for target, expected_index in ((cpu512, 0), (cpu2, 1), (sse42, 2)):
                model = yolocpp.YOLO("fake.pt", backend=target.backend, device=target)
                try:
                    self.assertEqual(model.device, expected_index)
                    self.assertEqual(self.api.lib.open_args[4], expected_index)
                    self.assertNotIn("YOLO_CPU", os.environ)
                finally:
                    model.__del__()
            with self.assertRaises(ValueError):
                yolocpp.YOLO("fake.pt", backend="cpu", device=3)
        finally:
            if old is not None:
                os.environ["YOLO_CPU"] = old

    def test_cpu_targets_follow_c_library(self):
        def arm_targets(buf, buflen):
            text = b"0\tCPU (NEON)\tneon\n"
            n = min(len(text), buflen - 1)
            ctypes.memmove(buf, text, n)
            ctypes.memmove(ctypes.addressof(buf) + n, b"\0", 1)
            return n

        self.api.lib.yolo_cpu_targets = arm_targets
        targets = yolocpp.list_devices(include_cpu=True)
        cpu = [d for d in targets if d.backend == "cpu"]
        self.assertEqual([(d.index, d.name, d.isa) for d in cpu], [(0, "CPU (NEON)", "neon")])
        model = yolocpp.YOLO("fake.pt", backend="cpu", device=cpu[0])
        try:
            self.assertEqual(model.device, 0)
            self.assertEqual(self.api.lib.open_args[4], 0)
        finally:
            model.__del__()
        with self.assertRaises(ValueError):
            yolocpp.YOLO("fake.pt", backend="cpu", device=1)

    def test_same_model_serializes_concurrent_predict(self):
        self.api.lib.detect_delay = 0.05
        errors = []

        def worker():
            try:
                self.model.predict(self.img, keep_img=False)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=2.0)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(errors, [])
        self.assertEqual(self.api.lib.max_active_detects, 1)

    def test_predict_defaults_match_ultralytics(self):
        results = self.model.predict(self.img)
        self.assertEqual(len(results), 1)
        self.assertEqual(len(results[0].boxes), 1)
        self.assertIs(results[0].orig_img, self.img)
        self.assertAlmostEqual(self.api.lib.last_detect["conf"], 0.25)
        self.assertAlmostEqual(self.api.lib.last_detect["iou"], 0.7)
        self.assertEqual(self.api.lib.last_detect["max_det"], 300)
        self.assertEqual(self.api.lib.last_detect["bgr"], 1)

    def test_predict_accepts_keywords_and_stream(self):
        target = yolocpp.list_devices()[0]
        stream = self.model.predict(
            [self.img, self.img],
            conf=0.3,
            iou=0.6,
            imgsz=640,
            device=target,
            half=False,
            stream=True,
        )
        self.assertNotIsInstance(stream, list)
        results = list(stream)
        self.assertEqual(len(results), 2)
        self.assertAlmostEqual(self.api.lib.last_detect["conf"], 0.3)
        self.assertAlmostEqual(self.api.lib.last_detect["iou"], 0.6)

    def test_stream_keeps_generator_lazy(self):
        produced = []

        def source():
            produced.append(1)
            yield self.img
            produced.append(2)
            yield self.img

        stream = self.model.predict(source(), stream=True)
        self.assertEqual(produced, [])
        self.assertEqual(len(list(stream)), 2)
        self.assertEqual(produced, [1, 2])

    def test_predict_rejects_bound_parameter_mismatches(self):
        with self.assertRaises(ValueError):
            self.model.predict(self.img, imgsz=960)
        with self.assertRaises(ValueError):
            self.model.predict(self.img, half=True)
        with self.assertRaises(ValueError):
            self.model.predict(self.img, device=1)
        with self.assertRaises(NotImplementedError):
            self.model.predict(self.img, classes=[0])
        with self.assertRaises(NotImplementedError):
            self.model.predict(self.img, agnostic_nms=True)
        with self.assertRaises(NotImplementedError):
            self.model.predict(self.img, predictor=object())
        with self.assertRaises(TypeError):
            self.model.predict(self.img, save=True)

    def test_rknpu_backend_alias_forces_fp16(self):
        model = yolocpp.YOLO("fake.pt", backend="rknn", fp16=False)
        try:
            self.assertEqual(model.backend, "rknpu")
            self.assertTrue(model.fp16)
            self.assertEqual(self.api.lib.open_args[1], b"rknpu")
            self.assertEqual(self.api.lib.open_args[3], 1)
        finally:
            model.__del__()

    def test_keep_img_false(self):
        result = self.model(self.img, keep_img=False)[0]
        self.assertIsNone(result.orig_img)
        self.assertEqual(len(result.boxes), 1)
        with self.assertRaises(ValueError):
            result.plot()


if __name__ == "__main__":
    unittest.main()
