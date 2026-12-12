import http.client
import contextlib
import io
import json
import queue
import threading
import unittest
from http.server import ThreadingHTTPServer
from unittest.mock import Mock, patch

import autor_serv


class APIContractTests(unittest.TestCase):
    def setUp(self):
        self.stop = threading.Event()
        self.commands = queue.Queue()
        self.state = {autor_serv.OUT1_PIN: False, autor_serv.OUT2_PIN: False}
        self.lock = threading.Lock()
        self.manager = Mock()
        self.manager.cameras = [0, 1]
        self.manager.status.return_value = {"cam0": {"open": True, "fps": 29.8}}
        self.servers = queue.Queue()

        servers = self.servers

        class TestServer(ThreadingHTTPServer):
            def __init__(self, address, handler):
                super().__init__(("127.0.0.1", 0), handler)
                servers.put(self)

        self.server_patch = patch.object(autor_serv, "ThreadingHTTPServer", TestServer)
        self.server_patch.start()
        self.thread = threading.Thread(
            target=autor_serv.run_camera_api,
            args=(self.manager, 0, self.stop, self.commands, self.state, self.lock),
        )
        self.thread.start()
        self.port = self.servers.get(timeout=5).server_port

    def tearDown(self):
        self.stop.set()
        self.thread.join(timeout=5)
        self.server_patch.stop()
        self.assertFalse(self.thread.is_alive())

    def request(self, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, path, body)
            response = conn.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            conn.close()

    def json_request(self, method, path, body=None):
        status, _, data = self.request(method, path, body)
        return status, json.loads(data)

    def test_gpio_status_and_toggle(self):
        status, data = self.json_request("GET", "/api/gpio/status")
        self.assertEqual(status, 200)
        self.assertEqual(data, {
            "ok": True,
            "switches": {
                "SW1": {"input_gpio": 27, "output_gpio": 4, "active": False, "state": "LOW"},
                "SW2": {"input_gpio": 22, "output_gpio": 17, "active": False, "state": "LOW"},
            },
        })

        def toggle():
            pin, completed, _ = self.commands.get(timeout=5)
            with self.lock:
                self.state[pin] = not self.state[pin]
            completed.set()

        for label, pin in (("SW1", 4), ("SW2", 17)):
            worker = threading.Thread(target=toggle)
            worker.start()
            status, data = self.json_request("POST", f"/api/gpio/{label}/toggle")
            worker.join(timeout=5)
            self.assertEqual(status, 200)
            self.assertEqual(data, {
                "ok": True, "switch": label, "output_gpio": pin,
                "active": True, "state": "HIGH",
            })
        _, data = self.json_request("GET", "/api/gpio/status")
        self.assertTrue(data["switches"]["SW1"]["active"])
        self.assertTrue(data["switches"]["SW2"]["active"])

    def test_gpio_unresponsive(self):
        status, data = self.json_request("POST", "/api/gpio/SW1/toggle")
        self.assertEqual(status, 503)
        self.assertFalse(data["ok"])

    def test_gpio_controller_error(self):
        def fail():
            _, completed, errors = self.commands.get(timeout=5)
            errors.append("controller failed")
            completed.set()

        worker = threading.Thread(target=fail)
        worker.start()
        status, data = self.json_request("POST", "/api/gpio/SW1/toggle")
        worker.join(timeout=5)
        self.assertEqual(status, 503)
        self.assertEqual(data, {"ok": False, "error": "GPIO toggle failed: controller failed"})

    def test_camera_status_and_lifecycle(self):
        status, data = self.json_request("GET", "/api/cameras/status")
        self.assertEqual((status, data), (200, {
            "ok": True, "cameras": {"cam0": {"open": True, "fps": 29.8}},
        }))
        for action in ("open", "close"):
            status, data = self.json_request("POST", f"/api/cameras/{action}")
            self.assertEqual(status, 200)
            self.assertEqual(data["cameras"], self.manager.status.return_value)
            self.assertTrue(data["ok"])
            getattr(self.manager, f"{action}_all").assert_called_once()

    def test_camera_snapshot(self):
        with patch.object(autor_serv, "snapshot_tiff", return_value=b"TIFF"):
            status, headers, body = self.request("GET", "/api/cameras/0/snapshot")
        self.assertEqual((status, body), (200, b"TIFF"))
        self.assertEqual(headers["Content-Type"], "image/tiff")
        self.assertIn("attachment;", headers["Content-Disposition"])

        status, data = self.json_request("GET", "/api/cameras/99/snapshot")
        self.assertEqual(status, 404)
        self.assertFalse(data["ok"])
        with patch.object(autor_serv, "snapshot_tiff", side_effect=RuntimeError("capture failed")):
            status, data = self.json_request("GET", "/api/cameras/0/snapshot")
        self.assertEqual((status, data), (503, {"ok": False, "error": "capture failed"}))

    def test_camera_api_unavailable_without_manager(self):
        stop = threading.Event()
        thread = threading.Thread(
            target=autor_serv.run_camera_api,
            args=(None, 0, stop, self.commands, self.state, self.lock),
        )
        thread.start()
        port = self.servers.get(timeout=5).server_port
        try:
            for method, path in (
                ("GET", "/api/cameras/status"),
                ("GET", "/api/cameras/0/snapshot"),
                ("POST", "/api/cameras/open"),
                ("POST", "/api/cameras/close"),
            ):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    conn.request(method, path)
                    response = conn.getresponse()
                    self.assertEqual(response.status, 503)
                    self.assertFalse(json.loads(response.read())["ok"])
                finally:
                    conn.close()
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.request("GET", "/api/gpio/status")
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                self.assertTrue(json.loads(response.read())["ok"])
            finally:
                conn.close()
        finally:
            stop.set()
            thread.join(timeout=5)
            self.assertFalse(thread.is_alive())


class LegacyHTTPContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Handler(autor_serv._MJPEGHandler):
            buffers = {0: autor_serv.FrameBuffer()}
            init_gain = 2.0
            init_exposures = {0: 2000}

        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.server.daemon_threads = True
        cls.thread = threading.Thread(target=cls.server.serve_forever)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def setUp(self):
        self.camera = Mock()
        self.cams_patch = patch.dict(autor_serv.cams, {0: self.camera}, clear=True)
        self.controls_patch = patch.dict(
            autor_serv.cam_controls, {0: {"gain": 4.0, "exposure_us": 5000}}, clear=True,
        )
        self.cams_patch.start()
        self.controls_patch.start()

    def tearDown(self):
        self.controls_patch.stop()
        self.cams_patch.stop()

    def request(self, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            conn.request(method, path, body)
            response = conn.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            conn.close()

    def test_status_index_and_controls(self):
        for path in ("/", "/index.html"):
            status, headers, body = self.request("GET", path)
            self.assertEqual(status, 200)
            self.assertIn("text/html", headers["Content-Type"])
            self.assertIn(b"Camera 0", body)
        status, _, body = self.request("GET", "/status")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["cam0"], {
            "fps": 0.0, "gain": 4.0, "exposure_us": 5000,
        })
        for payload, expected in (
            ({"cam_id": 0, "exposure_us": 6000}, (4.0, 6000)),
            ({"cam_id": 0, "gain": 3.0}, (3.0, 6000)),
        ):
            status, _, body = self.request("POST", "/controls", json.dumps(payload))
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(body), {
                "ok": True, "cam_id": 0, "gain": expected[0], "exposure_us": expected[1],
            })
            self.camera.set_controls.assert_called_with({
                "AnalogueGain": expected[0], "ExposureTime": expected[1],
            })
        status, _, body = self.request("POST", "/controls", "{}")
        self.assertEqual(status, 200)
        self.assertFalse(json.loads(body)["ok"])

    def test_snapshot_aliases_and_capture_failure(self):
        with patch.object(autor_serv, "snapshot_tiff", return_value=b"TIFF"):
            for path in ("/snap/cam0", "/snap/camera/0"):
                status, headers, body = self.request("GET", path)
                self.assertEqual((status, body), (200, b"TIFF"))
                self.assertEqual(headers["Content-Type"], "image/tiff")
        with patch.object(autor_serv, "snapshot_tiff", side_effect=RuntimeError("failed")):
            status, _, _ = self.request("GET", "/snap/cam0")
            self.assertEqual(status, 503)

    def test_stream_aliases(self):
        buf = self.server.RequestHandlerClass.buffers[0]
        for path in ("/cam0", "/camera/0"):
            with patch.object(buf, "get", side_effect=[b"jpeg", BrokenPipeError]):
                status, headers, body = self.request("GET", path)
            self.assertEqual(status, 200)
            self.assertEqual(headers["Content-Type"], "multipart/x-mixed-replace; boundary=frame")
            self.assertIn(b"Content-Length: 4\r\n\r\njpeg\r\n", body)


class StartupContractTests(unittest.TestCase):
    def test_api_port_conflict_is_reported_before_startup(self):
        for port in (8080, 8081, 8082):
            with self.subTest(port=port):
                stderr = io.StringIO()
                with (
                    patch("sys.argv", [
                        "autor_serv.py", "--protocol", "http", "--api-port", str(port),
                        "--cameras", "0", "1",
                    ]),
                    patch.object(autor_serv, "local_ip") as local_ip,
                    contextlib.redirect_stderr(stderr),
                    self.assertRaises(SystemExit) as exc,
                ):
                    autor_serv.main()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn(f"API port {port} conflicts", stderr.getvalue())
                local_ip.assert_not_called()

    def test_modes_and_defaults(self):
        for mode in ("http", "tcp", "rtsp", "all"):
            with self.subTest(mode=mode):
                workers = []

                class Thread:
                    def __init__(self, target, daemon, name):
                        self.target = target
                        self.name = name

                    def start(self):
                        self.target()

                    def join(self, timeout=None):
                        pass

                    def is_alive(self):
                        return False

                def worker(name):
                    def run(*args):
                        workers.append((name, args))
                    return run

                stop = threading.Event()
                stop.set()
                manager = Mock()
                manager.failure.return_value = None
                with (
                    patch("sys.argv", ["autor_serv.py", "--protocol", mode]),
                    patch.object(autor_serv.threading, "Event", return_value=stop),
                    patch.object(autor_serv.threading, "Thread", Thread),
                    patch.object(autor_serv.signal, "signal"),
                    patch.object(autor_serv, "local_ip", return_value="127.0.0.1"),
                    patch.object(autor_serv, "CameraManager", return_value=manager) as manager_factory,
                    patch.object(autor_serv, "run_gpio_toggle", worker("gpio")),
                    patch.object(autor_serv, "run_camera_api", worker("api")),
                    patch.object(autor_serv, "run_http", worker("http")),
                    patch.object(autor_serv, "run_tcp", worker("tcp")),
                    patch.object(autor_serv, "run_rtsp", worker("rtsp")),
                    patch.object(autor_serv, "proxy_rtsp", worker("proxy")),
                ):
                    autor_serv.main()

                calls = [(name, args) for name, args in workers]
                api = next(args for name, args in calls if name == "api")
                self.assertEqual(api[1], 80)
                self.assertIs(api[0], manager if mode in ("http", "tcp") else None)
                if mode in ("http", "tcp"):
                    self.assertEqual(manager_factory.call_args.args[-1], {0: 2000, 1: 2000})
                    manager.open_all.assert_called_once()
                else:
                    manager_factory.assert_not_called()
                self.assertEqual(sum(name == "proxy" for name, _ in calls), 2 if mode == "all" else 0)
                if mode in ("all", "rtsp"):
                    rtsp = next(args for name, args in calls if name == "rtsp")
                    self.assertEqual(rtsp[-1], {0: 2000, 1: 2000})


if __name__ == "__main__":
    unittest.main()
