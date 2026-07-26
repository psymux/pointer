import pathlib
import tempfile
import unittest

import pointer_web
from pointer_web import PointerTrackingService


class FakePointer:
    """Stands in for the servo pair so the service can be tested off-hardware."""

    def __init__(self, *, fail_on_open=False, fail_on_point=False):
        self.fail_on_open = fail_on_open
        self.fail_on_point = fail_on_point
        self.opened = False
        self.closed = False
        self.commands = []

    def open(self):
        if self.fail_on_open:
            raise RuntimeError("write1 failed id=2 addr=64 comm=-3001 err=0")
        self.opened = True

    def close(self):
        self.closed = True

    def point(self, az_deg, alt_deg):
        if self.fail_on_point:
            raise RuntimeError("bus went away")
        command = {"az_deg": az_deg, "alt_deg": alt_deg}
        self.commands.append(command)
        return command


class FakeState:
    az_deg = 12.0
    alt_deg = 34.0


class FakeResolver:
    """Only the parts PointerTrackingService touches during construction."""

    def build_observer_context(self, observer_cfg):
        return object()


SERVO_CFG = {
    "servo": {
        "base_reference_ticks": 0,
        "alt_reference_ticks": 0,
    }
}


class ServoResilienceTest(unittest.TestCase):
    """The web app must outlive a servo bus that is unpowered or flaky.

    The pointer runs off a separate supply, so at boot the servos are routinely
    absent; taking the whole service down for that left nothing serving.
    """

    def build(self, pointer_factory):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return PointerTrackingService(
            resolver=FakeResolver(),
            observer_cfg={},
            pointer_factory=pointer_factory,
            pointer_config=SERVO_CFG,
            preset_store=pathlib.Path(tmp.name) / "presets.json",
        )

    def test_a_servo_that_will_not_open_does_not_stop_the_service(self):
        service = self.build(lambda cfg: FakePointer(fail_on_open=True))

        status = service.status()
        self.assertFalse(status["servo_enabled"])
        self.assertIn("comm=-3001", status["servo_error"])

    def test_a_failed_open_releases_the_port_for_the_next_attempt(self):
        built = []

        def factory(cfg):
            pointer = FakePointer(fail_on_open=True)
            built.append(pointer)
            return pointer

        self.build(factory)

        # A half-built pointer still holds the serial port; leaving it open
        # would stop every retry from then on.
        self.assertTrue(built[0].closed)

    def test_missing_reference_ticks_degrades_instead_of_raising(self):
        service = PointerTrackingService(
            resolver=FakeResolver(),
            observer_cfg={},
            pointer_factory=lambda cfg: FakePointer(),
            pointer_config={"servo": {}},
            preset_store=pathlib.Path(tempfile.mkdtemp()) / "presets.json",
        )

        self.assertFalse(service.status()["servo_enabled"])
        self.assertIn("reference ticks", service.status()["servo_error"])

    def test_the_servo_is_picked_up_once_it_becomes_reachable(self):
        attempts = []

        def factory(cfg):
            pointer = FakePointer(fail_on_open=not attempts)
            attempts.append(pointer)
            return pointer

        service = self.build(factory)
        self.assertFalse(service.status()["servo_enabled"])

        # The retry is rate-limited; jump the clock rather than sleep for it.
        service._servo_retry_after = 0.0
        self.assertTrue(service._try_open_pointer())

        status = service.status()
        self.assertTrue(status["servo_enabled"])
        self.assertIsNone(status["servo_error"])

    def test_losing_the_bus_mid_flight_drops_back_to_retrying(self):
        service = self.build(lambda cfg: FakePointer(fail_on_point=True))
        self.assertTrue(service.status()["servo_enabled"])

        self.assertIsNone(service._point_at(FakeState()))

        status = service.status()
        self.assertFalse(status["servo_enabled"])
        self.assertEqual(status["servo_error"], "bus went away")

    def test_a_disconnected_servo_is_reported_as_such_not_as_disabled(self):
        service = self.build(lambda cfg: FakePointer(fail_on_open=True))

        with self.assertRaises(RuntimeError) as caught:
            service.manual_point(1.0, 2.0)
        self.assertIn("not connected", str(caught.exception))

    def test_an_explicitly_disabled_servo_still_says_so(self):
        service = PointerTrackingService(
            resolver=FakeResolver(),
            observer_cfg={},
            pointer_factory=lambda cfg: FakePointer(),
            pointer_config=SERVO_CFG,
            preset_store=pathlib.Path(tempfile.mkdtemp()) / "presets.json",
            disable_servo=True,
        )

        with self.assertRaises(RuntimeError) as caught:
            service.manual_point(1.0, 2.0)
        self.assertIn("--disable-servo", str(caught.exception))

    def test_read_servo_status_reports_why_it_is_unavailable(self):
        service = self.build(lambda cfg: FakePointer(fail_on_open=True))

        status = service.read_servo_status()
        self.assertFalse(status["available"])
        self.assertIn("comm=-3001", status["error"])

    def test_the_payloads_separate_disabled_from_disconnected(self):
        # The web UI branches on these two flags to decide whether a missing
        # servo is worth alarming about, so they must not be conflated.
        disconnected = self.build(lambda cfg: FakePointer(fail_on_open=True))
        self.assertFalse(disconnected.status()["servo_disabled"])
        self.assertFalse(disconnected.read_servo_status()["disabled"])

        disabled = PointerTrackingService(
            resolver=FakeResolver(),
            observer_cfg={},
            pointer_factory=lambda cfg: FakePointer(),
            pointer_config=SERVO_CFG,
            preset_store=pathlib.Path(tempfile.mkdtemp()) / "presets.json",
            disable_servo=True,
        )
        self.assertTrue(disabled.status()["servo_disabled"])
        self.assertIsNone(disabled.status()["servo_error"])
        self.assertTrue(disabled.read_servo_status()["disabled"])

    def test_the_retry_is_rate_limited(self):
        calls = []

        def factory(cfg):
            calls.append(cfg)
            return FakePointer(fail_on_open=True)

        service = self.build(factory)
        self.assertEqual(len(calls), 1)

        # Straight after a failure the next attempt is held off, so a dead bus
        # cannot turn into a hot loop on the serial port.
        self.assertFalse(service._try_open_pointer())
        self.assertEqual(len(calls), 1)

        service._servo_retry_after = 0.0
        self.assertFalse(service._try_open_pointer())
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
