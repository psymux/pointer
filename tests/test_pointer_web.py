import pathlib
import tempfile
import unittest

import pointer_web
from pointer_web import PointerTrackingService


class FakePointer:
    """Stands in for the servo pair so the service can be tested off-hardware."""

    def __init__(self, *, fail_on_open=False, fail_on_point=False, ticks=(100, 200)):
        self.fail_on_open = fail_on_open
        self.fail_on_point = fail_on_point
        self.opened = False
        self.closed = False
        self.commands = []
        self.ticks = ticks
        self.reference = None
        self.directions = None
        self.offsets = None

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

    def read_present_positions(self):
        return self.ticks

    def set_reference(self, *, base_ticks, alt_ticks, base_az_deg, alt_deg):
        self.reference = (base_ticks, alt_ticks, base_az_deg, alt_deg)

    def set_rotation_directions(self, *, base_dir, alt_dir):
        self.directions = (base_dir, alt_dir)

    def set_offsets(self, *, az_offset_deg, alt_offset_deg):
        self.offsets = (az_offset_deg, alt_offset_deg)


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


class CalibrationTest(unittest.TestCase):
    """Calibration edited from the web UI has to reach both the servos and the config.

    Anything saved only in memory would silently revert on the next restart,
    which is exactly when a miscalibrated pointer is hardest to spot.
    """

    def build(self, pointer_factory, *, save_config=None, servo=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = {
            "servo": {
                "base_reference_ticks": 0,
                "alt_reference_ticks": 0,
                "base_dir": 1,
                "alt_dir": 1,
                **(servo or {}),
            }
        }
        return PointerTrackingService(
            resolver=FakeResolver(),
            observer_cfg={},
            pointer_factory=pointer_factory,
            pointer_config=self.config,
            preset_store=pathlib.Path(tmp.name) / "presets.json",
            save_config=save_config,
        )

    def test_the_reference_pose_pins_the_present_encoder_ticks(self):
        pointer = FakePointer(ticks=(1234, -567))
        saved = []
        service = self.build(lambda cfg: pointer, save_config=saved.append)

        service.set_reference_pose(90.0, 10.0)

        self.assertEqual(pointer.reference, (1234, -567, 90.0, 10.0))
        self.assertEqual(self.config["servo"]["base_reference_ticks"], 1234)
        self.assertEqual(self.config["servo"]["alt_reference_ticks"], -567)
        self.assertEqual(self.config["servo"]["base_reference_az_deg"], 90.0)
        self.assertEqual(self.config["servo"]["alt_reference_alt_deg"], 10.0)
        self.assertEqual(saved, [self.config])

    def test_a_reference_pose_needs_the_servos(self):
        # Only the servos know where the pointer is actually aimed.
        service = self.build(lambda cfg: FakePointer(fail_on_open=True))

        with self.assertRaises(RuntimeError) as caught:
            service.set_reference_pose(0.0, 0.0)
        self.assertIn("not connected", str(caught.exception))

    def test_reversing_an_axis_reaches_the_live_servo_and_the_config(self):
        pointer = FakePointer()
        saved = []
        service = self.build(lambda cfg: pointer, save_config=saved.append)

        calibration = service.set_rotation_directions(base_dir=-1, alt_dir=1)

        self.assertEqual(pointer.directions, (-1, 1))
        self.assertEqual(self.config["servo"]["base_dir"], -1)
        self.assertEqual(calibration["base_dir"], -1)
        self.assertEqual(saved, [self.config])

    def test_a_direction_that_is_not_a_sign_is_rejected(self):
        service = self.build(lambda cfg: FakePointer())

        with self.assertRaises(RuntimeError) as caught:
            service.set_rotation_directions(base_dir=0, alt_dir=1)
        self.assertIn("base_dir", str(caught.exception))
        self.assertEqual(self.config["servo"]["base_dir"], 1)

    def test_directions_can_be_fixed_while_the_servo_is_away(self):
        # The config is what the next connection attempt builds from, so a
        # correction made now still applies once the bus comes back.
        built = []

        def factory(cfg):
            first_attempt = not built
            built.append(dict(cfg["servo"]))
            return FakePointer(fail_on_open=first_attempt)

        service = self.build(factory)
        service.set_rotation_directions(base_dir=1, alt_dir=-1)

        service._servo_retry_after = 0.0
        self.assertTrue(service._try_open_pointer())
        self.assertEqual(built[-1]["alt_dir"], -1)

    def test_trim_offsets_round_trip(self):
        pointer = FakePointer()
        service = self.build(lambda cfg: pointer, save_config=lambda cfg: None)

        service.set_offsets(az_offset_deg=1.5, alt_offset_deg=-2.0)

        self.assertEqual(pointer.offsets, (1.5, -2.0))
        self.assertEqual(service.calibration()["az_offset_deg"], 1.5)
        self.assertEqual(service.calibration()["alt_offset_deg"], -2.0)

    def test_an_assumed_reference_is_flagged_until_a_real_one_is_saved(self):
        # The UI leads with a "not calibrated yet" banner on the strength of
        # this, so it has to clear the moment a pose is actually measured.
        pointer = FakePointer(ticks=(1234, -567))
        service = self.build(
            lambda cfg: pointer,
            servo=dict(pointer_web.UNCALIBRATED_SERVO_REFERENCE),
        )
        self.assertTrue(service.calibration()["reference_is_assumed"])

        service.set_reference_pose(90.0, 10.0)

        self.assertFalse(service.calibration()["reference_is_assumed"])

    def test_calibration_fills_in_defaults_for_an_unconfigured_servo(self):
        service = self.build(lambda cfg: FakePointer(), servo={"base_reference_ticks": None})

        calibration = service.calibration()
        self.assertIsNone(calibration["base_reference_ticks"])
        self.assertEqual(calibration["az_offset_deg"], 0.0)
        self.assertFalse(calibration["persisted"])


if __name__ == "__main__":
    unittest.main()
