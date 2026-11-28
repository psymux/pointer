import json
import pathlib
import tempfile
import unittest

import main
import pointer_web


class DefaultReferenceTest(unittest.TestCase):
    """A pointer nobody has calibrated yet still has to be drivable.

    Without a reference the servos cannot be commanded at all, which left the
    web UI unable to run the very calibration that would supply one.
    """

    def load(self, payload):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "pointer_config.json"
            path.write_text(json.dumps(payload))
            return main.load_pointer_config(path)

    def test_the_shipped_default_is_a_complete_mapping(self):
        servo = main.default_pointer_config()["servo"]

        self.assertEqual(servo["base_reference_ticks"], 0)
        self.assertEqual(servo["alt_reference_ticks"], 0)
        self.assertTrue(pointer_web.reference_is_assumed(servo))

    def test_a_config_that_predates_the_default_is_filled_in(self):
        # Older versions wrote nulls until --set-reference had been run.
        config = self.load({"servo": {"base_reference_ticks": None, "alt_reference_ticks": None}})

        self.assertTrue(pointer_web.reference_is_assumed(config["servo"]))

    def test_a_real_calibration_is_left_alone(self):
        config = self.load(
            {
                "servo": {
                    "base_reference_ticks": 3233,
                    "alt_reference_ticks": -1548,
                    "base_reference_az_deg": 0.0,
                    "alt_reference_alt_deg": 0.0,
                }
            }
        )

        self.assertEqual(config["servo"]["base_reference_ticks"], 3233)
        self.assertFalse(pointer_web.reference_is_assumed(config["servo"]))

    def test_half_a_calibration_still_counts_as_calibrated(self):
        # One measured axis is enough to mean somebody has been here; only the
        # wholly untouched default gets the "not calibrated" warning.
        config = self.load({"servo": {"alt_reference_ticks": -1548}})

        self.assertFalse(pointer_web.reference_is_assumed(config["servo"]))


if __name__ == "__main__":
    unittest.main()
