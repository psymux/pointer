import unittest

from pointer_display import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    PANEL_HEIGHT,
    PANEL_WIDTH,
    DisplayService,
    FrameContent,
    content_from_status,
    format_display_distance,
    image_to_buffer,
    parse_pin,
    render_frame,
)

FRAME_BYTES = ((PANEL_WIDTH + 7) // 8) * PANEL_HEIGHT


class RecordingPanel:
    """Stands in for the e-Paper so the service can be tested off-hardware."""

    def __init__(self):
        self.calls = []

    def display_base(self, buffer):
        self.calls.append(("full", len(buffer)))

    def display_partial(self, buffer):
        self.calls.append(("partial", len(buffer)))

    def sleep(self):
        pass

    def close(self):
        pass


class ParsePinTest(unittest.TestCase):
    def test_banks_are_32_lines_apart(self):
        self.assertEqual(("/dev/gpiochip1", 226), parse_pin("PH2"))
        self.assertEqual(("/dev/gpiochip1", 262), parse_pin("PI6"))
        self.assertEqual(("/dev/gpiochip1", 0), parse_pin("PA0"))

    def test_pl_bank_lives_on_the_other_chip(self):
        self.assertEqual(("/dev/gpiochip0", 3), parse_pin("PL3"))

    def test_explicit_chip_and_offset(self):
        self.assertEqual(("/dev/gpiochip1", 226), parse_pin("gpiochip1:226"))

    def test_rejects_nonsense(self):
        for value in ("", "H2", "PH99", "banana"):
            with self.assertRaises(ValueError):
                parse_pin(value)


class FormatDistanceTest(unittest.TestCase):
    def test_satellites_stay_in_kilometres(self):
        self.assertEqual("428 km", format_display_distance(428.0, "km"))
        self.assertEqual("384,400 km", format_display_distance(384400.0, "km"))

    def test_planets_and_spacecraft_use_au(self):
        self.assertEqual("0.524 AU", format_display_distance(0.524, "au"))
        self.assertEqual("167.3 AU", format_display_distance(167.3, "au"))

    def test_stars_fall_through_to_light_years(self):
        # Sirius, roughly 8.6 ly out.
        self.assertEqual("8.6 ly", format_display_distance(546000.0, "au"))

    def test_missing_or_invalid_values_yield_none(self):
        self.assertIsNone(format_display_distance(None, "km"))
        self.assertIsNone(format_display_distance(1.0, None))
        self.assertIsNone(format_display_distance(float("nan"), "km"))
        self.assertIsNone(format_display_distance(-5.0, "km"))

    def test_unknown_units_pass_through(self):
        self.assertEqual("12 pc", format_display_distance(12, "pc"))


class ContentFromStatusTest(unittest.TestCase):
    def test_tracked_target(self):
        content = content_from_status(
            {"state": {"display_name": "Mars", "distance": 0.5, "distance_unit": "au"}}
        )
        self.assertEqual("Mars", content.target_name)
        self.assertEqual("0.500 AU", content.distance_text)

    def test_target_without_a_distance_gets_a_note(self):
        content = content_from_status({"state": {"display_name": "Orion"}})
        self.assertEqual("Orion", content.target_name)
        self.assertIsNone(content.distance_text)
        self.assertTrue(content.note)

    def test_error_and_idle_states(self):
        self.assertEqual("boom", content_from_status({"error": "boom"}).note)
        self.assertIsNone(content_from_status({}).target_name)
        self.assertTrue(content_from_status(None).note)


class RenderTest(unittest.TestCase):
    def test_frame_is_landscape_and_one_bit(self):
        image = render_frame(FrameContent("ISS (ZARYA)", "428 km"))
        self.assertEqual((FRAME_WIDTH, FRAME_HEIGHT), image.size)
        self.assertEqual("1", image.mode)

    def test_buffer_matches_the_panel_geometry(self):
        image = render_frame(FrameContent("ISS (ZARYA)", "428 km"))
        self.assertEqual(FRAME_BYTES, len(image_to_buffer(image)))
        self.assertEqual(FRAME_BYTES, len(image_to_buffer(image, rotate=180)))

    def test_long_names_still_fit(self):
        image = render_frame(FrameContent("LEMUR-2-NEUROSPICY", "512 km"))
        self.assertEqual(FRAME_BYTES, len(image_to_buffer(image)))

    def test_rejects_wrong_sized_images(self):
        from PIL import Image

        with self.assertRaises(ValueError):
            image_to_buffer(Image.new("1", (100, 100), 1))

    def test_rejects_unsupported_rotation(self):
        image = render_frame(FrameContent("X", "1 km"))
        with self.assertRaises(ValueError):
            image_to_buffer(image, rotate=90)

    def test_footer_is_drawn_without_changing_the_geometry(self):
        plain = render_frame(FrameContent("ISS (ZARYA)", "428 km"))
        footed = render_frame(
            FrameContent("ISS (ZARYA)", "428 km", footer="http://192.168.1.50:8765")
        )
        self.assertEqual(plain.size, footed.size)
        self.assertEqual(FRAME_BYTES, len(image_to_buffer(footed)))
        self.assertNotEqual(plain.tobytes(), footed.tobytes())

    def test_footer_occupies_the_bottom_strip(self):
        content = FrameContent("ISS (ZARYA)", "428 km", footer="http://192.168.1.50:8765")
        footed = render_frame(content)
        plain = render_frame(FrameContent("ISS (ZARYA)", "428 km"))
        strip = (0, FRAME_HEIGHT - 14, FRAME_WIDTH, FRAME_HEIGHT)
        inked = footed.crop(strip).tobytes()
        # Ink appears at the bottom, and only because of the footer. In mode
        # "1" an all-white row packs to 0xff bytes.
        self.assertNotEqual(plain.crop(strip).tobytes(), inked)
        self.assertNotEqual(b"\xff" * len(inked), inked)

    def test_a_long_url_is_truncated_rather_than_overflowing(self):
        content = FrameContent(
            "ISS (ZARYA)", "428 km", footer="http://a-very-long-hostname.local:8765/x/y/z"
        )
        self.assertEqual(FRAME_BYTES, len(image_to_buffer(render_frame(content))))


class DisplayServiceTest(unittest.TestCase):
    def _service(self, panel, status, **overrides):
        config = {
            "poll_seconds": 0.01,
            "min_refresh_seconds": 0.0,
            "full_refresh_every": 2,
        }
        config.update(overrides)
        return DisplayService(lambda: status, config=config, panel=panel)

    def test_first_refresh_is_full_then_partials(self):
        panel = RecordingPanel()
        status = {"state": {"display_name": "A", "distance": 1.0, "distance_unit": "km"}}
        service = self._service(panel, status)
        service._tick()
        # Same target, distance ticking over: the cheap case partials exist for.
        status["state"]["distance"] = 2.0
        service._tick()
        status["state"]["distance"] = 3.0
        service._tick()

        self.assertEqual(
            [("full", FRAME_BYTES), ("partial", FRAME_BYTES), ("partial", FRAME_BYTES)],
            panel.calls,
        )

    def test_full_refresh_recurs_to_clear_ghosting(self):
        panel = RecordingPanel()
        status = {"state": {"display_name": "A", "distance": 1.0, "distance_unit": "km"}}
        service = self._service(panel, status)
        for index in range(5):
            status["state"]["distance"] = float(index + 1)
            service._tick()
        self.assertEqual(["full", "partial", "partial", "full", "partial"],
                         [kind for kind, _ in panel.calls])

    def test_retargeting_uses_a_full_refresh(self):
        panel = RecordingPanel()
        status = {"state": {"display_name": "A", "distance": 1.0, "distance_unit": "km"}}
        service = self._service(panel, status)
        service._tick()
        status["state"]["distance"] = 2.0
        service._tick()

        # The name block changes wholesale, so this must not be a partial.
        status["state"]["display_name"] = "B"
        service._tick()
        self.assertEqual(["full", "partial", "full"], [kind for kind, _ in panel.calls])

        # ...and the partial counter restarts from the new full frame.
        status["state"]["distance"] = 3.0
        service._tick()
        self.assertEqual("partial", panel.calls[-1][0])

    def test_unchanged_content_does_not_refresh(self):
        panel = RecordingPanel()
        status = {"state": {"display_name": "A", "distance": 1.0, "distance_unit": "km"}}
        service = self._service(panel, status)
        service._tick()
        service._tick()
        service._tick()
        self.assertEqual(1, len(panel.calls))

    def test_throttle_defers_rather_than_drops_a_change(self):
        panel = RecordingPanel()
        status = {"state": {"display_name": "A", "distance": 1.0, "distance_unit": "km"}}
        service = self._service(panel, status, min_refresh_seconds=3600.0)
        service._tick()
        self.assertEqual(1, len(panel.calls))

        # The distance moves while the target stays put; the update must
        # survive the throttle window rather than being discarded.
        status["state"]["distance"] = 2.0
        service._tick()
        self.assertEqual(1, len(panel.calls))
        self.assertIsNotNone(service._pending)

        service.min_refresh_seconds = 0.0
        service._tick()
        self.assertEqual(2, len(panel.calls))

    def test_a_new_target_refreshes_through_the_throttle(self):
        panel = RecordingPanel()
        status = {"state": {"display_name": "A", "distance": 1.0, "distance_unit": "km"}}
        service = self._service(panel, status, min_refresh_seconds=3600.0)
        service._tick()
        self.assertEqual(1, len(panel.calls))

        # Retargeting must not wait out the throttle.
        status["state"]["display_name"] = "B"
        service._tick()
        self.assertEqual(2, len(panel.calls))
        self.assertIsNone(service._pending)

        # ...but the distance alone still does.
        status["state"]["distance"] = 2.0
        service._tick()
        self.assertEqual(2, len(panel.calls))

    def test_losing_the_target_also_refreshes_immediately(self):
        panel = RecordingPanel()
        status = {"state": {"display_name": "A", "distance": 1.0, "distance_unit": "km"}}
        service = self._service(panel, status, min_refresh_seconds=3600.0)
        service._tick()

        status["state"] = None
        status["error"] = "target below the horizon"
        service._tick()
        self.assertEqual(2, len(panel.calls))

    def test_a_deferred_frame_is_not_recorded_as_the_wrong_target(self):
        panel = RecordingPanel()
        status = {"state": {"display_name": "A", "distance": 1.0, "distance_unit": "km"}}
        service = self._service(panel, status, min_refresh_seconds=3600.0)
        service._tick()

        # A distance change is deferred, then the distance reverts before the
        # throttle expires. Whatever finally reaches the panel is what
        # _last_rendered must record, or the next change is compared against a
        # frame that was never drawn and gets dropped.
        status["state"]["distance"] = 2.0
        service._tick()
        status["state"]["distance"] = 1.0
        service.min_refresh_seconds = 0.0
        service._tick()

        self.assertEqual(service._pending, None)
        self.assertEqual("2.00 km", service._last_rendered.distance_text)

        status["state"]["distance"] = 3.0
        service._tick()
        self.assertEqual("3.00 km", service._last_rendered.distance_text)

    def test_a_broken_panel_does_not_keep_retrying(self):
        class BrokenPanel(RecordingPanel):
            def display_base(self, buffer):
                raise RuntimeError("no panel")

        panel = BrokenPanel()
        status = {"state": {"display_name": "A", "distance": 1.0, "distance_unit": "km"}}
        service = self._service(panel, status)
        service._tick()
        status["state"]["display_name"] = "B"
        service._tick()
        self.assertTrue(service._failed)

    def test_status_errors_are_swallowed(self):
        def explode():
            raise RuntimeError("status unavailable")

        service = DisplayService(explode, config={"poll_seconds": 0.01}, panel=RecordingPanel())
        service._tick()  # must not raise
        self.assertFalse(service._failed)


class FooterTest(unittest.TestCase):
    def _service(self, panel, status, footer_provider, **overrides):
        config = {"poll_seconds": 0.01, "min_refresh_seconds": 0.0}
        config.update(overrides)
        return DisplayService(
            lambda: status, config=config, panel=panel, footer_provider=footer_provider
        )

    def test_footer_reaches_the_rendered_frame(self):
        status = {"state": {"display_name": "A", "distance": 1.0, "distance_unit": "km"}}
        service = self._service(RecordingPanel(), status, lambda: "http://10.0.0.5:8765")
        service._tick()
        self.assertEqual("http://10.0.0.5:8765", service._last_rendered.footer)

    def test_a_changed_address_redraws_the_panel(self):
        panel = RecordingPanel()
        status = {"state": {"display_name": "A", "distance": 1.0, "distance_unit": "km"}}
        url = ["http://10.0.0.5:8765"]
        service = self._service(panel, status, lambda: url[0])
        service._tick()
        self.assertEqual(1, len(panel.calls))

        # The whole point: DHCP moves the board and the panel follows.
        url[0] = "http://10.0.0.9:8765"
        service._tick()
        self.assertEqual(2, len(panel.calls))
        self.assertEqual("http://10.0.0.9:8765", service._last_rendered.footer)

    def test_an_address_change_is_not_treated_as_retargeting(self):
        panel = RecordingPanel()
        status = {"state": {"display_name": "A", "distance": 1.0, "distance_unit": "km"}}
        url = ["http://10.0.0.5:8765"]
        service = self._service(panel, status, lambda: url[0], min_refresh_seconds=3600.0)
        service._tick()

        # Same target, so the redraw waits its turn rather than jumping the
        # throttle and spending a full refresh.
        url[0] = "http://10.0.0.9:8765"
        service._tick()
        self.assertEqual(1, len(panel.calls))
        self.assertIsNotNone(service._pending)

    def test_a_broken_footer_provider_still_draws_the_frame(self):
        def explode():
            raise OSError("no route to host")

        panel = RecordingPanel()
        status = {"state": {"display_name": "A", "distance": 1.0, "distance_unit": "km"}}
        service = self._service(panel, status, explode)
        service._tick()
        self.assertEqual(1, len(panel.calls))
        self.assertEqual("A", service._last_rendered.target_name)
        self.assertIsNone(service._last_rendered.footer)


class DisplayStatusTest(unittest.TestCase):
    def _service(self, panel, status, **overrides):
        config = {"poll_seconds": 0.01, "min_refresh_seconds": 0.0}
        config.update(overrides)
        return DisplayService(lambda: status, config=config, panel=panel)

    def test_reports_nothing_drawn_before_the_first_refresh(self):
        status = {"state": {"display_name": "A", "distance": 1.0, "distance_unit": "km"}}
        report = self._service(RecordingPanel(), status).status()
        self.assertTrue(report["enabled"])
        self.assertTrue(report["attached"])
        self.assertIsNone(report["target_name"])
        self.assertIsNone(report["seconds_since_refresh"])

    def test_reports_what_reached_the_panel(self):
        status = {"state": {"display_name": "Mars", "distance": 0.5, "distance_unit": "au"}}
        service = self._service(RecordingPanel(), status)
        service._tick()
        report = service.status()
        self.assertEqual("Mars", report["target_name"])
        self.assertEqual("0.500 AU", report["distance_text"])
        self.assertFalse(report["update_pending"])
        self.assertIsNotNone(report["seconds_since_refresh"])

    def test_reports_the_panel_lagging_the_tracker(self):
        status = {"state": {"display_name": "Mars", "distance": 0.5, "distance_unit": "au"}}
        service = self._service(RecordingPanel(), status, min_refresh_seconds=3600.0)
        service._tick()

        # The tracker has moved on but the throttle holds the panel back; the
        # report must describe the panel, not the tracker.
        status["state"]["distance"] = 0.9
        service._tick()
        report = service.status()
        self.assertEqual("0.500 AU", report["distance_text"])
        self.assertTrue(report["update_pending"])

    def test_reports_a_dead_panel(self):
        class BrokenPanel(RecordingPanel):
            def display_base(self, buffer):
                raise RuntimeError("no panel")

        status = {"state": {"display_name": "A", "distance": 1.0, "distance_unit": "km"}}
        service = self._service(BrokenPanel(), status)
        service._tick()
        report = service.status()
        self.assertTrue(report["failed"])
        self.assertFalse(report["attached"])
        self.assertTrue(report["error"])


if __name__ == "__main__":
    unittest.main()


class WebUrlTest(unittest.TestCase):
    def test_wildcard_binds_resolve_to_a_reachable_address(self):
        from unittest import mock

        import pointer_web

        with mock.patch.object(pointer_web, "_detect_lan_ip", return_value="10.0.0.5"):
            self.assertEqual("http://10.0.0.5:8765", pointer_web.web_url("0.0.0.0", 8765))
            self.assertEqual("http://10.0.0.5:8765", pointer_web.web_url("", 8765))

    def test_an_explicit_host_is_used_as_given(self):
        import pointer_web

        self.assertEqual("http://127.0.0.1:9000", pointer_web.web_url("127.0.0.1", 9000))

    def test_falls_back_when_the_address_cannot_be_detected(self):
        from unittest import mock

        import pointer_web

        with mock.patch.object(pointer_web, "_detect_lan_ip", return_value=None):
            self.assertEqual("http://localhost:8765", pointer_web.web_url("0.0.0.0", 8765))


if __name__ == "__main__":
    unittest.main()
