"""Waveshare 2.13" mono e-Paper output for the pointer.

Hardware assumed by the defaults:

* Waveshare 2.13" e-Paper HAT (SSD1680 controller, 122x250, black/white)
* seated on the 40-pin header of an OrangePi Zero 2W (Allwinner H618)

The HAT's signals sit on fixed header pins, which map to Allwinner ports as
follows (verified against wiringOP's ``physToGpio_ZERO_2_W`` table and, for the
SPI pins, against the board device tree)::

    header 11  PH2   RST
    header 18  PH4   BUSY
    header 22  PI6   DC
    header 19  PH7   MOSI    -+
    header 21  PH8   MISO     |  driven by the SPI controller
    header 23  PH6   CLK      |  via /dev/spidev1.0
    header 24  PH5   CS0     -+

Chip select is therefore handled in hardware by spidev; only RST, DC and BUSY
are driven as GPIOs.

``spidev`` and ``gpiod`` come from the Debian packages ``python3-spidev`` and
``python3-libgpiod``; the project venv reaches them through a ``.pth`` file
pointing at ``/usr/lib/python3/dist-packages``. Neither import happens until
the panel is actually opened, so this module stays importable (and the
rendering half stays testable) on machines with no display attached.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time
from dataclasses import dataclass, replace

from PIL import Image, ImageDraw, ImageFont

LOGGER = logging.getLogger(__name__)

PANEL_WIDTH = 122
PANEL_HEIGHT = 250

# Landscape orientation: what render_frame() draws before rotation to the
# panel's native portrait layout.
FRAME_WIDTH = PANEL_HEIGHT
FRAME_HEIGHT = PANEL_WIDTH

DEFAULT_PINS = {"reset": "PH2", "dc": "PI6", "busy": "PH4"}
DEFAULT_SPI_BUS = 1
DEFAULT_SPI_DEVICE = 0
# The spidev1_0 overlay caps spi-max-frequency at 1 MHz. A full 4000-byte frame
# still only takes ~32 ms, which is nothing next to a ~2 s panel refresh.
DEFAULT_SPI_SPEED_HZ = 1_000_000

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REGULAR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

# Small enough to stay out of the way, large enough to read an IP off the
# panel from arm's length.
FOOTER_SIZE = 11

AU_KM = 149_597_870.7
LIGHT_YEAR_KM = 9.460_730_472_580_8e12

_PIN_NAME_RE = re.compile(r"^P([A-Z])(\d{1,2})$")


class EPaperError(RuntimeError):
    """Any failure talking to the panel."""


class EPaperTimeout(EPaperError):
    """The BUSY line never went idle — usually wrong pins or no panel."""


def default_display_config() -> dict:
    return {
        "enabled": False,
        "spi_bus": DEFAULT_SPI_BUS,
        "spi_device": DEFAULT_SPI_DEVICE,
        "spi_speed_hz": DEFAULT_SPI_SPEED_HZ,
        "pins": dict(DEFAULT_PINS),
        # Set to 180 if the panel reads upside down for your mounting.
        "rotate": 0,
        "poll_seconds": 2.0,
        # e-Paper wears out with refreshes, and a tracked target's distance
        # changes every tick, so rate-limit rather than chase every change.
        # Switching target bypasses this and redraws immediately.
        "min_refresh_seconds": 30.0,
        # Partial refreshes leave ghosting; periodically do a full one.
        "full_refresh_every": 12,
    }


def parse_pin(name: str) -> tuple[str, int]:
    """Translate a pin name such as ``PH2`` into ``(chip_path, line_offset)``.

    Allwinner banks are 32 lines each (PA=0, PC=64, PH=224, PI=256 ...), all on
    the main pinctrl chip. The separate PL bank lives on its own chip.
    ``gpiochip1:226`` style specs are passed through for anything exotic.
    """
    text = str(name).strip()
    if ":" in text:
        chip, _, offset = text.partition(":")
        chip = chip if chip.startswith("/dev/") else f"/dev/{chip}"
        return chip, int(offset)

    match = _PIN_NAME_RE.match(text.upper())
    if not match:
        raise ValueError(f"Unrecognised GPIO pin name: {name!r}")
    bank, index = match.group(1), int(match.group(2))
    if index > 31:
        raise ValueError(f"GPIO bank index out of range in {name!r}")
    if bank == "L":
        return "/dev/gpiochip0", index
    return "/dev/gpiochip1", (ord(bank) - ord("A")) * 32 + index


class _GpioLines:
    """The RST/DC/BUSY lines, requested through libgpiod v2."""

    def __init__(self, pins: dict[str, str], *, consumer: str = "pointer-epd"):
        import gpiod
        from gpiod.line import Direction, Value

        self._value = Value
        self._resolved = {name: parse_pin(spec) for name, spec in pins.items()}

        by_chip: dict[str, dict[int, object]] = {}
        for name, (chip, offset) in self._resolved.items():
            if name == "busy":
                settings = gpiod.LineSettings(direction=Direction.INPUT)
            else:
                settings = gpiod.LineSettings(
                    direction=Direction.OUTPUT, output_value=Value.INACTIVE
                )
            by_chip.setdefault(chip, {})[offset] = settings

        self._requests: dict[str, object] = {}
        try:
            for chip, config in by_chip.items():
                self._requests[chip] = gpiod.request_lines(
                    chip, consumer=consumer, config=config
                )
        except Exception:
            self.close()
            raise

    def set(self, name: str, value: bool) -> None:
        chip, offset = self._resolved[name]
        level = self._value.ACTIVE if value else self._value.INACTIVE
        self._requests[chip].set_value(offset, level)

    def get(self, name: str) -> bool:
        chip, offset = self._resolved[name]
        return self._requests[chip].get_value(offset) == self._value.ACTIVE

    def close(self) -> None:
        for request in self._requests.values():
            try:
                request.release()
            except Exception:  # pragma: no cover - best-effort teardown
                LOGGER.debug("Failed to release GPIO request", exc_info=True)
        self._requests.clear()


class EPaper2in13:
    """Minimal SSD1680 driver for the 2.13" mono panel.

    Only what the pointer needs: full refresh, partial refresh, and sleep.
    """

    width = PANEL_WIDTH
    height = PANEL_HEIGHT

    # Bytes per row, rounded up to a whole byte (122 px -> 16 bytes).
    _row_bytes = (PANEL_WIDTH + 7) // 8
    _frame_bytes = _row_bytes * PANEL_HEIGHT

    def __init__(
        self,
        *,
        pins: dict[str, str] | None = None,
        spi_bus: int = DEFAULT_SPI_BUS,
        spi_device: int = DEFAULT_SPI_DEVICE,
        spi_speed_hz: int = DEFAULT_SPI_SPEED_HZ,
        busy_timeout_s: float = 30.0,
    ):
        self._pins = dict(pins or DEFAULT_PINS)
        self._spi_bus = spi_bus
        self._spi_device = spi_device
        self._spi_speed_hz = spi_speed_hz
        self._busy_timeout_s = busy_timeout_s
        self._gpio: _GpioLines | None = None
        self._spi = None

    # -- transport -----------------------------------------------------

    def open(self) -> None:
        try:
            import spidev
        except ImportError as exc:  # pragma: no cover - depends on host
            raise EPaperError(
                "spidev is unavailable; install the python3-spidev package"
            ) from exc

        self._gpio = _GpioLines(self._pins)
        try:
            self._spi = spidev.SpiDev()
            self._spi.open(self._spi_bus, self._spi_device)
            self._spi.max_speed_hz = self._spi_speed_hz
            self._spi.mode = 0
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._spi is not None:
            try:
                self._spi.close()
            except Exception:  # pragma: no cover - best-effort teardown
                LOGGER.debug("Failed to close SPI device", exc_info=True)
            self._spi = None
        if self._gpio is not None:
            self._gpio.close()
            self._gpio = None

    def _require_open(self):
        if self._spi is None or self._gpio is None:
            raise EPaperError("Panel is not open")
        return self._spi, self._gpio

    def _command(self, value: int) -> None:
        spi, gpio = self._require_open()
        gpio.set("dc", False)
        spi.writebytes([value & 0xFF])

    def _data(self, values) -> None:
        spi, gpio = self._require_open()
        gpio.set("dc", True)
        payload = [values & 0xFF] if isinstance(values, int) else list(values)
        # Keep each transfer under the spidev buffer limit; chunking only ever
        # splits pixel data, where a CS gap between chunks is harmless.
        for start in range(0, len(payload), 2048):
            spi.writebytes(payload[start : start + 2048])

    def _wait_busy(self) -> None:
        _, gpio = self._require_open()
        deadline = time.monotonic() + self._busy_timeout_s
        # SSD1680 holds BUSY high while it works.
        while gpio.get("busy"):
            if time.monotonic() > deadline:
                raise EPaperTimeout(
                    f"BUSY ({self._pins.get('busy')}) stayed high for "
                    f"{self._busy_timeout_s:g}s; check the panel wiring"
                )
            time.sleep(0.01)

    def reset(self) -> None:
        _, gpio = self._require_open()
        gpio.set("reset", True)
        time.sleep(0.02)
        gpio.set("reset", False)
        time.sleep(0.002)
        gpio.set("reset", True)
        time.sleep(0.02)

    # -- panel setup ---------------------------------------------------

    def _set_window(self, x_start, y_start, x_end, y_end) -> None:
        self._command(0x44)
        self._data([(x_start >> 3) & 0xFF, (x_end >> 3) & 0xFF])
        self._command(0x45)
        self._data(
            [
                y_start & 0xFF,
                (y_start >> 8) & 0xFF,
                y_end & 0xFF,
                (y_end >> 8) & 0xFF,
            ]
        )

    def _set_cursor(self, x, y) -> None:
        self._command(0x4E)
        self._data(x & 0xFF)
        self._command(0x4F)
        self._data([y & 0xFF, (y >> 8) & 0xFF])

    def init(self) -> None:
        self.reset()
        self._wait_busy()

        self._command(0x12)  # software reset
        self._wait_busy()

        self._command(0x01)  # driver output control
        self._data([(self.height - 1) & 0xFF, ((self.height - 1) >> 8) & 0xFF, 0x00])

        self._command(0x11)  # data entry mode: X+, Y+
        self._data(0x03)

        self._set_window(0, 0, self.width - 1, self.height - 1)
        self._set_cursor(0, 0)

        self._command(0x3C)  # border waveform
        self._data(0x05)

        self._command(0x21)  # display update control
        self._data([0x00, 0x80])

        self._command(0x18)  # use the built-in temperature sensor
        self._data(0x80)

        self._wait_busy()

    # -- drawing -------------------------------------------------------

    def _check_buffer(self, buffer) -> None:
        if len(buffer) != self._frame_bytes:
            raise ValueError(
                f"Frame buffer must be {self._frame_bytes} bytes, got {len(buffer)}"
            )

    def _turn_on(self, *, partial: bool) -> None:
        self._command(0x22)
        self._data(0xFF if partial else 0xF7)
        self._command(0x20)
        self._wait_busy()

    def display_base(self, buffer) -> None:
        """Full refresh that also seeds the reference image partials diff against."""
        self._check_buffer(buffer)
        self._command(0x24)
        self._data(buffer)
        self._command(0x26)
        self._data(buffer)
        self._turn_on(partial=False)

    def display_partial(self, buffer) -> None:
        self._check_buffer(buffer)
        _, gpio = self._require_open()

        # A short RST pulse puts the controller into partial-update mode.
        gpio.set("reset", False)
        time.sleep(0.001)
        gpio.set("reset", True)

        self._command(0x3C)  # border waveform for partial
        self._data(0x80)

        self._command(0x01)
        self._data([(self.height - 1) & 0xFF, ((self.height - 1) >> 8) & 0xFF, 0x00])

        self._command(0x11)
        self._data(0x03)

        self._set_window(0, 0, self.width - 1, self.height - 1)
        self._set_cursor(0, 0)

        self._command(0x24)
        self._data(buffer)
        self._turn_on(partial=True)

    def clear(self, colour: int = 0xFF) -> None:
        self.display_base(bytearray([colour & 0xFF]) * self._frame_bytes)

    def sleep(self) -> None:
        self._command(0x10)  # deep sleep
        self._data(0x01)
        time.sleep(0.1)


def image_to_buffer(image: Image.Image, *, rotate: int = 0) -> bytearray:
    """Pack a 1-bit PIL image into the panel's frame buffer layout.

    Accepts either the panel's native portrait size or the landscape frame
    render_frame() produces, which is rotated into place here.
    """
    if rotate not in (0, 180):
        raise ValueError("rotate must be 0 or 180")

    frame = image
    if frame.size == (FRAME_WIDTH, FRAME_HEIGHT):
        frame = frame.rotate(90, expand=True)
    elif frame.size != (PANEL_WIDTH, PANEL_HEIGHT):
        raise ValueError(
            f"Image must be {PANEL_WIDTH}x{PANEL_HEIGHT} or "
            f"{FRAME_WIDTH}x{FRAME_HEIGHT}, got {frame.size[0]}x{frame.size[1]}"
        )
    if rotate == 180:
        frame = frame.rotate(180)
    # Mode "1" packs 8 pixels per byte, rows padded to a byte boundary, with
    # 1 = white — which is exactly what the SSD1680 expects.
    return bytearray(frame.convert("1").tobytes("raw"))


# -- content ------------------------------------------------------------


def format_display_distance(distance, unit) -> str | None:
    """Render a distance for the panel, scaling km -> AU -> light years.

    Returns None when there is nothing meaningful to show, so callers can fall
    back to a note instead.
    """
    if distance is None or not unit:
        return None
    try:
        value = float(distance)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value) or value < 0:
        return None

    unit = str(unit).strip().lower()
    if unit == "km":
        km = value
    elif unit == "au":
        km = value * AU_KM
    else:
        return f"{value:g} {unit}"

    if km < 10:
        return f"{km:.2f} km"
    if km < 1e7:
        return f"{km:,.0f} km"

    au = km / AU_KM
    if au < 10:
        return f"{au:.3f} AU"
    if au < 1000:
        return f"{au:,.1f} AU"

    ly = km / LIGHT_YEAR_KM
    if ly < 100:
        return f"{ly:.1f} ly"
    return f"{ly:,.0f} ly"


@dataclass(frozen=True)
class FrameContent:
    """Everything the panel shows, and the change-detection key for refreshes."""

    target_name: str | None = None
    distance_text: str | None = None
    note: str | None = None
    # Where to reach the web UI. Part of the change key so the panel redraws
    # by itself if DHCP moves the board to a new address.
    footer: str | None = None


def _truncate(draw, text, font, max_width):
    if draw.textlength(text, font=font) <= max_width:
        return text
    ellipsis = "…"
    trimmed = text
    while trimmed and draw.textlength(trimmed + ellipsis, font=font) > max_width:
        trimmed = trimmed[:-1]
    return (trimmed + ellipsis) if trimmed else ellipsis


def _wrap(draw, text, font, max_width):
    lines: list[str] = []
    current = ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if not current or draw.textlength(candidate, font=font) <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


def _fit_block(draw, text, font_path, max_width, max_lines, max_size, min_size):
    """Largest font size at which `text` wraps into at most `max_lines`."""
    for size in range(max_size, min_size - 1, -1):
        font = ImageFont.truetype(font_path, size)
        lines = _wrap(draw, text, font, max_width)
        if len(lines) <= max_lines and all(
            draw.textlength(line, font=font) <= max_width for line in lines
        ):
            return font, lines
    font = ImageFont.truetype(font_path, min_size)
    lines = _wrap(draw, text, font, max_width)[:max_lines]
    return font, [_truncate(draw, line, font, max_width) for line in lines]


def render_frame(content: FrameContent) -> Image.Image:
    """Draw the landscape frame: target name on top, distance below a rule."""
    image = Image.new("1", (FRAME_WIDTH, FRAME_HEIGHT), 1)
    draw = ImageDraw.Draw(image)

    margin = 5
    inner = FRAME_WIDTH - 2 * margin
    rule_y = 68

    name = (content.target_name or "").strip() or "No target"
    name_font, name_lines = _fit_block(
        draw, name, FONT_BOLD, inner, max_lines=2, max_size=30, min_size=13
    )

    name_height = len(name_lines) * (name_font.size + 2)
    y = max(margin, (rule_y - name_height) // 2)
    for line in name_lines:
        draw.text((margin, y), line, font=name_font, fill=0)
        y += name_font.size + 2

    draw.line((margin, rule_y, FRAME_WIDTH - margin, rule_y), fill=0, width=2)

    footer = (content.footer or "").strip()
    footer_font = None
    footer_line = ""
    footer_height = 0
    if footer:
        footer_font = ImageFont.truetype(FONT_REGULAR, FOOTER_SIZE)
        footer_line = _truncate(draw, footer, footer_font, inner)
        footer_height = FOOTER_SIZE + 3

    below_top = rule_y + 6
    below_height = FRAME_HEIGHT - below_top - margin - footer_height

    if content.distance_text:
        font, lines = _fit_block(
            draw,
            content.distance_text,
            FONT_BOLD,
            inner,
            max_lines=1,
            max_size=34,
            min_size=14,
        )
    else:
        font, lines = _fit_block(
            draw,
            content.note or "distance unavailable",
            FONT_REGULAR,
            inner,
            max_lines=2,
            max_size=18,
            min_size=11,
        )

    block_height = len(lines) * (font.size + 2)
    y = below_top + max(0, (below_height - block_height) // 2)
    for line in lines:
        draw.text((margin, y), line, font=font, fill=0)
        y += font.size + 2

    if footer_font is not None:
        draw.text(
            (margin, FRAME_HEIGHT - margin - FOOTER_SIZE),
            footer_line,
            font=footer_font,
            fill=0,
        )

    return image


def content_from_status(status: dict | None) -> FrameContent:
    """Map PointerTrackingService.status() onto what the panel should show."""
    if status is None:
        return FrameContent(note="Pointer starting…")

    state = status.get("state")
    if state:
        name = state.get("display_name") or "Unknown target"
        distance = format_display_distance(
            state.get("distance"), state.get("distance_unit")
        )
        note = None if distance else "distance unavailable"
        return FrameContent(target_name=name, distance_text=distance, note=note)

    error = status.get("error")
    if error:
        return FrameContent(note=str(error))
    return FrameContent(note="No target selected")


# -- service ------------------------------------------------------------


class DisplayService:
    """Background thread that keeps the panel in step with the tracking loop.

    Failures are logged and swallowed: a broken panel must never take the
    pointer down with it.
    """

    def __init__(
        self,
        status_provider,
        *,
        config: dict | None = None,
        panel=None,
        footer_provider=None,
    ):
        settings = default_display_config()
        settings.update(config or {})

        self._status_provider = status_provider
        self._footer_provider = footer_provider
        self._panel = panel
        self._owns_panel = panel is None
        self._settings = settings

        self.poll_seconds = float(settings["poll_seconds"])
        self.min_refresh_seconds = float(settings["min_refresh_seconds"])
        self.full_refresh_every = int(settings["full_refresh_every"])
        self.rotate = int(settings.get("rotate", 0))

        self._pending: FrameContent | None = None
        self._last_rendered: FrameContent | None = None
        self._last_refresh: float | None = None
        self._partials_since_full = 0
        self._failed = False
        # Guards the fields above so status() cannot observe a half-applied
        # update. Never held across a panel refresh, which takes seconds.
        self._state_lock = threading.Lock()

        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._run, name="pointer-display", daemon=True
        )

    def start(self) -> None:
        if self._panel is None:
            self._panel = EPaper2in13(
                pins=self._settings["pins"],
                spi_bus=int(self._settings["spi_bus"]),
                spi_device=int(self._settings["spi_device"]),
                spi_speed_hz=int(self._settings["spi_speed_hz"]),
            )
            self._panel.open()
            self._panel.init()
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        if self._panel is not None and self._owns_panel:
            try:
                self._panel.sleep()
            except Exception:
                LOGGER.debug("Failed to put panel to sleep", exc_info=True)
            self._panel.close()
            self._panel = None

    def _run(self) -> None:
        # Draw once straight away rather than waiting out the first poll.
        self._tick()
        while not self._stop.wait(self.poll_seconds):
            self._tick()

    def _tick(self) -> None:
        if self._failed:
            return
        try:
            content = content_from_status(self._status_provider())
        except Exception:
            LOGGER.exception("Failed to read pointer status for the display")
            return

        if self._footer_provider is not None:
            try:
                content = replace(content, footer=self._footer_provider())
            except Exception:
                # A footer is a nicety; losing it must not cost us the frame.
                LOGGER.debug("Failed to resolve the display footer", exc_info=True)

        with self._state_lock:
            if content != self._last_rendered:
                self._pending = content
            if self._pending is None:
                return

        now = time.monotonic()
        # Retargeting is the one update worth spending a refresh on straight
        # away: the panel would otherwise name the old target for up to
        # min_refresh_seconds, which reads as the pointer having ignored you.
        # A distance ticking over is not news and still waits its turn.
        if (
            not self._is_new_target(self._pending)
            and self._last_refresh is not None
            and now - self._last_refresh < self.min_refresh_seconds
        ):
            return

        pushed = self._pending
        try:
            self._push(pushed)
        except Exception:
            # One bad refresh is worth retrying; a persistent fault is not.
            LOGGER.exception("e-Paper refresh failed; disabling the display")
            with self._state_lock:
                self._failed = True
            return
        with self._state_lock:
            self._pending = None
            # Record what actually reached the panel, which is not always the
            # newest status: a change can be pending while the status reverts.
            self._last_rendered = pushed
            self._last_refresh = now

    def _is_new_target(self, content: FrameContent) -> bool:
        if self._last_rendered is None:
            return True
        return content.target_name != self._last_rendered.target_name

    def status(self) -> dict:
        """What the panel is actually showing, for the web UI.

        Reports the panel's own view rather than the tracker's: the two differ
        while an update waits out the refresh throttle, and that gap is exactly
        what someone looking at this is trying to explain.
        """
        with self._state_lock:
            rendered = self._last_rendered
            last_refresh = self._last_refresh
            pending = self._pending is not None
            failed = self._failed

        age = None if last_refresh is None else time.monotonic() - last_refresh
        return {
            "enabled": True,
            "attached": self._panel is not None and not failed,
            "failed": failed,
            "error": "Panel stopped responding; refreshes disabled." if failed else None,
            "target_name": rendered.target_name if rendered else None,
            "distance_text": rendered.distance_text if rendered else None,
            "note": rendered.note if rendered else None,
            "seconds_since_refresh": age,
            "update_pending": pending,
            "min_refresh_seconds": self.min_refresh_seconds,
        }

    def _push(self, content: FrameContent) -> None:
        buffer = image_to_buffer(render_frame(content), rotate=self.rotate)
        # Retargeting replaces the whole name block, which is where partial
        # refreshes ghost worst, so spend a full refresh on it. This also
        # covers the first frame, when there is nothing to diff against.
        full = (
            self._is_new_target(content)
            or self._partials_since_full >= self.full_refresh_every
        )
        if full:
            self._panel.display_base(buffer)
            self._partials_since_full = 0
        else:
            self._panel.display_partial(buffer)
            self._partials_since_full += 1


def selftest(config: dict | None = None) -> None:
    """Prove the wiring: reset the panel, confirm BUSY responds, draw a frame."""
    settings = default_display_config()
    settings.update(config or {})

    panel = EPaper2in13(
        pins=settings["pins"],
        spi_bus=int(settings["spi_bus"]),
        spi_device=int(settings["spi_device"]),
        spi_speed_hz=int(settings["spi_speed_hz"]),
        busy_timeout_s=10.0,
    )
    pins = settings["pins"]
    print(f"SPI      /dev/spidev{settings['spi_bus']}.{settings['spi_device']}")
    for name in ("reset", "dc", "busy"):
        chip, offset = parse_pin(pins[name])
        print(f"{name:8s} {pins[name]:6s} {chip} line {offset}")

    panel.open()
    try:
        print("BUSY before reset:", "high" if panel._gpio.get("busy") else "low")
        panel.reset()
        panel.init()
        print("Panel initialised; BUSY responded.")
        panel.display_base(
            image_to_buffer(
                render_frame(
                    FrameContent(
                        target_name="Display OK",
                        distance_text=None,
                        note="pointer e-paper self-test",
                    )
                ),
                rotate=int(settings.get("rotate", 0)),
            )
        )
        print("Test frame drawn.")
        panel.sleep()
    finally:
        panel.close()


def _main(argv=None) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--selftest", action="store_true", help="Talk to the panel and draw a test frame."
    )
    parser.add_argument(
        "--preview",
        metavar="PATH",
        help="Render a sample frame to a PNG instead, with no hardware involved.",
    )
    parser.add_argument("--name", default="ISS (ZARYA)", help="Target name for --preview.")
    parser.add_argument("--distance", type=float, default=428.0)
    parser.add_argument("--distance-unit", default="km")
    parser.add_argument("--config", help="JSON file holding a 'display' section.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    settings = {}
    if args.config:
        with open(args.config) as handle:
            settings = json.load(handle).get("display", {})

    if args.preview:
        content = FrameContent(
            target_name=args.name,
            distance_text=format_display_distance(args.distance, args.distance_unit),
        )
        render_frame(content).save(args.preview)
        print(f"Wrote {args.preview}")
        return 0

    if args.selftest:
        selftest(settings)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(_main())
