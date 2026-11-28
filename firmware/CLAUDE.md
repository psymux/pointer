# Pointer firmware

ESP32 firmware for a 2-axis desk pointer that aims at solar-system objects.
Arduino framework, built with PlatformIO. Repo: github.com/psymux/pointer (this is `firmware/`).

## Build, flash, monitor

- Build + flash: `pio run -e tdisplay -t upload`
- Serial monitor: `pio device monitor -e tdisplay` (115200 baud)
- After any change, build, flash and read the serial output to check it before saying it works.
- Monitor commands: `scan`, `az <0-4095>`, `el <0-4095>`, `info` (mode/torque/limits/protection/status), `regs` (raw register dump 0-79), `torque 0|1`.
- Status line per axis: position, voltage, load %, current mA, status byte (0x20 = overload).

## Hardware

- Current prototype board: original TTGO T-Display (classic ESP32-D0WDQ6, 1.14" ST7789 over SPI, CH9102 USB-serial). Env `tdisplay`.
- Next board: LilyGO T-Display-S3 (ESP32-S3, 1.9" ST7789 over 8-bit parallel, native USB). Env `tdisplay-s3`.
- Final product: custom ESP32-S3 PCB with an e-ink display, 3 buttons, single USB-C. Keep display code behind an interface so it can be swapped.
- Servos: 2 × Feetech STS3215, 12 V variant, run at 5 V from USB for now. Half-duplex TTL serial bus, 1 Mbps, factory ID 1, 4096 counts/rev.

## Servo wiring (one servo per UART, one GPIO each)

| Axis | T-Display | T-Display-S3 | UART |
|---|---|---|---|
| Azimuth | GPIO25 | GPIO10 | Serial1 |
| Elevation | GPIO26 | GPIO11 | Serial2 |

- RX and TX on the same GPIO: Arduino-ESP32 3.3.11+ switches it to open-drain one-wire mode automatically.
- Each data line has a 1-2.2 kΩ pull-up to 3V3 (required in one-wire mode). The servo's data line idles at ~3.0 V on its own.
- Servo power: board 5V pad, common GND.

## Status (28 Nov 2026) and decisions so far

- Firmware builds cleanly for both envs on Arduino-ESP32 core 4.0.0 (pioarduino stable).
- First run on hardware (28 Nov 2026, tdisplay): boots and prints `AZ: servo ID 1 on GPIO25`, `EL: no servo found on GPIO26`.
- **The 12 V STS3215 does not move at 5 V.** At 4.8 V it answers on the bus and accepts moves, but the motor stage never switches on: load reads -100% with 0 mA, position doesn't change, and after 2 s it trips the overload alarm (status 0x20, red LED flashing, torque cut to 20%). Same servo on 12 V moves fine: 3603→2049 in ~1.5 s, ≤78 mA unloaded, ±1 count. So the "5 V from USB" decision below is wrong for this variant. Not yet decided between:
  - **12 V**: ~47% drive while moving, settles within ±1 count.
  - **9 V** (also tested, works): same speed (it's capped by the firmware's speed 1500, ~0.45 s per 1000 counts), but ~62% drive while moving, so less headroom for a heavier pointer or faster moves; settles 3-5 counts short (~0.3-0.4°); ≤117 mA unloaded, supply dipped 9.0→8.8 V while moving.
  - or the 7.4 V STS3215 variant.
- Bench servo now powered from a separate 12 V supply (red to supply +, supply − to board G); its red wire is off the board's 5V pad.
- An overload alarm latches: `torque 0` then a move (which re-enables torque) clears it. Set the goal to the present position before re-enabling, or it jumps to the old goal.
- The T-Display is on COM5 on this PC; COM3/COM4 are Bluetooth serial ports that auto-detect picks wrongly, so the `tdisplay` env sets `upload_port`/`monitor_port = COM5`. If the board isn't detected at all, suspect a charge-only USB-C cable (the flickering blue LED is just the charge LED).
- First build on a fresh PlatformIO install takes ~20 min (framework-arduinoespressif32-libs is ~2+ GB to unpack); later builds are fast.
- Bench setup: one servo on the original T-Display. Data on GPIO25, servo power from the board's 5V pad, GND to G. Pull-up from GPIO25 to the 3V pad.
- The pull-up resistor's colour bands read red-black-black-brown-brown: 2 kΩ if read from the red end, 110 Ω from the other. Measure it before first power-on. 1-2.2 kΩ is fine; 110 Ω is too strong (~30 mA per low bit), so swap it.
- Before flashing: check continuity GPIO25 ↔ servo white wire, 5V ↔ red, G ↔ black, no 25 ↔ 26 bridge (pad 26 has old solder). With USB in, GPIO25 should idle at ~3.2-3.3 V.
- Expected first boot output: `AZ: servo ID 1 on GPIO25`, `EL: no servo found on GPIO26` (only one servo connected).
- Servo data line measured at ~3.0 V idle with the servo powered at 12 V, so it's 3.3 V logic: safe to connect straight to the ESP32.
- Chose one servo per UART, one GPIO each (one-wire open-drain), over a shared bus with IDs: no ID programming step during assembly, and the axis is set by the port. Factory ID 1 is auto-detected at boot.
- ~~Chose 5 V servo power from USB~~ (disproved 28 Nov 2026: the 12 V variant's motor doesn't run at 5 V; see Status). If 12 V is ever used, the HUSB238 must request 12 V, not 15 V (servo max 14 V, Waveshare says 12.6 V).
- No Waveshare Bus Servo Adapter needed. If one is ever used, don't use `EchoSTS` with it.

## Rules and gotchas

- Never call `pinMode()` on a servo pin: it detaches the UART.
- The UART hears its own transmissions on a one-wire bus. `EchoSTS` discards that echo before each read. Don't use `EchoSTS` with an adapter board that has no echo: it would swallow the real reply.
- Classic ESP32: don't use strapping pins 2, 12, 15 for servos (the bus idles high and GPIO12 high at boot breaks booting). GPIO34-39 are input-only.
- T-Display-S3: GPIO15 must be driven HIGH to power the LCD.
- STS3215 low-voltage cut-out defaults to 4.0 V; watch `ReadVoltage()` under load when running from 5 V.
- Servo library: SCServo (github.com/workloads/scservo), class `SMS_STS`.
