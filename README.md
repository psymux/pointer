# solar-pointer
Point at satellites, planets, interplanetary spacecraft, stars, constellations, and curated deep-sky targets.

## Quick start
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 main.py --target "ISS (ZARYA)" --target-kind satellite
```

Search before tracking:
```
python3 main.py --search voyager --target-kind spacecraft
python3 main.py --search sirius --target-kind star
python3 main.py --search orion --target-kind constellation
```

Track common target classes:
```
python3 main.py --target Mars --target-kind solar-system
python3 main.py --target "Voyager 1" --target-kind spacecraft
python3 main.py --target Sirius --target-kind star
python3 main.py --target Orion --target-kind constellation
python3 main.py --target M31 --target-kind dso
```

Deprecated satellite aliases are still supported:
```
python3 main.py --name "ISS (ZARYA)"
python3 main.py --catnr 25544
```

## Persistent calibration config
Create/update the persistent config by telling the software what the current physical pointing is.

Until you do, the pointer assumes its encoder zero is north on the horizon, so it
will move on command but point somewhere arbitrary. That assumption is what makes
it drivable enough to calibrate from the [web UI](#calibration-from-the-web-ui)
instead of the CLI.

Example: if the pointer is currently due east at horizon:
```
python3 main.py --set-reference --reference-az-deg 90 --reference-alt-deg 0
```

Manual calibration mode for north/horizon:
```
python3 main.py --calibrate-north-horizon
```
This mode disables torque so you can move the pointer by hand, then saves that pose as `az=0`, `alt=0`.

This writes `pointer_config.json` with the current encoder ticks mapped to az/el degrees.

Print resolved config:
```
python3 main.py --show-config
```

One-shot test in degree space:
```
python3 main.py --point-az-deg 0 --point-alt-deg 0
```

When servo output is enabled, startup behavior is:
1. Point to north/horizon (`az=0`, `alt=0`)
2. Hold for 3 seconds
3. Point to the requested target (one-shot target or live ISS track)

Override hold time if needed:
```
python3 main.py --name "ISS (ZARYA)" --startup-hold-seconds 1.5
```

## Track ISS + map animation
Run continuous tracking (defaults to Auckland observer):
```
python3 main.py \
  --target "ISS (ZARYA)" \
  --target-kind satellite \
  --config pointer_config.json
```

Useful runtime overrides:
```
python3 main.py --target Mars --target-kind solar-system --az-min-deg 0 --az-max-deg 90
```

Earth satellites render on an Earth ground-track map. All other targets render in an azimuth/altitude sky view.

## Web control
Run the web interface on the Pi:
```
python3 main.py --serve
```

By default it binds to `0.0.0.0:8765`, so it's reachable both locally and from any device on the same network (e.g. your phone). On startup it prints both URLs, e.g.:
```
Serving pointer control UI at http://0.0.0.0:8765
  From your phone (same network): http://192.168.1.42:8765
```

Open that second URL in your phone's browser. The UI has three tabs:

- **Track** — search for targets (satellites, planets, stars, constellations, deep-sky objects, spacecraft), tap **Track** to point at one, and manage your saved lists.
- **Control** — driving the pointer yourself: a torque toggle and azimuth/altitude
  sliders (moving either takes over from whatever was being tracked), followed by
  the calibration controls described below.
- **Settings** — the e-Paper panel's status and your Space-Track.org credentials.

Only the tab you are looking at is polled, so leaving the phone on Control doesn't
keep re-resolving a list of a hundred-odd satellites. The tab you were last on is
remembered.

The Track tab keeps two target lists, each showing whether every entry is currently above or below the horizon:

- **Saved Presets** — your own targets, saved for one-tap recall.
- **Electron Payloads** — every Rocket Lab Electron payload still in orbit (rocket bodies excluded), built in. Edit it freely; **Reset to default** restores the shipped list.

Either list can be put into **horizon mode**, where the pointer automatically tracks the highest-priority entry that is currently above the horizon, re-selecting as objects rise and set. Reorder entries with ▲/▼ to set that priority. Only one list drives horizon mode at a time.

Both lists collapse with the **Hide** button in their header, which is the quick way
past the Electron list on a phone; the header then shows the item count. A collapsed
list is not polled at all, so hiding the Electron list also stops it re-resolving
every entry every 20 s. Collapsed or not is remembered per list.

### Calibration from the web UI

The lower half of the **Control** tab edits the same `servo` values as the CLI flags
above and writes them straight back to `pointer_config.json`, so a correction
survives a restart:

- **Reference pose** — the web equivalent of `--set-reference`. Turn torque off
  (the toggle under Manual Control at the top of the tab), aim the pointer by
  hand, type the azimuth and altitude it is actually aimed at
  (or tap **It's at north / horizon** for 0, 0) and save. The panel shows the
  live encoder ticks next to the saved reference. **Point at north / horizon**
  drives back to the reference to check it — that command stops tracking, same
  as the manual sliders.
- **Direction of rotation** — flips `base_dir` / `alt_dir` for an axis that
  swings away from the target instead of towards it. The reference pose is kept,
  so the pointer stays correct at that pose and moves the other way from it.
- **Trim** — `az_offset_deg` / `alt_offset_deg`, a constant nudge added to every
  commanded angle, for a small aiming error that is the same everywhere.

Direction and trim can be set while the servo bus is unreachable; they are read
back out of the config when it reconnects. Setting a reference pose needs the
servos attached, because it is their present encoder ticks that get pinned.

An uncalibrated pointer assumes its encoder zero is north on the horizon. That
assumption is almost certainly wrong, but it is a complete mapping, so the servos
can be driven — and hence calibrated from the Control tab — on a brand new
install with no config file at all. Until a pose is saved, Reference Pose leads
with a "not calibrated yet" banner and `main.py` warns on startup. Both go away the
moment you set a real reference. The first moves of an uncalibrated pointer go
somewhere arbitrary, so keep a hand near the power switch, or calibrate first
with:

```
python3 main.py --calibrate-north-horizon
```

## e-Paper display

A Waveshare 2.13" mono e-Paper HAT can show the current target and its distance.
Enable it with `--display` (or set `display.enabled` in `pointer_config.json`):

```
python3 main.py --serve --display
```

It works in plain tracking mode too:

```
python3 main.py --target Mars --target-kind solar-system --display
```

Under `--serve` the panel also prints the web UI's address along the bottom, so
you can find the pointer again after DHCP hands it a new IP. The address is
re-checked on every refresh, and the panel redraws itself if it changes. With
`--host` set to a specific address that address is shown as given; otherwise it
is resolved from whichever interface holds the default route.

The web UI has a matching "e-Paper Display" section reporting whether the panel
is attached and what it currently shows. It reports the panel's own view, which
can lag the tracker while an update waits out the refresh limit below.

Check the wiring without running the pointer:

```
python3 main.py --display-selftest
```

Distances are scaled to suit the target — kilometres for satellites, AU for
planets and spacecraft, light years for stars and deep-sky objects.

### Wiring

The HAT seats on the 40-pin header. Chip select is handled in hardware by
spidev, so only three GPIOs are driven:

| Header pin | Zero 2W port | Signal |
| --- | --- | --- |
| 11 | PH2 | RST |
| 18 | PH4 | BUSY |
| 22 | PI6 | DC |
| 19 / 21 / 23 / 24 | PH7 / PH8 / PH6 / PH5 | MOSI / MISO / CLK / CS0 |

Override any of these under `display.pins` if your wiring differs.

### SPI pinmux

Armbian's stock `spidev1_0` overlay enables the SPI1 controller but never muxes
its pins, so the panel receives nothing. Confirm with:

```
sudo grep -E 'PH[5-8]' /sys/kernel/debug/pinctrl/300b000.pinctrl/pinmux-pins
```

If those pins report `UNCLAIMED`, install the overlay in `deploy/` which adds the
missing `pinctrl-0`:

```
sudo mkdir -p /boot/overlay-user
sudo cp deploy/spi1-cs0-pins.dtbo /boot/overlay-user/
```

Then in `/boot/armbianEnv.txt` drop `spidev1_0` from `overlays=` and add:

```
user_overlays=spi1-cs0-pins
```

Reboot, and the same command should report `PH5`–`PH8` claimed by `spi1`.

### Panel wear

e-Paper degrades with every refresh, and a tracked target's distance changes
constantly, so updates are rate-limited to one per 30 s (`min_refresh_seconds`)
rather than chasing every tick.

Switching target is the exception: it redraws immediately rather than leaving
the panel naming the old target for up to half a minute. Those redraws also use
a full refresh (~3.3 s, against ~0.6 s for a partial) because replacing the
whole name block is where partial-refresh ghosting shows worst. Otherwise every
12th refresh is a full one (`full_refresh_every`) to clear accumulated
ghosting.

Because retargeting bypasses the rate limit, driving target changes rapidly —
scripting a survey, say — would refresh the panel much harder than the limit
otherwise allows. Set `rotate` to 180 if the panel reads upside down in your
mounting.

## Web control access

To restrict access to just the Pi itself, pass `--host 127.0.0.1`. There is no authentication, so anyone on your network can control the pointer while the server is running — fine for a home LAN, but avoid exposing the port to the public internet (e.g. via router port-forwarding) without adding your own access control.
