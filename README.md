# solar-pointer

Point at satellites, planets, interplanetary spacecraft, stars, constellations, and curated deep-sky targets.

- [`firmware/`](firmware/): ESP32 firmware (PlatformIO, Arduino framework) for the current hardware: a T-Display board driving two Feetech STS3215 servos. See [`firmware/CLAUDE.md`](firmware/CLAUDE.md) for build, wiring and status.
- [`opi/`](opi/): the original Orange Pi version in Python (target search, web UI, e-Paper display, Dynamixel servos). See [`opi/README.md`](opi/README.md).

## Upgrading an Orange Pi checkout

The Orange Pi app moved from the repo root into `opi/`. After `git pull` on the Pi:

```
mv ~/pointer/spacetrack_credentials.json ~/pointer/opi/   # if you use Space-Track
```

Then reinstall `opi/deploy/pointer-web.service` wherever the old copy lives (for a user unit, `~/.config/systemd/user/`, then `systemctl --user daemon-reload && systemctl --user restart pointer-web`). The service now runs from `~/pointer/opi` and keeps using the existing `~/pointer/.venv`.
