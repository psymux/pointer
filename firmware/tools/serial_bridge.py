"""Share the board's serial port: log everything it prints, forward commands.

Only one program can hold the COM port, so this holds it and:
  - appends every line the board prints, timestamped, to .pio/serial.log
  - sends each new line appended to .pio/serial_in.txt to the board

Watch the log live (PowerShell):   Get-Content -Wait .pio\\serial.log -Tail 30
Send a command (PowerShell):       Add-Content .pio\\serial_in.txt "status"

Opening the port doesn't reset the board (DTR/RTS are held low). If the
port goes away (unplugged, or an upload grabbed it) it keeps retrying.
Stop it before uploading, or the upload can't open the port.

Usage: python tools/serial_bridge.py [PORT] [BAUD]   (default COM5 115200)
Needs pyserial (PlatformIO's own Python has it).
"""

import datetime
import pathlib
import sys
import time

import serial

PORT = sys.argv[1] if len(sys.argv) > 1 else "COM5"
BAUD = int(sys.argv[2]) if len(sys.argv) > 2 else 115200
HERE = pathlib.Path(__file__).resolve().parent.parent / ".pio"
LOG = HERE / "serial.log"
INBOX = HERE / "serial_in.txt"


def stamp():
    return datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]


def log(text):
    with LOG.open("a", encoding="utf-8") as f:
        f.write(text)


def open_port():
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = PORT, BAUD, 0.1
    s.dtr = False
    s.rts = False
    s.open()
    return s


def main():
    HERE.mkdir(exist_ok=True)
    INBOX.touch()
    sent = INBOX.stat().st_size  # only forward commands added from now on
    log(f"\n--- {stamp()} bridge started on {PORT} ---\n")
    port, partial = None, b""
    while True:
        if port is None:
            try:
                port = open_port()
                log(f"--- {stamp()} {PORT} open ---\n")
            except serial.SerialException:
                time.sleep(2)
                continue
        try:
            data = port.read(4096)
            if data:
                partial += data
                *lines, partial = partial.split(b"\n")
                for line in lines:
                    text = line.rstrip(b"\r").decode("utf-8", "replace")
                    text = "".join(ch for ch in text if ch.isprintable() or ch == "\t")
                    log(f"{stamp()}  {text}\n")
            size = INBOX.stat().st_size
            if size < sent:  # file was cleared
                sent = 0
            if size > sent:
                with INBOX.open("rb") as f:
                    f.seek(sent)
                    new = f.read()
                sent = size
                for cmd in new.decode("utf-8", "replace").splitlines():
                    if cmd.strip():
                        log(f"{stamp()} >> {cmd.strip()}\n")
                        port.write((cmd.strip() + "\n").encode())
        except serial.SerialException:
            log(f"--- {stamp()} {PORT} lost, retrying ---\n")
            try:
                port.close()
            except Exception:
                pass
            port = None
            time.sleep(2)


if __name__ == "__main__":
    main()
