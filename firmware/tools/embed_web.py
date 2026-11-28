# PlatformIO pre-build script: gzip web/index.html into src/web_index.h, so the
# page ships inside the firmware (no separate filesystem upload) and is served
# with Content-Encoding: gzip. Only rewrites the header when the page changed.
import gzip
import pathlib

Import("env")  # noqa: F821 - provided by PlatformIO

project = pathlib.Path(env["PROJECT_DIR"])  # noqa: F821
src = project / "web" / "index.html"
out = project / "src" / "web_index.h"

data = gzip.compress(src.read_bytes(), compresslevel=9, mtime=0)
rows = [", ".join(f"0x{b:02x}" for b in data[i:i + 20]) for i in range(0, len(data), 20)]
text = (
    "// Generated from web/index.html by tools/embed_web.py - do not edit.\n"
    "#pragma once\n#include <stddef.h>\n#include <stdint.h>\n"
    f"static const uint8_t WEB_INDEX_GZ[] = {{\n  " + ",\n  ".join(rows) + "\n};\n"
    f"static const size_t WEB_INDEX_GZ_LEN = {len(data)};\n"
)
if not out.exists() or out.read_text() != text:
    out.write_text(text)
    print(f"embed_web: {src.name} -> {out.name} ({len(data)} bytes gzipped)")
