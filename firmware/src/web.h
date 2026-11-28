// Web UI and JSON API on port 80. The API mirrors opi/pointer_web.py so the
// same page works against either; /api/settings and /api/wifi are new.
#pragma once

namespace web {
void begin();
void loop();
}  // namespace web
