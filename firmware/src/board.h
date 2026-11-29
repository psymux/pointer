// Per-board pins. Classic ESP32 strapping pins: a servo line idles high (and
// has a pull-up), so GPIO12 is out (high at reset selects 1.8 V flash and the
// board boot-loops with "invalid header") and so is GPIO2 (must be low or
// floating for download mode). GPIO15 is fine: high is its default, and it
// only decides whether the ROM prints its boot messages. GPIO34-39 are input-only.
// AZ = outer servo (column), EL = inner servo (shaft inside the column).
#pragma once

namespace board {
#if defined(BOARD_TDISPLAY_ORIGINAL)
constexpr int AZ_PIN = 13;
constexpr int EL_PIN = 15;
constexpr int LCD_POWER = -1;  // not needed on this board
// 1.14" ST7789, 135x240, on SPI.
constexpr bool HAS_TFT = true;
constexpr int TFT_MOSI = 19, TFT_SCLK = 18, TFT_CS = 5, TFT_DC = 16, TFT_RST = 23, TFT_BL = 4;
constexpr int BUTTON_A = 0, BUTTON_B = 35;  // active low
#else
constexpr int AZ_PIN = 10;
constexpr int EL_PIN = 11;
constexpr int LCD_POWER = 15;  // T-Display-S3: must be HIGH to power the LCD
constexpr bool HAS_TFT = false;  // 8-bit parallel LCD: not driven yet
constexpr int TFT_MOSI = -1, TFT_SCLK = -1, TFT_CS = -1, TFT_DC = -1, TFT_RST = -1, TFT_BL = 38;
constexpr int BUTTON_A = 0, BUTTON_B = 14;
#endif
}  // namespace board
