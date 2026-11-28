// Per-board pins. Classic ESP32: don't use strapping pins 2, 12, 15 for
// servos; GPIO34-39 are input-only.
#pragma once

namespace board {
#if defined(BOARD_TDISPLAY_ORIGINAL)
constexpr int AZ_PIN = 25;
constexpr int EL_PIN = 26;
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
