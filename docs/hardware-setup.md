# Hardware setup

This page sets up the Apollo330P EVB, the board the web page flashes and the only board tested on hardware.

## Parts

| Part | Notes |
|---|---|
| Ambiq Apollo330P EVB | Board ID in this repository: `apollo330mP_evb` |
| Arducam Mega camera (OV5640 sensor, SPI) | Powered from the EVB's 3.3 V |
| 6 jumper wires | Camera to EVB |
| 2 USB cables | One for the EVB's J-Link USB port, one for its Apollo USB port |
| Desktop computer with Chrome or Edge | See [Computers](#computers). Phones and tablets are not supported. |

## Camera wiring

The firmware talks to the camera over SPI from the Apollo's IOM 0 (IOM: the Apollo's I/O master, its SPI/I2C
controller), on these pins:

| Arducam Mega | Apollo330P EVB |
|---|---|
| SCK | GPIO 5 |
| MOSI | GPIO 6 |
| MISO | GPIO 7 |
| CS | GPIO 17 |
| VCC | +3V3 |
| GND | GND |

## Jumpers

On header J10, fit one jumper across pins 1 and 2 and another across pins 7 and 8. The Apollo USB port (the video
stream) does not enumerate without them.

## USB

Connect both USB ports of the EVB to the computer:

| Port | Used for | Appears on the computer as |
|---|---|---|
| J-Link USB | Flashing (web page: Set up board, or J-Link Commander) | A SEGGER J-Link |
| Apollo USB | The blurred video (web page: Connect) | "NSX Face Blur", USB vendor:product ID `CAFE:4013` |

Only one program can hold each port at a time. Close J-Link Commander, J-Link debuggers and other tabs of the web
page before you flash or connect.

## Computers

| Computer | Status | Setup |
|---|---|---|
| macOS | Tested | None |
| Linux | Not tested | Give Chrome access to both USB devices (below) |
| Windows | Not tested | Switch the J-Link's driver to WinUSB to flash (below) |

**Linux:** create `/etc/udev/rules.d/50-face-blur.rules` with these two lines, then run
`sudo udevadm control --reload-rules` and reconnect the board:

```text
SUBSYSTEM=="usb", ATTR{idVendor}=="1366", MODE="0666"
SUBSYSTEM=="usb", ATTR{idVendor}=="cafe", MODE="0666"
```

`1366` is SEGGER's USB vendor ID (the J-Link) and `cafe` the firmware's.

**Windows:** Chrome and Edge can only flash after the J-Link's USB driver is switched to WinUSB with
[Zadig](https://zadig.akeo.ie/). SEGGER's J-Link tools stop working with the J-Link until you switch the driver back.
The video port needs no driver change: the firmware reports Microsoft OS 2.0 descriptors, so Windows binds WinUSB to
it.

## Flash and view

1. Open https://ambiqai.github.io/face-blur/. The first visit opens **Set up your board**; later, click **Set up
   board** in the top bar.
2. In the dialog's **Flash** step, click **Flash firmware** and choose the J-Link. The page checks the image's
   SHA-256, writes it at address `0x00410000` and restarts the board. You can skip this when the board already runs
   the page's firmware: after Connect, the page warns when the board runs a different version.
3. Click **Connect** and choose **NSX Face Blur**. The video starts.

## Other boards

| Board | Camera wiring | Status |
|---|---|---|
| Apollo510 EVB (`apollo510_evb`), Apollo510B EVB (`apollo510b_evb`) | IOM 5: SCK GPIO 47, MOSI GPIO 48, MISO GPIO 49, CS GPIO 60, VCC +3V3, GND GND | Builds; not tested on hardware |
| Apollo510L EVB (`apollo510dL_evb`) | IOM 0; pins not documented | Builds; not tested on hardware |

The web page flashes only the Apollo330P EVB. For the other boards, build and flash the firmware yourself
([build-from-source.md](build-from-source.md)).
