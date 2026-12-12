#!/usr/bin/env python3
"""
gpio_toggle.py — GPIO Switch Toggle Controller
================================================
Platform : Raspberry Pi CM5 (Debian Trixie)
Library  : gpiod v2.x  (python3-gpiod)

Wiring
  SW1  GPIO27  active low  →  toggle OUT1 GPIO4
  SW2  GPIO22  active low  →  toggle OUT2 GPIO17

Install
  sudo apt install python3-gpiod

Run
  python3 gpio_toggle.py
  Ctrl+C to exit (outputs cleared to LOW on exit)
"""

import gpiod
from gpiod.line import Bias, Direction, Edge, Value
from datetime import timedelta
import time

# ── Pin map ───────────────────────────────────────────────────────────────────

GPIO_CHIP   = "/dev/gpiochip4"   # RP1 chip on CM5 / Pi 5

SW1_PIN     = 27
SW2_PIN     = 22
OUT1_PIN    = 4
OUT2_PIN    = 17

DEBOUNCE_MS = 50                 # mechanical debounce window

SW_TO_OUT   = {
    SW1_PIN: (OUT1_PIN, "SW1"),
    SW2_PIN: (OUT2_PIN, "SW2"),
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def ts() -> str:
    return time.strftime("%H:%M:%S")


def log(msg: str) -> None:
    print(f"[{ts()}] {msg}", flush=True)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 45)
    print("  GPIO Toggle Controller  —  CM5 / gpiod v2")
    print("=" * 45)
    print(f"  SW1  GPIO{SW1_PIN:>2}  →  OUT1 GPIO{OUT1_PIN}")
    print(f"  SW2  GPIO{SW2_PIN:>2}  →  OUT2 GPIO{OUT2_PIN}")
    print("  Ctrl+C to exit")
    print("=" * 45)
    print()

    # Switch lines: input + internal pull-up + falling-edge + hardware debounce
    sw_cfg = {
        (SW1_PIN, SW2_PIN): gpiod.LineSettings(
            direction=Direction.INPUT,
            bias=Bias.PULL_UP,
            edge_detection=Edge.FALLING,
            debounce_period=timedelta(milliseconds=DEBOUNCE_MS),
        )
    }

    # Output lines: start LOW
    out_cfg = {
        (OUT1_PIN, OUT2_PIN): gpiod.LineSettings(
            direction=Direction.OUTPUT,
            output_value=Value.INACTIVE,
        )
    }

    # Track output state in software
    state: dict[int, Value] = {
        OUT1_PIN: Value.INACTIVE,
        OUT2_PIN: Value.INACTIVE,
    }

    with (
        gpiod.request_lines(GPIO_CHIP, consumer="gpio-sw",  config=sw_cfg)  as sw_req,
        gpiod.request_lines(GPIO_CHIP, consumer="gpio-out", config=out_cfg) as out_req,
    ):
        log(f"Init  →  GPIO{OUT1_PIN}=LOW  GPIO{OUT2_PIN}=LOW")
        log("Waiting for switch input...\n")

        try:
            while True:
                # Block up to 1 s, then loop (allows clean Ctrl+C response)
                if not sw_req.wait_edge_events(timeout=timedelta(seconds=1)):
                    continue

                for event in sw_req.read_edge_events():
                    pin = event.line_offset
                    out_pin, sw_label = SW_TO_OUT[pin]

                    # Toggle output
                    new_val = (
                        Value.ACTIVE
                        if state[out_pin] == Value.INACTIVE
                        else Value.INACTIVE
                    )
                    state[out_pin] = new_val
                    out_req.set_value(out_pin, new_val)

                    level = "HIGH" if new_val == Value.ACTIVE else "LOW"
                    log(f"{sw_label} pressed  (GPIO{pin})  →  GPIO{out_pin} = {level}")

        except KeyboardInterrupt:
            print()
            log("Ctrl+C — clearing all outputs...")
            out_req.set_values({
                OUT1_PIN: Value.INACTIVE,
                OUT2_PIN: Value.INACTIVE,
            })
            log(f"GPIO{OUT1_PIN}=LOW  GPIO{OUT2_PIN}=LOW")
            log("Exit.")


if __name__ == "__main__":
    main()
