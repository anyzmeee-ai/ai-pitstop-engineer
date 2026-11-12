"""
Standalone Wheel & Controller Hardware Diagnostic Utility for PitVoice Pro.
Enumerates joysticks/wheels and prints real-time button indices to easily configure config.yaml.
"""

import os
import sys
import time

# Suppress pygame banner
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import pygame
from colorama import Fore, Style, init

init(autoreset=True)


def format_device_info(index: int, name: str, num_buttons: int, num_axes: int) -> str:
    """Formats connected device properties into clean string."""
    return f"[{index}] {name} ({num_buttons} buttons, {num_axes} axes)"


def format_button_event(button_index: int, is_down: bool) -> str:
    """Formats live button press/release event."""
    if is_down:
        return f"{Fore.GREEN}[BUTTON PRESSED]{Style.RESET_ALL} Index: {button_index} -> Set {Fore.YELLOW}ptt_button_index: {button_index}{Style.RESET_ALL} in config.yaml"
    return f"{Fore.CYAN}[BUTTON RELEASED]{Style.RESET_ALL} Index: {button_index}"


def enumerate_devices() -> list[dict]:
    """Enumerates all connected joysticks, steering wheels, and gamepads."""
    pygame.init()
    pygame.joystick.init()
    count = pygame.joystick.get_count()
    devices = []
    for i in range(count):
        try:
            js = pygame.joystick.Joystick(i)
            js.init()
            devices.append({
                "index": i,
                "name": js.get_name(),
                "num_buttons": js.get_numbuttons(),
                "num_axes": js.get_numaxes(),
                "guid": js.get_guid() if hasattr(js, "get_guid") else "N/A"
            })
        except Exception:
            pass
    return devices


def main():
    print(f"\n{Fore.CYAN}==============================================================")
    print(f"{Fore.YELLOW}   🏎️  PITVOICE PRO - HARDWARE WHEEL & CONTROLLER DETECTOR")
    print(f"{Fore.CYAN}=============================================================={Style.RESET_ALL}\n")

    devices = enumerate_devices()
    if not devices:
        print(f"{Fore.RED}No steering wheels or gamepads detected!{Style.RESET_ALL}")
        print("Please ensure your wheel/controller USB is connected to Windows.")
        print(f"You can also use {Fore.YELLOW}keyboard_fallback_enabled: true{Style.RESET_ALL} in config.yaml.\n")
        return

    print(f"Found {len(devices)} connected device(s):\n")
    for d in devices:
        print(f"  {Fore.GREEN}{format_device_info(d['index'], d['name'], d['num_buttons'], d['num_axes'])}{Style.RESET_ALL}")
        print(f"      GUID: {d['guid']}")

    # Select target device
    target_idx = 0
    if len(devices) > 1:
        try:
            val = input(f"\nEnter device index to monitor [default 0]: ").strip()
            if val.isdigit() and int(val) < len(devices):
                target_idx = int(val)
        except (KeyboardInterrupt, EOFError):
            return

    js = pygame.joystick.Joystick(target_idx)
    js.init()
    print(f"\n{Fore.GREEN}● Monitoring [{target_idx}] {js.get_name()}...{Style.RESET_ALL}")
    print("Press any button on your steering wheel rim or gamepad. (Press Ctrl+C to exit)\n")

    clock = pygame.time.Clock()
    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.JOYBUTTONDOWN:
                    print(format_button_event(event.button, is_down=True))
                elif event.type == pygame.JOYBUTTONUP:
                    print(format_button_event(event.button, is_down=False))
            clock.tick(60)
    except KeyboardInterrupt:
        print(f"\n{Fore.YELLOW}Exiting detector.{Style.RESET_ALL}\n")
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
