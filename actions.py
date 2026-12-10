"""Performs the action mapped to a gesture in config.yaml."""

import platform
import subprocess
import webbrowser

import pyautogui

IS_MAC = platform.system() == "Darwin"
MOD_KEY = "command" if IS_MAC else "ctrl"


class ActionRunner:
    def __init__(self, mappings: dict):
        self.mappings = mappings or {}
        self.paused = False

    def run(self, gesture: str) -> str:
        """Run the action for this gesture. Returns a short description for the preview."""
        entry = self.mappings.get(gesture)
        if not entry:
            return ""

        action = entry.get("action")
        value = entry.get("value")

        if action == "toggle":
            self.paused = not self.paused
            return "PAUSED" if self.paused else "RESUMED"

        if self.paused:
            return ""

        if action == "open_url":
            webbrowser.open(value)
            return f"Opened {value}"

        if action == "hotkey":
            keys = [MOD_KEY if k == "mod" else k for k in value]
            pyautogui.hotkey(*keys)
            return "Pressed " + "+".join(keys)

        if action == "chrome_new_tab":
            if not IS_MAC:
                return "chrome_new_tab is Mac-only"
            # Brings Chrome to the front and opens its New Tab page (with your
            # shortcuts). If Chrome isn't running or has no windows, it opens a
            # window the same way clicking the Dock icon does, so it keeps your
            # normal window size instead of a small scripted one.
            script = (
                'tell application "Google Chrome"\n'
                "  if it is running then\n"
                "    if (count of windows) = 0 then\n"
                "      reopen\n"
                "      activate\n"
                "    else\n"
                "      activate\n"
                "      tell front window to make new tab\n"
                "    end if\n"
                "  else\n"
                "    activate\n"
                "  end if\n"
                "end tell"
            )
            subprocess.Popen(["osascript", "-e", script])
            return "Opened a new Chrome tab"

        if action == "open_app":
            if IS_MAC:
                subprocess.Popen(["open", "-a", value])
                return f"Opened {value}"
            return "open_app is Mac-only"

        return f"Unknown action: {action}"
