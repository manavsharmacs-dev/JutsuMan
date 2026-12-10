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
            # shortcuts). If Chrome has a window, it adds a tab to it. If not,
            # it opens a window and resizes it to fill the screen, because
            # Chrome gives new windows a small default size.
            # `value` can optionally be [width, height] for a custom size.
            if isinstance(value, (list, tuple)) and len(value) == 2:
                width, height = int(value[0]), int(value[1])
            else:
                width, height = pyautogui.size()
            script = f'''
tell application "Google Chrome"
  if it is running then
    if (count of windows) > 0 then
      activate
      tell front window to make new tab
      return
    end if
    reopen
  end if
  activate
  repeat 50 times
    if (count of windows) > 0 then exit repeat
    delay 0.1
  end repeat
  if (count of windows) > 0 then
    set bounds of front window to {{0, 0, {width}, {height}}}
  end if
end tell
'''
            subprocess.Popen(["osascript", "-e", script])
            return "Opened a new Chrome tab"

        if action == "open_app":
            if IS_MAC:
                subprocess.Popen(["open", "-a", value])
                return f"Opened {value}"
            return "open_app is Mac-only"

        return f"Unknown action: {action}"
