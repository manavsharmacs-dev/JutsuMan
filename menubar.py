"""JutsuMan menu bar icon.

Icon: 🥷 = running, 💤 = sleeping (camera off, wakes instantly), ⚠️ = crashed (see logs/jutsu.log)
"""

import signal
import subprocess
import sys
from pathlib import Path

import rumps

PROJECT = Path(__file__).parent
LOG_DIR = PROJECT / "logs"
LOG_PATH = LOG_DIR / "jutsu.log"

ICON_ON = "🥷"
ICON_OFF = "💤"
ICON_ERROR = "⚠️"


class JutsuMenuBar(rumps.App):
    def __init__(self):
        super().__init__("JutsuMan", title=ICON_OFF, quit_button=None)
        self.proc = None
        self.log_file = None
        self.sleeping = False
        self.toggle_item = rumps.MenuItem("Stop gestures", callback=self.toggle)
        self.menu = [
            self.toggle_item,
            rumps.MenuItem("Restart (reload settings)", callback=self.restart),
            None,
            rumps.MenuItem("Open log", callback=self.open_log),
            rumps.MenuItem("Open project folder", callback=self.open_folder),
            None,
            rumps.MenuItem("Quit JutsuMan", callback=self.quit_app),
        ]
        rumps.Timer(self.check_process, 2).start()
        self.launch()

    def is_running(self):
        return self.proc is not None and self.proc.poll() is None

    def launch(self):
        if self.is_running():
            return
        LOG_DIR.mkdir(exist_ok=True)
        self.log_file = open(LOG_PATH, "w")
        self.proc = subprocess.Popen(
            [sys.executable, str(PROJECT / "main.py")],
            cwd=PROJECT,
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
        )
        self.sleeping = False
        self._show_running()

    def shutdown(self):
        if self.is_running():
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None
        if self.log_file:
            self.log_file.close()
            self.log_file = None

    def _show_running(self):
        self.title = ICON_ON
        self.toggle_item.title = "Stop gestures"

    def _show_sleeping(self):
        self.title = ICON_OFF
        self.toggle_item.title = "Start gestures"

    def toggle(self, _):
        if not self.is_running():
            self.launch()
        elif self.sleeping:
            self.proc.send_signal(signal.SIGUSR2)
            self.sleeping = False
            self._show_running()
        else:
            self.proc.send_signal(signal.SIGUSR1)
            self.sleeping = True
            self._show_sleeping()

    def restart(self, _):
        self.shutdown()
        self.launch()

    def check_process(self, _):
        if self.proc is not None and self.proc.poll() is not None:
            self.proc = None
            if self.log_file:
                self.log_file.close()
                self.log_file = None
            self.title = ICON_ERROR
            self.toggle_item.title = "Start gestures"

    def open_log(self, _):
        if LOG_PATH.exists():
            subprocess.Popen(["open", "-a", "Console", str(LOG_PATH)])

    def open_folder(self, _):
        subprocess.Popen(["open", str(PROJECT)])

    def quit_app(self, _):
        self.shutdown()
        rumps.quit_application()


if __name__ == "__main__":
    JutsuMenuBar().run()
