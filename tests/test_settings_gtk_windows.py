"""The settings window as Windows draws it: DWM's composed screen.

Its own file because the Linux job requires every test in
test_settings_gtk.py to run there, and these cannot - they read pixels DWM
composed, acrylic and all. Skipped by platform, as the house rule says.
"""

import sys

import pytest

from tests.test_settings_gtk import _run

pytestmark = pytest.mark.skipif(
    sys.platform != "win32",
    reason="reads DWM's composed screen; Windows only")


def test_on_windows_the_sidebar_on_screen_holds_out_of_focus(tmp_path):
    """Out of focus the sidebar went a pale grey on Windows, over acrylic.

    Linux's libadwaita never painted it, so the render tests in
    test_settings_gtk.py only catch it on Windows. This reads the desktop
    DWM composed as well, which is what a person sees, acrylic included.
    """
    # Measured on the runner without the fix: (20, 22, 24) in focus and
    # (40, 40, 44) out of it - libadwaita's #28282c - beside a page that
    # stayed (20, 22, 24).
    result = _run(tmp_path, "win_sidebar_on_screen")
    assert "OK" in result.stdout, result.stderr
