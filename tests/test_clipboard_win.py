"""Which clipboard formats can be put back after a paste (runs anywhere)."""

from whisper_flow.clipboard_win import formats_to_save

CF_TEXT, CF_BITMAP, CF_UNICODETEXT, CF_DIB = 1, 2, 13, 8
CF_ENHMETAFILE, CF_HDROP = 14, 15


def test_plain_memory_formats_are_kept_in_order():
    assert formats_to_save([CF_UNICODETEXT, CF_TEXT, 0xC0F1]) == [
        CF_UNICODETEXT, CF_TEXT, 0xC0F1]


def test_a_bitmap_comes_back_through_its_dib():
    assert formats_to_save([CF_DIB, CF_BITMAP]) == [CF_DIB]


def test_a_metafile_means_the_clipboard_is_left_alone():
    assert formats_to_save([CF_UNICODETEXT, CF_ENHMETAFILE]) is None


def test_private_and_gdi_object_formats_cannot_be_copied():
    assert formats_to_save([0x200]) is None
    assert formats_to_save([0x3FF]) is None


def test_ole_bookkeeping_is_dropped_not_copied():
    names = {0xC001: "DataObject", 0xC002: "Ole Private Data",
             0xC003: "HTML Format"}
    assert formats_to_save([0xC001, CF_HDROP, 0xC002, 0xC003], names) == [
        CF_HDROP, 0xC003]


def test_an_empty_clipboard_has_nothing_to_save():
    assert formats_to_save([]) == []


# ------------------------------------------------ the paste and its restore
# The Paster below runs against a model of the Win32 clipboard: one owner, a
# set of formats, and delayed rendering - a format set with no data is asked
# of its owner (WM_RENDERFORMAT) the first time anyone reads it, and holds
# what the owner rendered from then on. The window procedure is called in
# place of the message pump, as SendMessage would.

import pytest  # noqa: E402

from whisper_flow import clipboard_win  # noqa: E402

PASTER, OTHER_APP = 101, 202


class FakeClipboard:
    def __init__(self):
        self.owner = None
        self.data = {}              # format -> bytes, or None if delayed
        self.paster = None

    # what the Paster calls
    def OpenClipboard(self, hwnd):
        return True

    def CloseClipboard(self):
        return True

    def EmptyClipboard(self):
        self.data = {}
        self.owner = PASTER
        return True

    def SetClipboardData(self, fmt, handle):
        self.data[fmt] = handle
        return handle or 1

    def GetClipboardData(self, fmt):
        if fmt not in self.data:
            return None
        if self.data[fmt] is None:
            self.paster._wndproc(PASTER, clipboard_win.WM_RENDERFORMAT, fmt, 0)
        return self.data.get(fmt)

    def EnumClipboardFormats(self, fmt):
        formats = list(self.data)
        index = formats.index(fmt) + 1 if fmt in formats else 0
        return formats[index] if index < len(formats) else 0

    def GetClipboardOwner(self):
        return self.owner

    def SendMessageW(self, hwnd, msg, wparam, lparam):
        return self.paster._wndproc(hwnd, msg, wparam, lparam)

    def to_global(self, data):
        return data

    def from_global(self, handle):
        return handle

    def format_name(self, fmt):
        return ""

    def GlobalFree(self, handle):
        return None

    def DefWindowProcW(self, *args):
        return 0

    # what the rest of the desktop does
    def user_copies(self, text):
        self.data = {CF_UNICODETEXT: (text + "\0").encode("utf-16-le")}
        self.owner = OTHER_APP

    def app_reads(self):
        """An app answering a paste keystroke: the text it gets, or None."""
        raw = self.GetClipboardData(CF_UNICODETEXT)
        return raw.decode("utf-16-le").rstrip("\0") if raw else None


@pytest.fixture
def board(monkeypatch):
    # Restores are run by hand below, never by a timer behind the test.
    monkeypatch.setattr(clipboard_win, "RESTORE_AFTER_S", 3600)
    monkeypatch.setattr(clipboard_win, "RESTORE_AFTER_UNREAD_S", 3600)
    clip = FakeClipboard()
    paster = clipboard_win.Paster()
    paster._api, paster._hwnd, paster._exclude = clip, PASTER, []
    clip.paster = paster
    clip.user_copies("the user's own clipboard")
    yield clip, paster
    if paster._timer:
        paster._timer.cancel()


def test_a_paste_the_app_reads_lands_and_the_clipboard_comes_back(board):
    clip, paster = board
    pasted = []
    assert paster.paste("hello", lambda: pasted.append(clip.app_reads())
                        or True, timeout=0.05) is True
    assert pasted == ["hello"]
    paster.flush()
    assert clip.app_reads() == "the user's own clipboard"


def test_a_paste_nobody_read_cannot_land_late(board):
    """The words are offered again next pass; a late read must not paste
    them as well, or the user's clipboard in their place."""
    clip, paster = board
    assert paster.paste("hello", lambda: True, timeout=0.01) is False
    assert clip.app_reads() is None         # the keystroke arrives late
    paster.flush()
    assert clip.app_reads() == "the user's own clipboard"


def test_after_an_unread_paste_the_next_one_must_really_be_read(board):
    """Taking the clipboard again used to copy our own delayed text as the
    user's: that read rendered it, the next paste counted as taken before
    any keystroke went out, and the user's clipboard was lost for good."""
    clip, paster = board
    assert paster.paste("first", lambda: True, timeout=0.01) is False
    clip.app_reads()                         # the stale keystroke, spent
    assert paster.paste("second", lambda: True, timeout=0.01) is False
    clip.app_reads()
    paster.flush()
    assert clip.app_reads() == "the user's own clipboard"


def test_nothing_new_is_offered_while_a_stale_keystroke_may_land(board):
    """It would read the new text, and the new keystroke paste it again."""
    clip, paster = board
    assert paster.paste("first", lambda: True, timeout=0.01) is False
    sent = []
    assert paster.paste("second", lambda: sent.append(1) or True,
                        timeout=0.01) is None
    assert sent == []                        # typed by the caller instead
    clip.app_reads()                         # the stale keystroke arrives
    assert paster.paste("second", lambda: clip.app_reads() == "second",
                        timeout=0.05) is True


def test_back_to_back_pastes_keep_the_first_saved_clipboard(board):
    clip, paster = board
    for word in ("one", "two", "three"):
        got = []
        assert paster.paste(word, lambda: got.append(clip.app_reads())
                            or True, timeout=0.05) is True
        assert got == [word]
    paster.flush()
    assert clip.app_reads() == "the user's own clipboard"


def test_a_copy_made_between_pastes_is_the_one_kept(board):
    clip, paster = board
    paster.paste("one", lambda: clip.app_reads() and True, timeout=0.05)
    clip.user_copies("copied mid-dictation")
    paster.paste("two", lambda: clip.app_reads() and True, timeout=0.05)
    paster.flush()
    assert clip.app_reads() == "copied mid-dictation"


def _readers(board, target_pid=500):
    """The board, with whoever opens the clipboard identified by process."""
    clip, paster = board
    clip.reader = None
    clip.GetOpenClipboardWindow = lambda: clip.reader
    clip.pids = {1: target_pid, 2: 999}
    paster._api.window_pid = lambda hwnd: clip.pids.get(hwnd, 0)

    def read_as(hwnd):
        clip.reader = hwnd
        try:
            return clip.app_reads()
        finally:
            clip.reader = None

    return clip, paster, read_as


def test_a_clipboard_monitor_is_given_nothing_and_cannot_fake_the_paste(
        board):
    """A monitor reading first used to count as the paste landing: the
    clipboard went back under the app, which then pasted the user's own."""
    clip, paster, read_as = _readers(board)
    got = {}

    def keystroke():
        got["monitor"] = read_as(2)
        return True

    assert paster.paste("hello", keystroke, timeout=0.01,
                        readers={500}) is False
    assert got["monitor"] is None


def test_the_target_app_still_gets_it_after_a_monitor_looked(board):
    clip, paster, read_as = _readers(board)
    got = {}

    def keystroke():
        got["monitor"] = read_as(2)
        got["app"] = read_as(1)
        return True

    assert paster.paste("hello", keystroke, timeout=0.05,
                        readers={500}) is True
    assert got == {"monitor": None, "app": "hello"}


def test_a_reader_without_a_window_is_not_refused(board):
    clip, paster, read_as = _readers(board)
    assert paster.paste("hello", lambda: read_as(None) == "hello",
                        timeout=0.05, readers={500}) is True


def test_a_helper_process_of_the_target_app_is_allowed_to_read(board):
    """Chromium/Electron reads the clipboard from a helper process (renderer,
    utility, GPU) with another PID but the same executable name. The window's
    PID alone must not refuse it and leave the transcript off the screen."""
    clip, paster, read_as = _readers(board)
    clip.pids[3] = 777
    names = {500: "code.exe", 777: "code.exe", 999: "clipboard-manager.exe"}
    clip.process_name = lambda pid: names.get(pid, "")
    got = {}

    def keystroke():
        got["helper"] = read_as(3)
        return True

    assert paster.paste("hello", keystroke, timeout=0.05,
                        readers={500}) is True
    assert got == {"helper": "hello"}


def test_a_helper_process_of_another_app_is_still_refused(board):
    clip, paster, read_as = _readers(board)
    clip.pids[8] = 888
    names = {500: "code.exe", 888: "clipboard-manager.exe"}
    clip.process_name = lambda pid: names.get(pid, "")
    assert paster.paste("hello", lambda: read_as(8) is not None and True,
                        timeout=0.01, readers={500}) is False
