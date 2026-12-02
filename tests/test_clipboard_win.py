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
