"""FieldLock against a stand-in accessibility bus."""

from whisper_flow import atspi_target


class St:
    ACTIVE, FOCUSED, DEFUNCT = "active", "focused", "defunct"


class Atspi:
    StateType = St


class Node:
    def __init__(self, states=(), children=(), editable=False, text=""):
        self.states, self.children, self._editable = set(states), list(children), editable
        self.text, self.caret, self.calls = text, len(text), []

    def get_state_set(self):
        outer = self

        class S:
            def contains(self, s):
                return s in outer.states
        return S()

    def get_child_count(self):
        return len(self.children)

    def get_child_at_index(self, i):
        return self.children[i]

    def get_editable_text_iface(self):
        return self if self._editable else None

    def get_text_iface(self):
        return self

    def get_caret_offset(self):
        return self.caret

    def set_caret_offset(self, n):
        self.caret = n

    def get_character_count(self):
        return len(self.text)

    def insert_text(self, pos, text, nbytes):
        self.calls.append((pos, text, nbytes))
        self.text = self.text[:pos] + text + self.text[pos:]
        return True


class Desktop(Node):
    pass


def lock_for(tree):
    Atspi.get_desktop = staticmethod(lambda i: tree)
    field = atspi_target.FieldLock(loader=lambda: Atspi)
    field.start()
    return field


def app(*windows):
    return Node(children=windows)


def test_it_finds_the_focused_editable_field_in_the_active_window():
    target = Node({St.FOCUSED}, editable=True, text="hi ")
    other = Node(editable=True)
    window = Node({St.ACTIVE}, [Node(children=[other, target])])
    behind = Node(children=[Node({St.FOCUSED}, editable=True)])
    field = lock_for(Node(children=[app(behind), app(window)]))
    assert field.locked() is True
    assert field.insert("there") is True
    assert target.text == "hi there" and other.calls == [] and behind.children[0].calls == []


def test_inserts_continue_where_the_last_one_ended_and_count_bytes():
    target = Node({St.FOCUSED}, editable=True, text="ab")
    field = lock_for(Node(children=[app(Node({St.ACTIVE}, [target]))]))
    field.insert("é")
    field.insert("!")
    assert target.calls == [(2, "é", 2), (3, "!", 1)]
    assert target.caret == 4


def test_a_focused_field_that_is_not_editable_is_not_locked():
    window = Node({St.ACTIVE}, [Node({St.FOCUSED})])
    assert lock_for(Node(children=[app(window)])).locked() is False


def test_no_bus_means_no_lock():
    field = atspi_target.FieldLock(loader=lambda: None)
    field.start()
    assert field.locked() is False and field.insert("x") is False


def test_a_field_that_has_gone_cannot_be_inserted_into():
    target = Node({St.FOCUSED}, editable=True)
    field = lock_for(Node(children=[app(Node({St.ACTIVE}, [target]))]))
    target.states.add(St.DEFUNCT)
    assert field.insert("x") is False


def test_has_focus_follows_the_field():
    target = Node({St.FOCUSED}, editable=True)
    field = lock_for(Node(children=[app(Node({St.ACTIVE}, [target]))]))
    assert field.has_focus() is True
    target.states.discard(St.FOCUSED)
    assert field.has_focus() is False


def test_a_new_search_forgets_the_old_field():
    target = Node({St.FOCUSED}, editable=True)
    field = lock_for(Node(children=[app(Node({St.ACTIVE}, [target]))]))
    assert field.locked()
    lock_for(Node(children=[]))      # nothing focused now
    field2 = atspi_target.FieldLock(loader=lambda: Atspi)
    field2.start()
    assert field2.locked() is False
