# Working in this repository

## Git

**No pull requests. Merge directly to master, always.** Commit the work and
push it to `master`. Do not open a PR, do not ask whether one is wanted, and
do not leave finished work sitting on a branch waiting to be merged.

## Definition of done

Before handing work back:

- the relevant tests pass (and the full suite when the change warrants it)
- the work is committed
- the commit is pushed to `master`
- CI is checked and the run/link is reported

## Design

Anything the app draws follows `DESIGN.md`. Read it before changing the
settings window, a toast, a dialog or the pill.

GTK is deliberately unpinned: the Windows build takes gvsbuild's newest GTK 4
and libadwaita release on every run (and the Python its wheels are built for), and the Linux AppImage uses the host's. Keep it
that way. When a new GTK breaks something, fix the app, not the version.

## Tests

`pytest` runs the whole suite. The GTK tests exercise the real window in a
fresh interpreter, and they skip - silently - wherever GTK4, libadwaita or a
display is missing, so a green run on a machine without them has not tested
the UI at all. On Linux that needs the distro's PyGObject, which lives in
`/usr/lib/python3/dist-packages` and is invisible to any interpreter but the
distro's own:

```sh
sudo apt-get install -y portaudio19-dev libevdev-dev \
    python3-gi gir1.2-gtk-4.0 gir1.2-adw-1 libgtk-4-dev libcairo2-dev xvfb
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -e ".[dev]"
PYSTRAY_BACKEND=xorg xvfb-run -a .venv/bin/pytest -q
```

`PYSTRAY_BACKEND=xorg` matters: pystray picks a backend when it is imported,
and left alone it takes GTK 3, which cannot share a process with the GTK 4
the app itself uses.

Two things do not run on an Ubuntu machine and skip by design: the overlay
tests, which need a `Gtk4LayerShell` typelib Ubuntu does not package, and the
Windows-native tests.

### The toolchain is pinned, and a bump is a change of its own

CI installs its test tools fresh on every run, so the versions in
`pyproject.toml` (`pytest==9.2.0`, `ruff==0.16.4`) are the contract, and the
Windows job repeats the pytest pin in `build.yml` because it installs no
linters. Bump a pin deliberately, in a change that runs both CI jobs and
fixes whatever the new version breaks. pytest 9.2 changed how `monkeypatch`
restores an attribute, a suite that had passed the day before went red on a
push that touched none of those tests, and master stayed red for a month.

`uv.lock` predates this and is stale (it still records version 0.1.0 of the
project). Do not treat it as the source of truth until it has been
regenerated.

### Tests must be able to say where they cannot run

A test that cannot run on a platform skips by **platform**, not by capability.
The Windows job has GTK and cairo installed, so `pytest.importorskip("gi")`
does not stand a Wayland test down - it fails on `hud_app.enable_blur_rows`,
which only the Linux overlay defines. Same for anything reaching evdev.

A test must not pass because of an ambient display either. Name the
`WAYLAND_DISPLAY` socket and create it, or unset `DISPLAY` and prove the
fallback; a suite that only passes because xvfb exported one is testing xvfb.

Neither does a green Linux run prove the Windows job. File handles are the
other platform gate: Linux unlinks an open file, Windows raises WinError 32.
A child that deletes a temp file under a polling reader must stop and join
the reader first, or the same test passes here and fails there by luck.

### Do not monkeypatch an attribute of a Mock

pytest 9.2 saves the old value from the target's instance `__dict__` and undoes
the patch with `delattr`. On a Mock, a generated child lives outside that
dict, so the undo deletes a name that was never there and Mock marks it
permanently missing - every later test patching it gets "has no attribute".
Replace the stub (`monkeypatch.setattr(module, "_user32", fresh_stub)`) or
give the stub its calls where it is built.

### When CI is red and local is green

Read the versions in the CI job header first - pytest and Python are printed
there before any test runs - then install that exact pytest into a throwaway
venv and run the failing file. That is what turned this month-long failure
into a one-line fix. And a red master is stop-the-line: it is fixed before
anything else starts.
