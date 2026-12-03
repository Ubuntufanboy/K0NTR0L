"""Key names. Plugins name keys the way a player would ("left", "space", "z", "ctrl", "enter", "f1"); every keyboard
backend maps these canonical names to its own codes (X keysyms for XTest, evdev KEY_* codes for uinput)."""
from __future__ import annotations

ALIASES = {
    "arrowleft": "left", "arrow_left": "left", "leftarrow": "left", "left arrow": "left",
    "arrowright": "right", "arrow_right": "right", "rightarrow": "right", "right arrow": "right",
    "arrowup": "up", "arrow_up": "up", "uparrow": "up", "up arrow": "up",
    "arrowdown": "down", "arrow_down": "down", "downarrow": "down", "down arrow": "down",
    "spacebar": "space", " ": "space", "return": "enter", "esc": "escape", "control": "ctrl",
    "lctrl": "ctrl", "left ctrl": "ctrl", "leftctrl": "ctrl", "rctrl": "rctrl", "lshift": "shift",
    "left shift": "shift", "leftshift": "shift", "rshift": "rshift", "lalt": "alt", "left alt": "alt",
    "del": "delete", "ins": "insert", "pgup": "pageup", "pgdn": "pagedown", "bksp": "backspace",
}

# canonical name -> X11 keysym name
X_KEYSYM = {
    "left": "Left", "right": "Right", "up": "Up", "down": "Down", "space": "space", "enter": "Return",
    "escape": "Escape", "tab": "Tab", "backspace": "BackSpace", "ctrl": "Control_L", "rctrl": "Control_R",
    "shift": "Shift_L", "rshift": "Shift_R", "alt": "Alt_L", "ralt": "Alt_R", "delete": "Delete",
    "insert": "Insert", "home": "Home", "end": "End", "pageup": "Prior", "pagedown": "Next",
    "minus": "minus", "equal": "equal", "comma": "comma", "period": "period", "slash": "slash",
    "semicolon": "semicolon", "apostrophe": "apostrophe", "bracketleft": "bracketleft",
    "bracketright": "bracketright", "backslash": "backslash", "grave": "grave",
    **{f"f{i}": f"F{i}" for i in range(1, 13)},
    **{f"kp{i}": f"KP_{i}" for i in range(10)},
}

# canonical name -> evdev KEY_* name
EVDEV = {
    "left": "KEY_LEFT", "right": "KEY_RIGHT", "up": "KEY_UP", "down": "KEY_DOWN", "space": "KEY_SPACE",
    "enter": "KEY_ENTER", "escape": "KEY_ESC", "tab": "KEY_TAB", "backspace": "KEY_BACKSPACE",
    "ctrl": "KEY_LEFTCTRL", "rctrl": "KEY_RIGHTCTRL", "shift": "KEY_LEFTSHIFT", "rshift": "KEY_RIGHTSHIFT",
    "alt": "KEY_LEFTALT", "ralt": "KEY_RIGHTALT", "delete": "KEY_DELETE", "insert": "KEY_INSERT",
    "home": "KEY_HOME", "end": "KEY_END", "pageup": "KEY_PAGEUP", "pagedown": "KEY_PAGEDOWN",
    "minus": "KEY_MINUS", "equal": "KEY_EQUAL", "comma": "KEY_COMMA", "period": "KEY_DOT", "slash": "KEY_SLASH",
    "semicolon": "KEY_SEMICOLON", "apostrophe": "KEY_APOSTROPHE", "bracketleft": "KEY_LEFTBRACE",
    "bracketright": "KEY_RIGHTBRACE", "backslash": "KEY_BACKSLASH", "grave": "KEY_GRAVE",
    **{f"f{i}": f"KEY_F{i}" for i in range(1, 13)},
    **{f"kp{i}": f"KEY_KP{i}" for i in range(10)},
}


def canon(name: str) -> str:
    """Canonical key name: lower-case, aliases resolved. Single letters/digits stay as they are."""
    k = str(name).strip().lower()
    k = ALIASES.get(k, k)
    if len(k) == 1 and (k.isalnum()):
        return k
    if k in X_KEYSYM:
        return k
    raise ValueError(f"unknown key {name!r}; use names like left, space, z, ctrl, enter, f1")


def x_keysym(name: str) -> str:
    k = canon(name)
    return k if len(k) == 1 else X_KEYSYM[k]


def evdev_code(name: str) -> str:
    k = canon(name)
    return f"KEY_{k.upper()}" if len(k) == 1 else EVDEV[k]
