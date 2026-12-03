import glob
import json

import pytest

from k0ntr0l.plugin import load_plugin

TOML = 'name = "T"\nwindow = "T win"\n[keys]\nleft = "move left"\nspace = "jump"\n'


@pytest.mark.parametrize("fname", ["p.toml", "p", "p.txt", "p.tml", "p.TOML"])
def test_toml_any_name(tmp_path, fname):
    f = tmp_path / fname
    f.write_text(TOML)
    p = load_plugin(f)
    assert p.name == "T" and p.keys == {"left": "move left", "space": "jump"}


def test_toml_with_bom(tmp_path):
    f = tmp_path / "p.toml"
    f.write_bytes("\ufeff".encode() + TOML.encode())
    assert load_plugin(f).window == "T win"


@pytest.mark.parametrize("fname", ["p.json", "p", "p.txt"])
def test_json(tmp_path, fname):
    f = tmp_path / fname
    f.write_text(json.dumps({"name": "J", "keys": {"z": "fire"}}))
    assert load_plugin(f).keys == {"z": "fire"}


def test_bad_toml_message(tmp_path):
    f = tmp_path / "p.toml"
    f.write_text('name = "T"\nabout = "installed in "C:\\Games\\T""\n[keys]\nleft = "move left"\n')
    with pytest.raises(ValueError, match="not valid TOML"):
        load_plugin(f)


def test_unquoted_value_message(tmp_path):
    f = tmp_path / "p.toml"
    f.write_text('name = "T"\n[keys]\nleft = move left\n')
    with pytest.raises(ValueError, match="double quotes"):
        load_plugin(f)


def test_missing_keys(tmp_path):
    f = tmp_path / "p.toml"
    f.write_text('name = "T"\n')
    with pytest.raises(ValueError, match="keys"):
        load_plugin(f)


def test_unknown_field(tmp_path):
    f = tmp_path / "p.toml"
    f.write_text('name = "T"\nhint = ["typo for hints"]\n[keys]\nleft = "move left"\n')
    with pytest.raises(ValueError, match="unknown field"):
        load_plugin(f)


def test_shipped_plugins_load():
    paths = sorted(glob.glob("plugins/*.toml"))
    assert paths
    for p in paths:
        load_plugin(p)
