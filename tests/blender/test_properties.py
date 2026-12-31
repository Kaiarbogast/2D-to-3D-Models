"""Property-based tests for the ``blender`` module (contracts/blender.py).

Central property, for both public functions: for ANY input the call either
returns something that satisfies the contract or raises one of the documented
errors (``BlenderInputError`` / ``BlenderNotFoundError`` / ``BlenderRunError``)
- never anything else.

Tests that start the stand-in program keep the number of examples small:
starting a process costs a few tenths of a second.

The tests of rule F6 (old leftovers in the temporary directory) give every
generated example a temporary directory of its own - like every test of this
folder they never look at, or remove anything from, the user's real one.
"""

from __future__ import annotations

import os
import re
import string
import uuid
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from contracts.blender import (
    BLENDER_ENV_VAR,
    STALE_TEMP_HOURS,
    TEMP_PREFIX,
    BlenderError,
    BlenderInputError,
    BlenderNotFoundError,
    BlenderOptions,
    BlenderResult,
    BlenderRunError,
)
from contracts.common import RESERVED_NAMES, SAFE_NAME_PATTERN, is_safe_name
from contracts.mesh import Mesh
from sketch2piece.blender import find_blender, finish

_QUIET = [HealthCheck.function_scoped_fixture, HealthCheck.too_slow, HealthCheck.data_too_large]
FAST = settings(max_examples=150, deadline=None, database=None, suppress_health_check=_QUIET)
MEDIUM = settings(max_examples=40, deadline=None, database=None, suppress_health_check=_QUIET)
SPAWNING = settings(max_examples=6, deadline=None, database=None, suppress_health_check=_QUIET)

SUCCEEDING_MODES = ("ok", "chatty", "version_fail")
FAILING_MODES = ("exit3", "exit3_with_outputs", "no_output", "empty_output")


class FsPath:
    def __init__(self, path):
        self._path = str(path)

    def __fspath__(self) -> str:
        return self._path


# --------------------------------------------------------------------------
# strategies
# --------------------------------------------------------------------------
# Text that is not a network address: "\\server\share" would make Windows go
# and look for a server, which is slow and is not what is being tested.
plain_text = st.text(max_size=200).filter(lambda s: not s.startswith(("\\\\", "//")))
no_separator_text = st.text(
    alphabet=st.characters(blacklist_characters="\\/\x00", blacklist_categories=("Cs",)), max_size=60
)

not_a_path = st.one_of(
    st.integers(),
    st.floats(allow_nan=True, allow_infinity=True),
    st.booleans(),
    st.complex_numbers(allow_nan=False),
    st.lists(st.text(max_size=5), max_size=3),
    st.tuples(st.text(max_size=5)),
    st.dictionaries(st.text(max_size=3), st.integers(), max_size=2),
    st.frozensets(st.integers(), max_size=2),
    st.builds(object),
)

not_a_mesh = st.one_of(
    st.none(),
    st.integers(),
    st.floats(allow_nan=True),
    st.text(max_size=20),
    st.binary(max_size=20),
    st.lists(st.lists(st.floats(allow_nan=False, allow_infinity=False), min_size=3, max_size=3), max_size=4),
    st.dictionaries(st.sampled_from(["vertices", "faces", "colors", "x"]), st.lists(st.integers(), max_size=3)),
    st.builds(object),
)

not_a_folder = st.one_of(
    st.none(),
    st.just(""),
    st.integers(),
    st.floats(allow_nan=True),
    st.booleans(),
    st.lists(st.text(max_size=5), max_size=3),
    st.dictionaries(st.text(max_size=3), st.text(max_size=3), max_size=2),
    st.builds(object),
)

not_options = st.one_of(
    st.integers(),
    st.floats(allow_nan=True),
    st.booleans(),
    st.text(max_size=20),
    st.lists(st.text(max_size=5), max_size=3),
    st.dictionaries(
        st.sampled_from(["basename", "render", "save_blend", "render_size", "blender_path", "other"]),
        st.one_of(st.booleans(), st.integers(), st.text(max_size=8)),
        max_size=3,
    ),
    st.builds(object),
)

_NAME_FIRST = string.ascii_letters + string.digits
safe_names = st.builds(
    lambda first, rest: first + rest,
    st.sampled_from(_NAME_FIRST),
    st.text(alphabet=_NAME_FIRST + "-_", max_size=30),
).filter(lambda name: name.upper() not in RESERVED_NAMES)  # CON, NUL, COM1 ... are refused

# device names in any letter case, and names that only look like them
_reserved_spellings = st.sampled_from(sorted(RESERVED_NAMES)).flatmap(
    lambda name: st.tuples(*[st.booleans()] * len(name)).map(
        lambda upper: "".join(c.upper() if u else c.lower() for c, u in zip(name, upper))
    )
)
_near_reserved = st.builds(
    lambda name, tail: name + tail, _reserved_spellings, st.sampled_from(["0", "1", "_", "-", "x", "\n", " ", ".", ""])
)


def _is_safe_by_the_book(name: str) -> bool:
    """The rule as contracts/common.py words it, spelled out independently."""
    return (
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name) is not None
        and name.upper() not in {"CON", "PRN", "AUX", "NUL", *(f"{p}{n}" for p in ("COM", "LPT") for n in "123456789")}
    )


@st.composite
def meshes(draw, textured=None) -> Mesh:
    """Any small valid mesh; with ``textured`` None it has a texture half the time."""
    n = draw(st.integers(3, 12))
    number = st.floats(-1000.0, 1000.0, width=32, allow_nan=False, allow_infinity=False)
    vertices = draw(st.lists(st.tuples(number, number, number), min_size=n, max_size=n))
    m = draw(st.integers(1, 10))
    faces = draw(st.lists(st.permutations(list(range(n))).map(lambda p: list(p[:3])), min_size=m, max_size=m))
    channel = st.integers(0, 255)
    colors = draw(st.lists(st.tuples(channel, channel, channel), min_size=n, max_size=n))
    if textured is None:
        textured = draw(st.booleans())
    if not textured:
        return Mesh(vertices=vertices, faces=faces, colors=colors)
    height, width = draw(st.integers(16, 40)), draw(st.integers(16, 40))
    seed = draw(st.integers(0, 2**32 - 1))
    texture = np.random.default_rng(seed).integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    unit = st.one_of(st.floats(0.0, 1.0, width=32), st.sampled_from([0.0, 1.0, 0.5]))
    corner_uvs = draw(st.lists(st.lists(st.tuples(unit, unit), min_size=3, max_size=3), min_size=m, max_size=m))
    return Mesh(vertices=vertices, faces=faces, colors=colors, corner_uvs=corner_uvs, texture=texture)


def fresh(tmp_path: Path) -> Path:
    """A folder name not used by any earlier example of the same test."""
    return tmp_path / f"case_{uuid.uuid4().hex[:10]}"


@pytest.fixture
def all_standins(standins):
    """One stand-in per behaviour, written once per test."""
    return {mode: standins(mode) for mode in SUCCEEDING_MODES + FAILING_MODES + ("only_blend",)}


# --------------------------------------------------------------------------
# find_blender
# --------------------------------------------------------------------------
@FAST
@given(text=plain_text)
@example(text="")
@example(text="\x00")
@example(text="nul")
@example(text="con")
@example(text="a" * 40000)
@example(text="blender")
@example(text="?*<>|\"")
@example(text=" . ")
def test_property_find_any_string_gives_none_or_that_existing_file(text):
    found = find_blender(text)
    assert found is None or isinstance(found, Path)
    if found is not None:
        assert found.is_file()
        assert os.path.samefile(found, text)


@FAST
@given(text=plain_text, wrap=st.sampled_from(["path", "pathlike"]))
def test_property_find_any_path_object_gives_none_or_that_existing_file(text, wrap):
    given_path = Path(text) if wrap == "path" else FsPath(text)
    found = find_blender(given_path)
    assert found is None or (isinstance(found, Path) and found.is_file())


@FAST
@given(junk=not_a_path)
def test_property_find_any_other_type_raises_input_error(junk):
    with pytest.raises(BlenderInputError):
        find_blender(junk)


@MEDIUM
@given(
    env_value=st.one_of(st.none(), no_separator_text),
    path_entries=st.lists(no_separator_text.filter(lambda s: os.pathsep not in s), max_size=4),
)
def test_property_find_with_any_environment_never_raises(env_value, path_entries):
    with pytest.MonkeyPatch.context() as patch:
        if env_value is None:
            patch.delenv(BLENDER_ENV_VAR, raising=False)
        else:
            patch.setenv(BLENDER_ENV_VAR, env_value)
        patch.setenv("PATH", os.pathsep.join(path_entries))
        found = find_blender()
        assert found is None or (isinstance(found, Path) and found.is_file())


@MEDIUM
@given(use_env=st.booleans(), use_path=st.booleans(), explicit=st.sampled_from(["none", "existing", "missing"]))
def test_property_find_search_order(kit, tmp_path, blender_free_env, use_env, use_path, explicit):
    """Whatever combination of places holds a Blender, the documented order decides."""
    from_env = kit.dummy_program(tmp_path / "from_env")
    explicit_file = kit.dummy_program(tmp_path / "explicit")
    on_path = blender_free_env.path_dir / from_env.name
    with pytest.MonkeyPatch.context() as patch:
        if use_env:
            patch.setenv(BLENDER_ENV_VAR, str(from_env))
        if use_path:
            kit.dummy_program(blender_free_env.path_dir)
        elif on_path.exists():
            on_path.unlink()
        try:
            if explicit == "existing":
                assert kit.same_path(find_blender(explicit_file), explicit_file)
            elif explicit == "missing":
                assert find_blender(tmp_path / "missing" / "blender.exe") is None
            else:
                found = find_blender()
                if use_env:
                    assert kit.same_path(found, from_env)
                elif use_path:
                    assert kit.same_path(found, on_path)
                elif os.name == "nt":
                    # only on Windows can the usual install folders be hidden
                    assert found is None
        finally:
            if on_path.exists():
                on_path.unlink()


# --------------------------------------------------------------------------
# finish - wrong input is always BlenderInputError
# --------------------------------------------------------------------------
@MEDIUM
@given(junk=not_a_mesh)
def test_property_finish_anything_but_a_mesh_raises_input_error(standins, tmp_path, junk):
    standin = standins("ok")
    with pytest.raises(BlenderInputError):
        finish(junk, fresh(tmp_path), BlenderOptions(blender_path=standin.path, timeout_s=60.0))


@MEDIUM
@given(junk=not_a_folder)
def test_property_finish_anything_but_a_folder_raises_input_error(standins, kit, junk):
    standin = standins("ok")
    with pytest.raises(BlenderInputError):
        finish(kit.tetra_mesh(), junk, BlenderOptions(blender_path=standin.path, timeout_s=60.0))


@MEDIUM
@given(junk=not_options)
def test_property_finish_anything_but_options_raises_input_error(standins, kit, tmp_path, junk):
    standin = standins("ok")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(BLENDER_ENV_VAR, str(standin.path))
        with pytest.raises(BlenderInputError):
            finish(kit.tetra_mesh(), fresh(tmp_path), junk)


@MEDIUM
@given(mesh=st.one_of(not_a_mesh, st.just("valid")), folder=st.one_of(not_a_folder, st.just("valid")),
       options=st.one_of(not_options, st.just("valid")))
def test_property_finish_any_mix_with_something_wrong_raises_input_error(standins, kit, tmp_path, mesh, folder, options):
    if mesh == "valid" and folder == "valid" and options == "valid":
        return  # nothing wrong: covered by the tests further down
    standin = standins("ok")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(BLENDER_ENV_VAR, str(standin.path))
        with pytest.raises(BlenderInputError):
            finish(
                kit.tetra_mesh() if mesh == "valid" else mesh,
                fresh(tmp_path) if folder == "valid" else folder,
                BlenderOptions(blender_path=standin.path, timeout_s=60.0) if options == "valid" else options,
            )
    assert standin.jobs() == []


# --------------------------------------------------------------------------
# finish - valid input against the stand-in
# --------------------------------------------------------------------------
@SPAWNING
@given(
    mesh=meshes(),
    basename=safe_names,
    save_blend=st.booleans(),
    render=st.booleans(),
    render_size=st.integers(64, 4096),
)
def test_property_finish_valid_input_satisfies_F1_F2_F3(standins, kit, tmp_path, mesh, basename, save_blend, render, render_size):
    standin = standins("ok")
    out_dir = fresh(tmp_path)
    options = BlenderOptions(
        blender_path=standin.path,
        basename=basename,
        save_blend=save_blend,
        render=render,
        render_size=render_size,
        timeout_s=60.0,
    )
    result = finish(mesh, out_dir, options)
    kit.check_result(result, standin.path, out_dir, options)
    assert result.version == "4.5.3"
    if not (save_blend or render):
        assert result.files == {}
        assert standin.jobs() == []
        return
    starts = standin.starts()
    assert [c["kind"] for c in starts] == ["version", "job"]
    assert starts[0]["argv"] == ["--version"]
    assert starts[1]["argv"] == kit.expected_job_arguments(starts[1])
    kit.check_job(starts[1], out_dir, options)
    kit.check_mesh_file(starts[1], mesh)
    kit.check_temp_files_gone(starts[1])
    assert standin.marker in result.log_tail


@settings(max_examples=6, deadline=None, database=None, suppress_health_check=_QUIET)
@given(mesh=meshes(textured=True), save_blend=st.booleans(), render=st.booleans(), fails=st.booleans())
def test_property_finish_any_texture_travels_exactly_and_is_cleaned_up(
    all_standins, kit, tmp_path, mesh, save_blend, render, fails
):
    """Whatever the picture and the UV numbers: the PNG decodes to exactly the
    mesh's texture, ``v`` arrives as ``1 - v``, and the temporary files are
    gone afterwards - also when the run fails."""
    if not (save_blend or render):
        save_blend = True  # (with nothing asked for there is no job run to look at)
    standin = all_standins["no_output" if fails else "ok"]
    standin.clear()
    out_dir = fresh(tmp_path)
    options = BlenderOptions(blender_path=standin.path, save_blend=save_blend, render=render, timeout_s=60.0)
    if fails:
        with pytest.raises(BlenderRunError):
            finish(mesh, out_dir, options)
    else:
        kit.check_result(finish(mesh, out_dir, options), standin.path, out_dir, options)
    (call,) = standin.jobs()
    kit.check_job(call, out_dir, options)
    assert isinstance(call["job"]["texture"], str)
    kit.check_mesh_file(call, mesh)
    kit.check_temp_files_gone(call)


@settings(max_examples=8, deadline=None, database=None, suppress_health_check=_QUIET)
@given(
    mode=st.sampled_from(SUCCEEDING_MODES + FAILING_MODES + ("only_blend",)),
    save_blend=st.booleans(),
    render=st.booleans(),
)
def test_property_finish_outcome_follows_the_success_rule(all_standins, kit, tmp_path, mode, save_blend, render):
    """Success = exit code 0 AND every requested file exists and is not empty.
    Anything else is BlenderRunError.  Nothing requested = no job run at all."""
    standin = all_standins[mode]
    standin.clear()
    out_dir = fresh(tmp_path)
    options = BlenderOptions(
        blender_path=standin.path, save_blend=save_blend, render=render, timeout_s=60.0
    )
    if not (save_blend or render):
        should_succeed = True
    elif mode in SUCCEEDING_MODES:
        should_succeed = True
    elif mode == "only_blend":
        should_succeed = not render
    else:
        should_succeed = False

    if should_succeed:
        result = finish(kit.tetra_mesh(), out_dir, options)
        kit.check_result(result, standin.path, out_dir, options)
        assert result.version == (None if mode == "version_fail" else "4.5.3")
        if not (save_blend or render):
            assert standin.jobs() == []
    else:
        with pytest.raises(BlenderRunError) as caught:
            finish(kit.tetra_mesh(), out_dir, options)
        assert standin.marker in str(caught.value)
    for call in standin.jobs():
        kit.check_temp_files_gone(call)


@settings(max_examples=4, deadline=None, database=None, suppress_health_check=_QUIET)
@given(segment=no_separator_text.filter(lambda s: s.strip(" .") != ""))
@example(segment="a<b>c")
@example(segment="what?")
@example(segment="star*name")
@example(segment='quo"te')
@example(segment="pipe|name")
@example(segment="colon:name")
@example(segment="nul")
@example(segment="trailing.")
@example(segment="x" * 300)
@example(segment="tab\tand\nnewline")
@example(segment="plain folder")
@example(segment="\u30c9\u30e9\u30b4\u30f3 \u00e9\u00e8 \u043a\u043e\u043d\u044c")
def test_property_finish_any_folder_name_gives_a_result_or_a_typed_error(standins, kit, tmp_path, segment):
    """Folder names the operating system refuses must not leak an OSError."""
    standin = standins("ok")
    out_dir = str(fresh(tmp_path)) + os.sep + segment
    options = BlenderOptions(blender_path=standin.path, timeout_s=60.0)
    try:
        result = finish(kit.tetra_mesh(), out_dir, options)
    except BlenderError:
        return
    kit.check_result(result, standin.path, out_dir, options)


@settings(max_examples=16, deadline=None, database=None, suppress_health_check=_QUIET)
@given(
    mesh=st.one_of(meshes(), not_a_mesh),
    folder=st.one_of(st.just("valid"), not_a_folder, no_separator_text),
    options=st.one_of(
        st.sampled_from(
            ["ok", "exit3", "no_output", "missing", "none-with-env"]
            # "nothing installed" can only be arranged on Windows (see conftest.py)
            + (["none-without-env"] if os.name == "nt" else [])
        ),
        not_options,
    ),
)
def test_property_finish_any_input_gives_a_result_or_a_documented_error(
    all_standins, kit, tmp_path, mesh, folder, options
):
    """The central promise: "Nothing else may escape"."""
    base = fresh(tmp_path)
    if isinstance(folder, str) and folder == "valid":
        out_dir = base / "out"
    elif isinstance(folder, str) and folder != "":
        out_dir = str(base) + os.sep + folder
    else:
        out_dir = folder
    with pytest.MonkeyPatch.context() as patch:
        if options in ("ok", "exit3", "no_output"):
            given_options = BlenderOptions(blender_path=all_standins[options].path, timeout_s=60.0)
        elif options == "missing":
            given_options = BlenderOptions(blender_path=base / "missing" / "blender")
        elif options == "none-with-env":
            patch.setenv(BLENDER_ENV_VAR, str(all_standins["ok"].path))
            given_options = None
        elif options == "none-without-env":
            given_options = None
        else:
            given_options = options
        try:
            result = finish(mesh, out_dir, given_options)
        except (BlenderInputError, BlenderNotFoundError, BlenderRunError):
            return
        assert isinstance(result, BlenderResult)
        assert isinstance(mesh, Mesh), "a result for something that is not a mesh"
        for path in result.files.values():
            assert Path(path).is_absolute() and Path(path).is_file() and Path(path).stat().st_size > 0
        assert len(result.log_tail) <= 4000


# --------------------------------------------------------------------------
# the version line
# --------------------------------------------------------------------------
# No dots: a stray "1.2.3" in the chatter must not be mistaken for a version by
# the test itself (whether such a line "looks like" one is not for us to say).
_chatter_line = st.text(alphabet=string.ascii_letters + string.digits + " :-_()\t", max_size=40).filter(
    lambda s: "blender" not in s.lower()
)
_version = st.tuples(st.integers(0, 99), st.integers(0, 99), st.integers(0, 99)).map(lambda v: "%d.%d.%d" % v)


@settings(max_examples=6, deadline=None, database=None, suppress_health_check=_QUIET)
@given(before=st.lists(_chatter_line, max_size=3), version=_version, after=st.lists(_chatter_line, max_size=3),
       second=st.one_of(st.none(), _version))
def test_property_version_is_the_first_line_that_looks_like_one(standins, kit, tmp_path, before, version, after, second):
    lines = [*before, f"Blender {version}", *after]
    if second is not None:
        lines.append(f"Blender {second}")
    standin = standins("ok", version_text="\n".join(lines))
    options = BlenderOptions(blender_path=standin.path, save_blend=False, render=False, timeout_s=60.0)
    result = finish(kit.tetra_mesh(), fresh(tmp_path), options)
    assert result.version == version
    assert result.files == {}


@settings(max_examples=5, deadline=None, database=None, suppress_health_check=_QUIET)
@given(lines=st.lists(_chatter_line, max_size=4))
def test_property_version_is_none_for_output_without_a_version_line(standins, kit, tmp_path, lines):
    standin = standins("ok", version_text="\n".join(lines))
    options = BlenderOptions(blender_path=standin.path, save_blend=False, render=False, timeout_s=60.0)
    result = finish(kit.tetra_mesh(), fresh(tmp_path), options)
    assert result.version is None
    assert result.files == {}


# --------------------------------------------------------------------------
# BlenderOptions (the boundary's own validation)
# --------------------------------------------------------------------------
@FAST
@given(name=st.one_of(st.text(max_size=80), safe_names, _reserved_spellings, _near_reserved,
                      safe_names.map(lambda name: name + "\n")))
@example(name="piece\n")
@example(name="CON")
@example(name="nul")
@example(name="Com1")
@example(name="lPt9")
@example(name="COM0")
@example(name="CON1")
@example(name="x" * 64)
@example(name="x" * 64 + "\n")
@example(name="x" * 65)
def test_property_options_basename_is_accepted_exactly_when_safe(name):
    safe = _is_safe_by_the_book(name)
    assert is_safe_name(name) is safe, "contracts.common.is_safe_name disagrees with its own description"
    assert (re.fullmatch(SAFE_NAME_PATTERN.strip("^$"), name) is not None) or not safe
    if safe:
        assert BlenderOptions(basename=name).basename == name
    else:
        with pytest.raises(ValidationError):
            BlenderOptions(basename=name)


@FAST
@given(thing=st.one_of(not_a_path, st.binary(max_size=8), st.none(), st.text(max_size=20)))
def test_property_is_safe_name_never_raises_and_is_false_for_anything_but_a_safe_str(thing):
    answer = is_safe_name(thing)
    assert isinstance(answer, bool)
    if not isinstance(thing, str):
        assert answer is False


@FAST
@given(size=st.integers(-10**6, 10**6), timeout=st.floats(allow_nan=True, allow_infinity=True))
def test_property_options_limits(size, timeout):
    if 64 <= size <= 4096:
        assert BlenderOptions(render_size=size).render_size == size
    else:
        with pytest.raises(ValidationError):
            BlenderOptions(render_size=size)
    if 0.0 < timeout <= 3600.0:
        assert BlenderOptions(timeout_s=timeout).timeout_s == timeout
    else:
        with pytest.raises(ValidationError):
            BlenderOptions(timeout_s=timeout)


# --------------------------------------------------------------------------
# finish - F6: exactly the old leftovers go, nothing else is touched
# --------------------------------------------------------------------------
_STALE = float(STALE_TEMP_HOURS)
_NAME_CHARS = string.ascii_lowercase + string.digits + "-_"
_tail = st.text(alphabet=_NAME_CHARS, max_size=10)
_odd_tail = st.text(alphabet=_NAME_CHARS + " .[]()", max_size=10).map(lambda text: text.rstrip(" ."))

# Names of every family: the module's own (they start with the prefix), the
# prefix cut short, the prefix somewhere but not at the start, anything else.
# (Lower case throughout: Windows does not tell upper from lower case in names.)
temp_names = st.one_of(
    _tail.map(lambda tail: TEMP_PREFIX + tail),
    _odd_tail.map(lambda tail: TEMP_PREFIX + tail),
    st.tuples(st.integers(1, len(TEMP_PREFIX) - 1), _tail).map(lambda cut: TEMP_PREFIX[: cut[0]] + cut[1]),
    st.tuples(st.sampled_from(["x", "old_", "tmp", "0"]), _tail).map(lambda pair: pair[0] + TEMP_PREFIX + pair[1]),
    st.text(alphabet=_NAME_CHARS, min_size=1, max_size=12),
).filter(lambda name: name.split(".")[0].upper() not in RESERVED_NAMES)

# How long ago something was last changed, in hours - never closer than six
# minutes to the limit, so that the time a test takes cannot change the answer.
temp_ages = st.one_of(
    st.none(),  # just now
    st.floats(0.0, _STALE - 0.1),
    st.floats(_STALE + 0.1, 24.0 * 365 * 5),
    st.floats(-72.0, 0.0),  # dated into the future
    st.sampled_from([_STALE - 0.1, _STALE + 0.1, 0.0]),
)

plantings = st.lists(
    st.tuples(
        temp_names,
        temp_ages,
        st.sampled_from(["folder", "folder", "folder", "file"]),
        st.sampled_from(["direct", "direct", "direct", "one level down"]),
    ),
    max_size=10,
    unique_by=lambda planting: planting[0],
)


def planted(kit, temp: Path, things):
    """Put the generated things into the temporary directory; the rule's own
    wording (``by_the_rule``) says which of them the next job run removes."""
    leftovers = kit.Leftovers(temp)
    for index, (name, age, kind, where) in enumerate(things):
        leftovers.by_the_rule(name if where == "direct" else f"holder #{index}/{name}", age, kind)
    return leftovers


@SPAWNING
@given(things=plantings, fails=st.booleans(), mesh=meshes())
@example(things=[(TEMP_PREFIX, _STALE + 0.1, "folder", "direct"), (TEMP_PREFIX[:-1], _STALE + 0.1, "folder", "direct"),
                 (TEMP_PREFIX + "f", 99.0, "file", "direct"), (TEMP_PREFIX + "d", 99.0, "folder", "one level down"),
                 (TEMP_PREFIX + "y", _STALE - 0.1, "folder", "direct")],
         fails=False, mesh=None)
def test_property_F6_a_job_run_removes_exactly_the_old_leftovers(standins, kit, tmp_path, things, fails, mesh):
    case = fresh(tmp_path)
    with kit.private_temp(case / "temp") as temp:
        leftovers = planted(kit, temp, things)
        standin = kit.write_standin(case / "standin", "exit3" if fails else "ok", watch=temp)
        options = BlenderOptions(blender_path=standin.path, timeout_s=60.0)
        try:
            result = finish(mesh if mesh is not None else kit.tetra_mesh(), case / "out", options)
        except BlenderRunError:
            assert fails
        else:
            assert not fails
            kit.check_result(result, standin.path, case / "out", options)
        leftovers.check_at_job_start(standin.jobs()[0])
        leftovers.check_after_a_job()


@SPAWNING
@given(things=plantings, mode=st.sampled_from(["ok", "version_fail"]), mesh=meshes())
def test_property_F6_a_call_that_starts_no_job_removes_nothing(standins, kit, tmp_path, things, mode, mesh):
    case = fresh(tmp_path)
    with kit.private_temp(case / "temp") as temp:
        leftovers = planted(kit, temp, things)
        standin = kit.write_standin(case / "standin", mode)
        options = BlenderOptions(blender_path=standin.path, save_blend=False, render=False, timeout_s=60.0)
        result = finish(mesh, case / "out", options)
        assert result.files == {} and standin.jobs() == []
        leftovers.check_nothing_removed()


@settings(max_examples=25, deadline=None, database=None, suppress_health_check=_QUIET)
@given(things=plantings, mesh=st.one_of(not_a_mesh, st.just("valid")), folder=st.one_of(not_a_folder, st.just("valid")),
       options=st.one_of(not_options, st.just("valid"), st.just("missing program")))
def test_property_F6_a_refused_call_removes_nothing(standins, kit, tmp_path, things, mesh, folder, options):
    if mesh == "valid" and folder == "valid" and options == "valid":
        return  # nothing wrong: a job run, covered above
    case = fresh(tmp_path)
    standin = standins("ok")
    with kit.private_temp(case / "temp") as temp, pytest.MonkeyPatch.context() as patch:
        patch.setenv(BLENDER_ENV_VAR, str(standin.path))
        leftovers = planted(kit, temp, things)
        if options == "valid":
            given_options = BlenderOptions(blender_path=standin.path, timeout_s=60.0)
        elif options == "missing program":
            given_options = BlenderOptions(blender_path=case / "nowhere" / "blender.exe")
        else:
            given_options = options
        with pytest.raises((BlenderInputError, BlenderNotFoundError)):
            finish(kit.tetra_mesh() if mesh == "valid" else mesh, case / "out" if folder == "valid" else folder, given_options)
        leftovers.check_nothing_removed()
    assert standin.jobs() == []
