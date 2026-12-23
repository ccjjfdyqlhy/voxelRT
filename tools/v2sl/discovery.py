# Finding the game, its saves and its build output.
#
# The package has to work in three situations:
#
#   * run from the repository       (python3 -m v2sl)
#   * installed in editable mode    (pip install -e .)
#   * installed as a wheel           (pip install v2sl)
#
# In the last case the package no longer lives inside the repository, so the
# game is found by walking up from the working directory (and from the
# package itself) looking for the game's marker files.

import os

# A directory is the game root when it holds these.
GAME_MARKERS = ("CMakeLists.txt", os.path.join("src", "savegame.cpp"))


def _is_game_root(path):
    if not path or not os.path.isdir(path):
        return False
    return all(os.path.exists(os.path.join(path, m)) for m in GAME_MARKERS)


def _walk_up(start):
    path = os.path.abspath(start)
    while True:
        yield path
        parent = os.path.dirname(path)
        if parent == path:
            return
        path = parent


def game_roots():
    # -> every directory that looks like a voxelRT2 checkout, nearest first
    seen = []
    starts = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
    for start in starts:
        for candidate in _walk_up(start):
            if candidate in seen:
                continue
            if _is_game_root(candidate):
                seen.append(candidate)
    return seen


def primary_game_root():
    roots = game_roots()
    return roots[0] if roots else None


def _has_scenes(path):
    # A saves directory with at least one scene in it
    try:
        for name in os.listdir(path):
            if name.startswith("."):
                continue
            if os.path.isfile(os.path.join(path, name, "meta.bin")):
                return True
    except OSError:
        pass
    return False


def saves_roots():
    # -> every directory that holds scene directories, nearest first.
    #    Directories that actually contain a scene come first, so an empty
    #    leftover "saves" folder never wins over the real one.
    candidates = []
    for root in [None] + game_roots():
        if root is None:
            bases = [os.getcwd()]
        else:
            bases = [root]
        for base in bases:
            for candidate in (os.path.join(base, "saves"),
                              os.path.join(base, "build", "saves")):
                candidate = os.path.abspath(candidate)
                if candidate in candidates:
                    continue
                if os.path.isdir(candidate):
                    candidates.append(candidate)
    with_scenes = [p for p in candidates if _has_scenes(p)]
    without = [p for p in candidates if p not in with_scenes]
    return with_scenes + without


def build_dirs():
    # -> every build output directory, nearest first
    out = []
    for root in game_roots():
        for candidate in (os.path.join(root, "build"),
                          os.path.join(root, "build", "Release")):
            candidate = os.path.abspath(candidate)
            if candidate not in out and os.path.isdir(candidate):
                out.append(candidate)
    cwd_build = os.path.abspath(os.path.join(os.getcwd(), "build"))
    if os.path.isdir(cwd_build) and cwd_build not in out:
        out.insert(0, cwd_build)
    return out


def find_saves_root(explicit=None):
    # -> the saves directory to work in
    if explicit:
        return os.path.abspath(explicit)
    env = os.environ.get("VOXELSAVE_SAVES")
    if env and os.path.isdir(env):
        return os.path.abspath(env)
    for path in saves_roots():
        return path
    # nothing found: fall back to the conventional location so the error
    # message names a sensible path
    root = primary_game_root()
    if root:
        return os.path.join(root, "build", "saves")
    return os.path.abspath(os.path.join(os.getcwd(), "saves"))


def find_materials_path(explicit=None):
    # -> materials.cfg path (the game reads it relative to its cwd). Prefer
    # an explicit path, then $VOXELRT_MATERIALS, then ./materials.cfg, then
    # the checkout root's materials.cfg. If none exists return the checkout
    # root path so a define_material call creates it where the game looks.
    if explicit:
        return os.path.abspath(explicit)
    env = os.environ.get("VOXELRT_MATERIALS")
    if env:
        return os.path.abspath(env)
    here = os.path.abspath(os.path.join(os.getcwd(), "materials.cfg"))
    if os.path.isfile(here):
        return here
    for root in game_roots():
        candidate = os.path.join(root, "materials.cfg")
        if os.path.isfile(candidate):
            return candidate
    root = primary_game_root()
    if root:
        return os.path.join(root, "materials.cfg")
    return here


def find_build_dir(explicit=None):
    if explicit:
        return os.path.abspath(explicit)
    env = os.environ.get("VOXELSAVE_BUILD")
    if env and os.path.isdir(env):
        return os.path.abspath(env)
    for path in build_dirs():
        return path
    root = primary_game_root()
    if root:
        return os.path.join(root, "build")
    return os.path.abspath(os.path.join(os.getcwd(), "build"))
