# v2sl (V2SL, Save Library) - agent-facing access to the voxelRT2 save files.
#
# Read a scene, inspect the voxels, and edit them without starting the game.
# The edits are appended to the game's own journal, so the game picks them
# up on the next load exactly as if the player had made them.

from . import constants
from .scene import (Scene, list_scenes, last_scene, EditRefused,
                    game_process_running, floor_div, chunk_of_large, chunk_of_small)
from . import codec

__all__ = ["constants", "codec", "Scene", "list_scenes", "last_scene",
           "EditRefused", "game_process_running", "floor_div",
           "chunk_of_large", "chunk_of_small"]
__version__ = "1.0.0"
