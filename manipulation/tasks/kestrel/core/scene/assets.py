from pathlib import Path

"""Pinned scene assets shipped with the repository, independent of network and cwd."""


ASSET_DIRECTORY = Path(__file__).resolve().parents[5] / "assets"


DEX_CUBE_USD = ASSET_DIRECTORY / "objects/dex_cube/dex_cube_instanceable.usd"


GROUND_PLANE_USD = ASSET_DIRECTORY / "scenes/grid/default_environment.usd"


OAK_MATERIAL_MDL = ASSET_DIRECTORY / "scenes/oak/Oak.mdl"

