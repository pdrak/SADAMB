import os.path as path
from typing import Optional
from core.cap3d.mosaic import main as mosaic
from easydict import EasyDict


def action_mosaic(
    images_glob: str,
    depth_folder: str,
    out_folder: str,
    save_tiles: bool = False,
    zoedepth_version: str = "ZoeD_NK",
    depth_planes: int = 4,
    equally_populated_depth_planes: bool = False,
    dense_mosaics: bool = True,
    same_tiles: bool = False,
    resize: int = 224,
    torch_device: Optional[str] = None,
):

    args = EasyDict()

    args.images_glob = images_glob
    args.depth_folder = depth_folder
    args.out_folder = out_folder
    args.save_tiles = save_tiles
    args.zoedepth_version = zoedepth_version
    args.depth_planes = depth_planes
    args.equally_populated_depth_planes = equally_populated_depth_planes
    args.dense_mosaics = dense_mosaics
    args.same_tiles = same_tiles
    args.resize = resize
    args.torch_device = torch_device
    mosaic(args)
