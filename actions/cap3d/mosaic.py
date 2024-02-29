import os.path as path
from typing import Optional
from .dataapi import get_voxcoco_image_folderpath, get_voxcoco_depth_folderpath
from core.cap3d.image_to_depth_mosaic import main as mosaic
from easydict import EasyDict


def action_mosaic(
    dataset_root: str,
    split: str,
    in_tag: str,
    out_tag: Optional[str] = None,
    save_tiles: bool = False,
    zoedepth_version: str = "ZoeD_NK",
    depth_planes: int = 4,
    equally_populated_depth_planes: bool = False,
    dense_mosaics: bool = True,
    resize: int = 224,
    torch_device: str = None,
):

    args = EasyDict()

    args.images_glob = path.join(
        get_voxcoco_image_folderpath(dataset_root=dataset_root, split=split, tag=tag),
        "*.jpg",
    )
    args.depth_folder = get_voxcoco_depth_folderpath(
        dataset_root=dataset_root, split=split, tag=tag
    )
    # args.out_folder =
