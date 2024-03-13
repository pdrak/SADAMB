import os.path as path
from typing import Optional
from ..common.dataapi import (
    get_voxcoco_image_folderpath,
    get_voxcoco_depth_folderpath,
    get_voxcoco_mosaic_tag,
)
from core.cap3d.mosaic import main as mosaic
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
        get_voxcoco_image_folderpath(
            dataset_root=dataset_root, split=split, tag=in_tag
        ),
        "*.jpg",
    )
    args.depth_folder = get_voxcoco_depth_folderpath(
        dataset_root=dataset_root, split=split, tag=in_tag
    )

    if out_tag is None:
        out_tag = get_voxcoco_mosaic_tag(
            depth_planes=depth_planes,
            dense=dense_mosaics,
            equal=equally_populated_depth_planes,
        )

    args.out_folder = get_voxcoco_image_folderpath(
        dataset_root=dataset_root, split=split, tag=out_tag
    )

    args.save_tiles = save_tiles
    args.zoedepth_version = zoedepth_version
    args.depth_planes = depth_planes
    args.equally_populated_depth_planes = equally_populated_depth_planes
    args.dense_mosaics = dense_mosaics
    args.resize = resize
    args.torch_device = torch_device
    mosaic(args)
