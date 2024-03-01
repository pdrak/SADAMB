import os.path as path
from typing import Optional
from dataclasses import dataclass

# def get_voxcoco_image_folderpath(
#     dataset_root: str,
#     split: str,
#     tag: str,
# ):
#     return path.join(dataset_root, split, tag, "img")


# def get_voxcoco_depth_folderpath(dataset_root: str, split: str, tag: str):
#     return path.join(dataset_root, split, tag, "d")


# def get_voxcoco_captions_folderpath(dataset_root: str, split: str, tag: str):
#     return path.join(dataset_root, split, tag, "cap")


# def get_voxcoco_mosaic_tag(depth_planes: int, dense: bool, equal: bool):
#     t1 = "dense" if dense else "sparse"
#     t2 = "_equal" if equal else ""
#     return f"{depth_planes}_mosaic_{t1}{t2}"


# def get_cocolxmert_image_folderpath(dataset_root: str, split: str, year: int = 2014):
#     return path.join(dataset_root, f"{split}{year}")


# def get_cocolxmert_desc_folderpath(dataset_root: str, split: str, year: int = 2014):
#     return path.join(dataset_root, f"{split}{year}_desc")


# def get_cocolxmert_quest_folderpath(dataset_root: str, split: str, year: int = 2014):
#     return path.join(dataset_root, f"{split}{year}_quest")


@dataclass
class Project:

    color_images_path: Optional[str] = None
    depth_images_path: Optional[str] = None
    caption_path: Optional[str] = None
    questions_path: Optional[str] = None
