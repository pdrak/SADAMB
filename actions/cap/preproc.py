import os
import csv
import re
from glob import glob
from operator import itemgetter
from typing import Optional, List
from actions.common.utils import check_outputpath, first
from tqdm.rich import tqdm

def check_input_filepaths(desc_filenames: List[str], color_filenames: Optional[List[str]], depth_filenames: Optional[List[str]], tag: str = "_caps.txt"):
    
    for i,desc_fn in enumerate(desc_filenames):
        key = os.path.basename(desc_fn.replace(tag,""))
        if color_filenames is not None:
            color_fn = os.path.basename(color_filenames[i])
            assert color_fn.startswith(key)
        if depth_filenames is not None:
            depth_fn = os.path.basename(depth_filenames[i])
            assert depth_fn.startswith(key)


def action_dataset_preproc(
    descriptions_glob: str,
    out_csv_filepath: str,
    color_glob: Optional[str] = None,
    depth_glob: Optional[str] = None,
):
    check_outputpath(out_csv_filepath)
    desc_filenames = sorted(glob(descriptions_glob))
    color_filenames = None
    depth_filenames = None
    
    if color_glob is not None:
        color_filenames = sorted(glob(color_glob))
        assert len(color_filenames) == len(desc_filenames)
    if depth_glob is not None:
        depth_filenames = sorted(glob(depth_glob))
        assert len(depth_filenames) == len(desc_filenames)

    check_input_filepaths(desc_filenames=desc_filenames, color_filenames=color_filenames, depth_filenames=depth_filenames)

    metadata = []

    # Load text descriptions from each text file and match them with the images

    for image_id, desc_fn in enumerate(tqdm(sorted(desc_filenames))):
        desc_filename = os.path.basename(desc_fn)
        with open(desc_fn, "r") as file:
            captions = file.read()

        metapoint = {
            "image_id": image_id,
            "caption": captions,
            "desc_filename": desc_filename,
        }
        if color_filenames is not None:
            image_name = first(
                os.path.splitext(os.path.basename(color_filenames[image_id]))
            )
            metapoint["image_name"] = image_name
            color_filename = os.path.basename(color_filenames[image_id])
            metapoint["color_filename"] = color_filename
        if (depth_filenames is not None) and (color_filenames is not None):
            depth_filename = os.path.basename(color_filenames[image_id])
            metapoint["depth_filename"] = depth_filename
        metadata.append(metapoint)

    fieldnames = ["image_id", "desc_filename"]
    if color_filenames is not None:
        fieldnames = ["image_name"] + fieldnames
        fieldnames += ["color_filename"]
    if depth_filenames is not None:
        fieldnames += ["depth_filename"]
    fieldnames += ["caption"]

    os.makedirs(os.path.dirname(out_csv_filepath), exist_ok=True)
    with open(out_csv_filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metadata)
