import os
import csv
import re
from glob import glob
from operator import itemgetter
from typing import Optional
from actions.common.utils import check_outputpath, first
from tqdm.rich import tqdm


def remove_numbers(text_descriptions):
    clean_text_descriptions = []
    for line in text_descriptions:
        clean_text_descriptions.append(
            (re.sub(r"\d+", "", line)).strip()
        )  # Remove digits and leading/trailing spaces
    combined_text = ". ".join(clean_text_descriptions) + "."  # Add a period at the end
    return combined_text


def limit_words(text, word_limit=200):
    words = text.split()
    if len(words) > word_limit:
        return " ".join(words[:word_limit]) + "..."  # Add ellipsis if text is truncated
    return text


def action_dataset_preproc(
    descriptions_glob: str,
    out_csv_filepath: str,
    color_glob: Optional[str] = None,
    depth_glob: Optional[str] = None,
    caption_word_limit: int = 200,
):
    check_outputpath(out_csv_filepath)
    desc_filenames = glob(descriptions_glob)
    color_filenames = None
    depth_filenames = None
    if color_glob is not None:
        color_filenames = glob(color_glob)
        assert len(color_filenames) == len(desc_filenames)
    if depth_glob is not None:
        depth_filenames = glob(depth_glob)
        assert len(depth_filenames) == len(desc_filenames)

    metadata = []

    # Load text descriptions from each text file and match them with the images

    for image_id, desc_fn in enumerate(tqdm(desc_filenames)):
        desc_filename = os.path.basename(desc_fn)
        with open(desc_fn, "r") as file:
            captions = file.read().splitlines()

        captions = remove_numbers(captions)
        captions = limit_words(captions, word_limit=caption_word_limit)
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

    fieldnames = ["image_id", "caption", "desc_filename"]
    if color_filenames is not None:
        fieldnames = ["image_name"] + fieldnames
        fieldnames += ["color_filename"]
    if depth_filenames is not None:
        fieldnames += ["depth_filename"]
    os.makedirs(os.path.dirname(out_csv_filepath), exist_ok=True)
    with open(out_csv_filepath, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metadata)
