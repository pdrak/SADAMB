import os
import os.path as path
import numpy as np
import csv
from functools import partial
from datasets import load_dataset
from transformers import pipeline
from transformers.pipelines.pt_utils import KeyDataset
from tqdm.rich import tqdm
from operator import itemgetter
from typing import List


def _get_n_sentences(text, n):

    sentences = text.split(".")
    # result = ".".join(sentences[:n])
    return sentences[:n]


def _dataset_map_func(
    items,
    dataset_image_path: str,
):
    """Run tokenization + image feature extraction"""
    image_paths = [
        path.join(dataset_image_path, color_filename)
        for color_filename in items["color_filename"]
    ]

    return dict(images=image_paths)


def _compute_scores(pred: List[str], target: List[str]):

    target_set = set(target)
    count = min((3, len(target), len(pred)))
    found = [0] * 5
    total = [0] * 5
    for index, p in zip(range(count), pred):
        found[index] += 1 if p in target_set else 0
    total[0] = 1
    if len(target) > 1:
        found[1] += found[0]
        total[1] = 2
    if len(target) > 2:
        found[2] += found[1]
        total[2] = 3

    found[3] = len(set(pred).intersection(target_set))
    total[3] = len(target)

    found[4] = found[3] / total[3]
    total[4] = 1

    return found, total


def action_eval(
    model_dir: str,
    test_dataset_image_path: str,
    test_dataset_csv_path: str,
    max_tokens: int,
    batch_size: int,
    out_scores_csv_path: str,
    map_batch_size: int = 100,
    n_sentences: int = 4,
):
    # Load training/val dataset metadata from csv
    dataset = load_dataset(
        "csv", data_files={"test": test_dataset_csv_path}, streaming=False
    )

    # filter datasets, remove elements with empty captions
    fdataset = dataset.filter(
        lambda item: item["caption"] and item["caption"].strip() != "."
    )

    image_filenames = fdataset.map(
        _dataset_map_func,
        fn_kwargs={"dataset_image_path": test_dataset_image_path},
        batched=True,
        batch_size=map_batch_size,
    )

    captions = fdataset["test"]["caption"]

    image_captioner = pipeline(
        "image-to-text",
        model=model_dir,
        max_new_tokens=max_tokens,
        device=0,
        batch_size=batch_size,
    )

    found = np.zeros(shape=(5))
    total = np.zeros_like(found)

    for index, item in enumerate(
        tqdm(
            image_captioner(KeyDataset(image_filenames["test"], "images")),
            total=len(image_filenames["test"]),
        ),
    ):
        text = "".join(map(itemgetter("generated_text"), item))
        text = _get_n_sentences(text, n=n_sentences)

        # scores
        f, t = _compute_scores(
            text,
            list(
                filter(lambda x: len(x) > 0, map(str.strip, captions[index].split(".")))
            ),
        )
        found += np.array(f)
        total += np.array(t)

    scores = found / total

    os.makedirs(path.dirname(out_scores_csv_path), exist_ok=True)
    with open(out_scores_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("c1", "c2", "c3", "cALLa", "cALLb"))
        writer.writerow(scores.tolist())
