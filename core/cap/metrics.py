from typing import List, Union, Tuple, Optional
from toolz import take
import numpy as np


def build_reference_prediction_corpus(preds: List[List[str]], refs: List[List[str]]):
    """
    preds: outter list size N: one set of captions for each image. Inner list, size K predicted captions for each image
    refs: outter list size N: one set of captions for each image. Inner list, size L reference captions for each image
    """
    reference_corpus = [r for r, p in zip(refs, preds) for x in p]
    prediction_corpus = [p for x in preds for p in x]  # list unrolling
    return prediction_corpus, reference_corpus


def get_n_sentences(
    text: str,
    n: Optional[int] = None,
    remove_empty: bool = True,
    ignore_last: bool = False,
):

    sentences = text.split(".")
    if ignore_last:
        sentences.pop()
    # speed optimizations for each case
    if n is not None:
        if remove_empty:
            return list(
                take(
                    n,
                    filter(lambda x: len(x) > 0, map(str.strip, sentences)),
                )
            )
        else:
            return list(take(n, map(str.strip, sentences)))
    else:
        if remove_empty:
            return list(filter(lambda x: len(x) > 0, map(str.strip, sentences)))
        else:
            return list(map(str.strip, sentences))


def _compute_scores(
    pred: List[str], target: List[str]
) -> Tuple[List[float], List[float]]:

    target_set = set(target)
    found = [0] * 5
    total = [0] * 5

    if len(pred) > 0:
        # compute ours-a
        for index, p in zip(range(3), pred):
            found[index] += 1 if p in target_set else 0  # part of nominator, for 1a
        total[0] = 1  # denominator for 1a
        if len(pred) > 1:
            found[1] += found[0]  # combine nominators for 2a
            total[1] = 2  # denominator for 2a
        if len(pred) > 2:
            found[2] += found[1]  # combine nominators for 3a
            total[2] = 3  # denominator for 3a

        # ours-max-a
        found[3] = len(set(pred).intersection(target_set))
        total[3] = len(pred)

        # ours-max-b
        found[4] = found[3] / total[3]
        total[4] = 1
    else:
        # special case. if no predictions for this image, only contribute to the denominator of ours-max-b
        total[4] = 1
    return found, total


def split_texts_to_sentences(
    texts: List[str], n_sentences: Optional[int] = None, ignore_last: bool = False
) -> List[List[str]]:
    sentences = [
        get_n_sentences(text, n=n_sentences, ignore_last=ignore_last) for text in texts
    ]
    return sentences


def captioning_metric_compute(
    predictions: Union[List[str], List[List[str]]],
    references: Union[List[str], List[List[str]]],
    n_sentences: int = None,
    eps: float = 1e-15,
):
    """
    predictions: List[str], list of full captions for each one of the N images (len(list) == N), i.e. the i-th element in the list corresponds to a caption for the i-th image
    references: List[str] list of full captions for each one of the N images (len(list) == N), i.e. the i-th element in the list corresponds to a caption for the i-th image

    alternatively,
    List[List[str]]: the i-th element of the outter list corresponds to the captions for the i-th image. The inner list contains each caption (sentence) as a separate string.
    n_sentences: number of predicted sentences to use for the computation of the metrics. None for all.
    """
    metrics = {}
    assert len(predictions) == len(references)
    if len(predictions) == 0:
        metrics.update({"ours-1a": 0.0, "ours-2a": 0.0, "ours-3a": 0.0, "ours-MAXa": 0.0, "ours-MAXb": 0.0})
        return metrics

    if isinstance(predictions[0], str):
        predictions = split_texts_to_sentences(predictions, n_sentences=n_sentences)
        references = split_texts_to_sentences(references)

    else:
        # filter all "."
        predictions = [[s.strip(".") for s in pred] for pred in predictions]
        references = [[s.strip(".") for s in ref] for ref in references]

    # score computation
    found = np.zeros(shape=(5))
    total = np.zeros_like(found)
    for pred, ref in zip(predictions, references):
        f, t = _compute_scores(pred, ref)
        found += np.array(f)
        total += np.array(t)

    scores = found / (total + eps)
    for metric_name, metric_value in zip(
        ("ours-1a", "ours-2a", "ours-3a", "ours-MAXa", "ours-MAXb"), scores.tolist()
    ):
        metrics[metric_name] = metric_value

    return metrics
