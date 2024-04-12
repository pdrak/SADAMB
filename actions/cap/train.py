import os.path as path
import evaluate
import nltk
import numpy as np
from math import ceil, floor
from transformers import (
    VisionEncoderDecoderModel,
    AutoTokenizer,
    AutoImageProcessor,
    AutoFeatureExtractor,
    AutoProcessor,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    default_data_collator,
    GenerationConfig,
)

from functools import partial
from datasets import Dataset, IterableDataset, load_dataset
from typing import Callable, Any, Optional, List
from PIL import Image
from core.cap.metrics import (
    captioning_metric_compute,
    split_texts_to_sentences,
    build_reference_prediction_corpus,
)


def _get_checkpoint_path(output_dir: str) -> str:
    return path.join(output_dir, "checkpoints")


def postprocess_text(preds, labels, split_new_line: bool = False):
    preds = [pred.strip() for pred in preds]
    labels = [label.strip() for label in labels]
    # rougeLSum expects newline after each sentence (verified by inspecting the code)
    if split_new_line:
        preds = ["\n".join(nltk.sent_tokenize(pred)) for pred in preds]
        labels = ["\n".join(nltk.sent_tokenize(label)) for label in labels]
    return preds, labels


def compute_metrics(eval_preds, tokenizer, rouge_metric, bleu_metric, meteor_metric):
    preds, labels = eval_preds
    decoded_token_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    # Replace -100 in the labels as we can't decode them.
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_token_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    # rouge expects newline after each sentence
    decoded_preds, decoded_labels = postprocess_text(
        decoded_token_preds, decoded_token_labels, split_new_line=True
    )
    result = rouge_metric.compute(
        predictions=decoded_preds, references=decoded_labels, use_stemmer=True
    )

    decoded_preds, decoded_labels = postprocess_text(
        decoded_token_preds, decoded_token_labels, split_new_line=False
    )
    for metric in (bleu_metric, meteor_metric):
        result.update(
            metric.compute(predictions=decoded_preds, references=decoded_labels)
        )

    # result = {k: round(v * 100, 4) for k, v in result.items()}
    prediction_lens = [
        np.count_nonzero(pred != tokenizer.pad_token_id) for pred in preds
    ]
    result["gen_len"] = np.mean(prediction_lens)
    return result


def _dataset_map_func(
    items,
    dataset_image_path: str,
    max_target_length: int,
    image_processor: Callable[[Any], Any],
    text_processor: Callable[[Any], Any],
):
    """Run tokenization + image feature extraction"""
    image_paths = [
        path.join(dataset_image_path, color_filename)
        for color_filename in items["color_filename"]
    ]
    images = [Image.open(image_path).convert("RGB") for image_path in image_paths]

    captions = items["caption"]
    new_items = {}

    new_items["labels"] = text_processor(
        captions, padding="max_length", max_length=max_target_length, truncation=True
    ).input_ids

    new_items["pixel_values"] = image_processor(
        images, return_tensors="np"
    ).pixel_values
    return new_items


def _prepare_nltk():
    try:
        nltk.data.find("tokenizers/punkt")
    except (LookupError, OSError):
        nltk.download("punkt", quiet=True)


def action_train(
    image_encoder_model: str,
    text_decoder_model: str,
    train_dataset_image_path: str,
    val_dataset_image_path: str,
    train_dataset_csv_path: str,
    val_dataset_csv_path: str,
    batch_size: int,
    train_epochs: int,
    output_dir: str,
    use_iterable_dataset: bool = True,
    num_shards: int = 1024,
    max_tokens: int = 500,
    map_batch_size: int = 256,
    save_epoch_interval: int = 1,
    eval_epoch_interval: int = 5,
    run_name: str = "default",
    logging_step_interval: int = 1,
    resume_from_checkpoint: Optional[str] = None,
):

    # download tokenizers from nltk if needed
    _prepare_nltk()

    # create vison / text model
    model = VisionEncoderDecoderModel.from_encoder_decoder_pretrained(
        image_encoder_model, text_decoder_model
    )

    # image processor
    image_processor = AutoImageProcessor.from_pretrained(image_encoder_model)
    # text tokenizer
    text_processor = AutoProcessor.from_pretrained(text_decoder_model)

    # GPT2 only has bos/eos tokens but not decoder_start/pad tokens

    # update the model config  // Not sure about these.
    # https://ankur3107.github.io/blogs/the-illustrated-image-captioning-using-transformers/
    text_processor.pad_token = text_processor.eos_token
    model.config.eos_token_id = text_processor.eos_token_id
    model.config.decoder_start_token_id = text_processor.bos_token_id
    model.config.pad_token_id = text_processor.pad_token_id

    # Load training/val dataset metadata from csv
    datasets = load_dataset(
        "csv",
        data_files={"train": train_dataset_csv_path, "val": val_dataset_csv_path},
        streaming=False,
    )

    # filter datasets, remove elements with empty captions
    filtered_datasets = datasets.filter(
        lambda item: item["caption"] and item["caption"].strip() != "."
    )

    # setup train dataset map
    use_map_batch_size = map_batch_size if not use_iterable_dataset else batch_size
    mf_train_dataset = filtered_datasets["train"].select(range(10))

    if use_iterable_dataset:
        mf_train_dataset = mf_train_dataset.to_iterable_dataset(num_shards=num_shards)

    mf_train_dataset = mf_train_dataset.map(
        _dataset_map_func,
        batched=True,
        batch_size=use_map_batch_size,
        fn_kwargs={
            "dataset_image_path": train_dataset_image_path,
            "max_target_length": max_tokens,
            "image_processor": image_processor,
            "text_processor": text_processor,
        },
    )

    # setup val dataset map

    mf_val_dataset = filtered_datasets["val"].select(range(10))
    if use_iterable_dataset:
        mf_val_dataset = mf_val_dataset.to_iterable_dataset(num_shards=num_shards)

    mf_val_dataset = mf_val_dataset.map(
        _dataset_map_func,
        batched=True,
        batch_size=use_map_batch_size,
        fn_kwargs={
            "dataset_image_path": val_dataset_image_path,
            "max_target_length": max_tokens,
            "image_processor": image_processor,
            "text_processor": text_processor,
        },
    )

    ## Training

    # steps_per_epoch = ceil(len(filtered_datasets["train"]) / batch_size)
    steps_per_epoch = ceil(len(mf_train_dataset) / batch_size)

    if use_iterable_dataset:
        max_steps = int(
            ceil(len(filtered_datasets["train"]) * train_epochs / batch_size)
        )
    else:
        max_steps = -1

    generation_config = GenerationConfig(max_new_tokens=max_tokens)
    generation_config.eos_token_id = text_processor.eos_token_id
    generation_config.decoder_start_token_id = text_processor.bos_token_id
    generation_config.pad_token_id = text_processor.pad_token_id

    train_args = Seq2SeqTrainingArguments(
        predict_with_generate=True,
        evaluation_strategy="steps",  # this is correct
        save_strategy="steps",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        output_dir=_get_checkpoint_path(output_dir),
        resume_from_checkpoint=resume_from_checkpoint,
        num_train_epochs=train_epochs,
        generation_config=generation_config,
        max_steps=max_steps,
        save_steps=save_epoch_interval * steps_per_epoch,
        eval_steps=eval_epoch_interval * steps_per_epoch,
        logging_steps=logging_step_interval,
        report_to=["mlflow"],
        run_name=run_name,
    )
    # evaluation metrics
    rouge_metric = evaluate.load("rouge")
    bleu_metric = evaluate.load("bleu")
    meteor_metric = evaluate.load("meteor")

    # instantiate trainer
    trainer = Seq2SeqTrainer(
        model=model,
        tokenizer=image_processor,
        args=train_args,
        compute_metrics=partial(
            compute_metrics,
            tokenizer=text_processor,
            rouge_metric=rouge_metric,
            bleu_metric=bleu_metric,
            meteor_metric=meteor_metric,
        ),
        train_dataset=mf_train_dataset,
        eval_dataset=mf_val_dataset,
        data_collator=default_data_collator,
    )

    trainer.train()
    trainer.save_model(output_dir)
    text_processor.save_pretrained(output_dir)


# if __name__ == "__main__":
#     action_train(
#         image_encoder_model="Centaur31/vit-base",
#         text_decoder_model="gpt2",
#         train_dataset_image_path=r"D:\dataset\coco-lxmert\train2014",
#         val_dataset_image_path=r"D:\dataset\coco-lxmert\val2014",
#         train_dataset_csv_path=r"D:\dataset\coco-lxmert\train2014.csv",
#         val_dataset_csv_path=r"D:\dataset\coco-lxmert\val2014.csv",
#         map_batch_size=1000,
#         batch_size=16,
#         num_shards=1,
#         train_epochs=1,
#         output_dir="./.output/vit-gpt2",
#         resume_from_checkpoint=None,
#     )
