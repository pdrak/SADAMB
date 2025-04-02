import os.path as path
import evaluate
import numpy as np
from math import ceil, floor
from transformers import DeiTConfig, DeiTModel
from transformers import (
    VisionEncoderDecoderModel,
    AutoImageProcessor,
    AutoProcessor,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    default_data_collator,
    ViTConfig,
    ViTModel,
    DeiTConfig,
    DeiTModel,
    DeiTForImageClassificationWithTeacher,
    DPTForDepthEstimation,
    DPTModel, 
    DPTConfig, 
    DPTImageProcessor,
    GPT2Config,
    GPT2LMHeadModel,
    BertConfig, 
    BertLMHeadModel,
    GenerationConfig,
)

from functools import partial
from datasets import Dataset, IterableDataset, load_dataset
from typing import Callable, Any, Optional, List, Dict, Union
from PIL import Image
from core.cap.metrics import (
    captioning_metric_compute,
    split_texts_to_sentences,
    build_reference_prediction_corpus,
)


def _get_checkpoint_path(output_dir: str) -> str:
    return path.join(output_dir, "checkpoints")


def compute_metrics(
    eval_preds,
    tokenizer,
    standard_metrics: Optional[List[evaluate.EvaluationModule]] = None,
    custom_metric: Optional[
        Callable[[List[List[str]], List[List[str]]], Dict[str, Any]]
    ] = None,
):
    preds, labels = eval_preds
    # Replace -100 in the labels as we can't decode them.
    preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
    decoded_token_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
    # Replace -100 in the labels as we can't decode them.
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_token_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    pred_sentences = split_texts_to_sentences(decoded_token_preds, ignore_last=True)
    ref_sentences = split_texts_to_sentences(decoded_token_labels)

    preds, refs = build_reference_prediction_corpus(pred_sentences, ref_sentences)
    result = {}
    if standard_metrics is not None:
        for metric in standard_metrics:
            # We may encounter a crash if we provide a list of empty predictions
            if all(map(lambda x: len(x) == 0, pred_sentences)):
                metric_name = metric.info.module_name
                result[metric_name] = 0.0
            else:
                result.update(metric.compute(predictions=preds, references=refs))
    if custom_metric is not None:
        result.update(custom_metric(pred_sentences, ref_sentences))

    result = {
        k: round(v * 100, 4)
        for k, v in result.items()
        if k
        in (
            "bleu",
            "rouge1",
            "rouge2",
            "rougeL",
            "rougeLsum",
            "meteor",
            "ours-1a",
            "ours-2a",
            "ours-3a",
            "ours-MAXa",
            "ours-MAXb",
        )
    }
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


def _get_evaluation_metrics(eval_metrics: Optional[Union[List[str], str]]):
    # evaluation metrics
    standard_metrics = []
    custom_metric = None
    all_ = eval_metrics == "all"
    if eval_metrics is not None:
        if "bleu" in eval_metrics or all_:
            bleu_metric = evaluate.load("bleu")
            standard_metrics.append(bleu_metric)
        if "rouge" in eval_metrics or all_:
            rouge_metric = evaluate.load("rouge")
            standard_metrics.append(rouge_metric)
        if "meteor" in eval_metrics or all_:
            meteor_metric = evaluate.load("meteor")
            standard_metrics.append(meteor_metric)
        if "ours" in eval_metrics or all_:
            custom_metric = captioning_metric_compute

    if len(standard_metrics) == 0:
        standard_metrics = None

    return standard_metrics, custom_metric


def action_train(
    train_dataset_image_path: str,
    val_dataset_image_path: str,
    train_dataset_csv_path: str,
    val_dataset_csv_path: str,
    batch_size: int,
    train_epochs: int,
    output_dir: str,
    encoder_model_name: str,
    decoder_model_name: str,
    processor_model_name: str,
    image_size: int = 224,
    image_patch_size: int = 16,
    eval_metrics: Optional[Union[str, List[str]]] = None,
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

    if "deit" in encoder_model_name.lower():
        enc_conf = DeiTConfig.from_pretrained(encoder_model_name)
        enc_conf.image_size = image_size
        enc_conf.patch_size = image_patch_size
        #image_encoder_model = DeiTModel(enc_conf)
        image_encoder_model = DeiTModel.from_pretrained("facebook/deit-base-distilled-patch16-224")
    elif "vit" in encoder_model_name.lower():
        enc_conf = ViTConfig.from_pretrained(encoder_model_name)
        enc_conf.image_size = image_size
        enc_conf.patch_size = image_patch_size
        #image_encoder_model = ViTModel(enc_conf)
        image_encoder_model = VisionEncoderDecoderModel.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
    elif "dpt" in encoder_model_name.lower():
        enc_conf = DPTConfig.from_pretrained(encoder_model_name)
        #image_encoder_model = DPTModel(enc_conf)
        #image_encoder_model = DPTForDepthEstimation.from_pretrained("Intel/dpt-large")
        image_encoder_model = DPTModel.from_pretrained("Intel/dpt-large")

    else:
        raise ValueError(f"Unsupported encoder model: {encoder_model_name}")

    # Dynamically configure the text decoder
    if "gpt2" in decoder_model_name.lower():
        text_processor = AutoProcessor.from_pretrained(decoder_model_name)
        text_processor.pad_token = text_processor.eos_token

        dec_conf = GPT2Config.from_pretrained(decoder_model_name)
        dec_conf.add_cross_attention = True
        dec_conf.eos_token_id = text_processor.eos_token_id
        dec_conf.decoder_start_token_id = text_processor.bos_token_id
        dec_conf.pad_token_id = text_processor.pad_token_id
        text_decoder_model = GPT2LMHeadModel(dec_conf)

    elif "bert" in decoder_model_name.lower():
        text_processor = AutoProcessor.from_pretrained(decoder_model_name)
        text_processor.pad_token = "[PAD]"  # Assign appropriate tokens for BERT
        text_processor.eos_token = "[EOS]"
        text_processor.bos_token = "[CLS]"

        dec_conf = BertConfig.from_pretrained(decoder_model_name)
        dec_conf.add_cross_attention = True
        dec_conf.is_decoder = True
        dec_conf.eos_token_id = text_processor.eos_token_id
        dec_conf.decoder_start_token_id = text_processor.bos_token_id
        dec_conf.pad_token_id = text_processor.pad_token_id
        text_decoder_model = BertLMHeadModel(dec_conf)

    model = VisionEncoderDecoderModel(
        encoder=image_encoder_model,
        decoder=text_decoder_model,
    )
    #model = image_encoder_model
    # Initialize the image processor
    image_processor = AutoImageProcessor.from_pretrained(
        processor_model_name, size={"width": image_size, "height": image_size}
    )

    # Training and evaluation logic
    print(f"Training with encoder: {encoder_model_name}, decoder: {decoder_model_name}")
    print(f"image encoder model: {image_encoder_model}")
    print(f"Run name: {run_name}, Batch size: {batch_size}, Epochs: {train_epochs}")
    print(f"Train dataset: {train_dataset_image_path}, Val dataset: {val_dataset_image_path}")

    # Save the initialized model and processors for reproducibility
    model.save_pretrained(output_dir)
    text_processor.save_pretrained(output_dir)
    image_processor.save_pretrained(output_dir)
    # GPT2 only has bos/eos tokens but not decoder_start/pad tokens
    # update the model config  // Not sure about these.
    # https://ankur3107.github.io/blogs/the-illustrated-image-captioning-using-transformers/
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
    mf_train_dataset = filtered_datasets["train"]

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

    mf_val_dataset = filtered_datasets["val"]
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

    ## get requested evaluation metrics

    standard_metrics, custom_metric = _get_evaluation_metrics(eval_metrics)

    ## Training

    steps_per_epoch = ceil(len(filtered_datasets["train"]) / batch_size)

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
        save_safetensors=False,
        #learning_rate=5e-5,
    )

    # instantiate trainer
    trainer = Seq2SeqTrainer(
        model=model,
        tokenizer=image_processor,
        args=train_args,
        compute_metrics=partial(
            compute_metrics,
            tokenizer=text_processor,
            standard_metrics=standard_metrics,
            custom_metric=custom_metric,
        ),
        train_dataset=mf_train_dataset,
        eval_dataset=mf_val_dataset,
        data_collator=default_data_collator,
    )

    trainer.train(resume_from_checkpoint=train_args.resume_from_checkpoint)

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
