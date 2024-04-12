# ViT3D

- [ ] Trim the last sentence of model's predicted caption if not ending in '.'
- [ ] Fix bleu/meteor/rouge scores to take into account translation like context. That is: The reference corpus should be a list of valid captions of the image, and the translation corpus should be one of the model's predicted images.
- [ ] Fix bleu score empty prediction list (crashes)
- [ ] Integrate custom evaluation metric to the cap training script
- [ ] Add bleu/meteor scores to the cap eval script
- [ ] Add flags in train/eval scripts to choose which metrics you need to compute
- [ ] Consider generating a single caption per image in a generative fashion (subsequent calls to the prediction routine should give different valid captions). See: https://huggingface.co/docs/transformers/main/en/generation_strategies