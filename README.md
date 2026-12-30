# Text-to-Image Generation with CLIP and a GAN

A PyTorch notebook that generates 64 × 64 RGB images from text prompts. A pretrained CLIP model turns the prompt into an embedding, and a GAN generator turns that embedding plus random noise into an image. The GAN is trained on images from the COCO 2014 dataset.

This is a compact learning project. It shows how the parts of a text-conditioned image pipeline fit together, and it is not meant to produce photorealistic images.

## Objectives

- Build a text-conditioned image generation pipeline from end to end.
- Use CLIP text embeddings to condition a GAN generator.
- Load, preprocess and batch a large image and caption dataset efficiently with PyTorch.
- Work with datasets and authentication on Hugging Face.

## How it works

```mermaid
flowchart LR
    P[Text prompt] --> C[CLIP ViT-B/32<br/>text encoder, frozen]
    C --> E[Text embedding<br/>512]
    Z[Random noise<br/>100] --> G[Generator]
    E --> G
    G --> F[Generated image<br/>3 × 64 × 64]
    F --> D[Discriminator]
    R[COCO image<br/>3 × 64 × 64] --> D
    D --> S[Real or fake]
```

| Part | Structure | Parameters |
|---|---|---|
| Text encoder | CLIP ViT-B/32, pretrained and not trained further | – |
| Generator | Linear (612 → 256), ReLU, Linear (256 → 12,288), Tanh | 3,314,944 |
| Discriminator | Linear (12,288 → 256), LeakyReLU (0.2), Linear (256 → 1), Sigmoid | 3,146,241 |

### Training settings

| Setting | Value |
|---|---|
| Dataset | `HuggingFaceM4/COCO`, configuration `2014`, `train` split |
| Image size | 64 × 64 |
| Batch size | 32 |
| Epochs | 5 |
| Optimizer | Adam, learning rate 0.0002, for both networks |
| Loss | Binary cross-entropy |

## Repository contents

| File | Description |
|---|---|
| `Text_to_Image_Generation.ipynb` | The full pipeline: setup, data loading, models, training and image generation |
| `requirements.txt` | Pinned package versions, including CLIP |

## Installation

The notebook was written on Kaggle with Python 3.10 and a Tesla T4 GPU. It falls back to the CPU when no GPU is found, but training is then much slower.

```bash
git clone https://github.com/Hemalatha00017/Text_to_image.git
cd Text_to_image

python3.10 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install notebook
```

## Usage

1. Start Jupyter with `jupyter notebook Text_to_Image_Generation.ipynb`, or upload the notebook to Kaggle and turn on the GPU and internet access. The first cell installs the same package versions as `requirements.txt`, so you can skip it in the local environment above.
2. In the second cell, set `HUGGINGFACE_TOKEN` to your own [Hugging Face token](https://huggingface.co/settings/tokens). Do not commit the token.
3. Run the cells in order. The first run downloads the CLIP weights and the COCO 2014 images, which take many gigabytes.

For a quick trial, change the `load_dataset` call in the third cell to use `split="train[:1%]"`. The full COCO archives are still downloaded.

### Generating an image

After training, change the prompt in the last cell and run it again:

```python
prompt = ["a beautiful landscape"]
```

The image is shown in the notebook and saved as `output.png`.

## Challenges and solutions

| Challenge | Solution |
|---|---|
| Type errors when batching images | A custom `collate_fn` converts each image to a tensor, skips invalid ones and tokenizes the captions |
| Feeding CLIP embeddings to the generator | The 512-value text embedding is joined with the 100-value noise vector to form a single 612-value input |

## Limitations

- **Weak link between text and image.** The discriminator sees only images, not captions, so nothing in the loss rewards an image for matching its prompt.
- **Captions are not used in training.** They are loaded and tokenized, but the generator is trained on four fixed prompts ("a cat", "a dog", "a bird", "a car"), and the discriminator step uses random vectors in place of text embeddings.
- **Simple networks.** Both networks are fully connected, which limits image detail.
- **No saved results.** The repository has no trained weights, sample images or evaluation scores.

## Possible improvements

- Train on the real COCO caption embeddings, and give them to the discriminator as well.
- Use convolutional networks, such as a DCGAN design.
- Save model checkpoints and sample images during training.
- Measure image quality with FID and prompt match with CLIP score.

## References

- [CLIP: Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) and the [CLIP code](https://github.com/openai/CLIP)
- [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661)
- [Microsoft COCO: Common Objects in Context](https://arxiv.org/abs/1405.0312) and the [dataset on Hugging Face](https://huggingface.co/datasets/HuggingFaceM4/COCO)
