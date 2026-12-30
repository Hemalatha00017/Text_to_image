# Text-to-Image Generation with CLIP and a GAN

A PyTorch notebook that generates 64 × 64 RGB images from text prompts. A pretrained CLIP model turns the prompt into an embedding, and a GAN generator turns that embedding plus random noise into an image. The GAN is trained on images from the COCO 2014 dataset.

This is a compact learning project. It shows how the parts of a text-conditioned image pipeline fit together, and it is not meant to produce photorealistic images.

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
| `NULLCLASS_tti_generation.ipynb` | The full pipeline: setup, data loading, models, training and image generation |
| `Report.docx` | Project report: background, objectives, challenges and outcomes |
| `requirements.txt` | Pinned package versions (see the note under [Installation](#installation)) |

## Installation

The notebook was written on Kaggle with Python 3.10 and a Tesla T4 GPU. It falls back to the CPU when no GPU is found, but training is then much slower.

```bash
git clone https://github.com/Hemalatha00017/Text_to_image.git
cd Text_to_image

python3.10 -m venv .venv
source .venv/bin/activate

pip install torch==2.1.0 torchvision==0.16.0 datasets==2.14.5 huggingface_hub==0.19.4 \
    numpy==1.26.0 pandas==2.1.1 matplotlib==3.8.0 Pillow==10.0.1 "pyarrow<15" \
    git+https://github.com/openai/CLIP.git
pip install notebook
```

> **Note:** `pip install -r requirements.txt` currently fails, because `transformers==4.35.0` and `huggingface_hub==0.19.4` need conflicting versions. The command above leaves out `transformers`, which the notebook does not use, and adds CLIP and a compatible `pyarrow`.

## Usage

1. Start Jupyter with `jupyter notebook NULLCLASS_tti_generation.ipynb`, or upload the notebook to Kaggle and turn on the GPU and internet access. In the local environment above, skip the first cell, because it reinstalls packages without the pinned versions.
2. In the second cell, set `HUGGINGFACE_TOKEN` to your own [Hugging Face token](https://huggingface.co/settings/tokens). Do not commit the token.
3. Make the two changes below, which the notebook needs in order to run from start to finish.
4. Run the cells in order. The first run downloads the CLIP weights and the COCO 2014 images, which take many gigabytes.

### Changes needed before running

**Define `transform_dataset`.** The fourth cell calls this function, but the notebook does not define it. Add this above that call:

```python
image_transform = transforms.Compose([
    transforms.Resize(64),
    transforms.CenterCrop(64),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * 3, [0.5] * 3),
])

def transform_dataset(example):
    return {
        "image": image_transform(example["image"].convert("RGB")),
        "captions": [example["sentences"]["raw"]],
    }
```

**Drop the last incomplete batch.** The training loop builds its prompts in groups of four, so it stops with a size error if the last batch is not a multiple of four:

```python
dataloader = DataLoader(dataset, batch_size=32, shuffle=True, drop_last=True, collate_fn=collate_fn)
```

For a quick trial, load a small part of the data with `split="train[:1%]"`. The full COCO archives are still downloaded.

### Generating an image

After training, change the prompt in the last cell and run it again:

```python
prompt = ["a beautiful landscape"]
```

On Kaggle or a remote server, replace `generated_image.show()` with `display(generated_image)` or `generated_image.save("output.png")`.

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
