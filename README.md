# SPS Generative AI API

This FastAPI project contains the course text-generation, word-embedding, and
CIFAR-10 image-classification endpoints, and an MNIST GAN image generator.

## Assignment 3 GAN architecture

The generator maps a 100-value noise vector through a fully connected layer,
reshapes it to `128 x 7 x 7`, and upsamples twice to produce a grayscale
`28 x 28` image. The discriminator applies the required two convolutional
blocks and returns a single real/fake probability.

Train the GAN on MNIST and save its generator checkpoint and preview image:

```bash
uv run python -m app.train_gan --epochs 10
```

After training, start the API and request a PNG containing generated digits:

```bash
curl -X POST "http://127.0.0.1:8000/generate-images?num_samples=10" \
  --output generated-digits.png
```

## CNN architecture

The Assignment 2 classifier accepts 64x64 RGB images and uses the required
architecture:

1. 3x3 convolution with 16 filters, stride 1, padding 1
2. ReLU and 2x2 max pooling
3. 3x3 convolution with 32 filters, stride 1, padding 1
4. ReLU and 2x2 max pooling
5. Flatten, a 100-unit fully connected layer, ReLU, and a 10-unit output layer

## Train the classifier

```bash
uv run python -m app.train_cnn
```

The command downloads CIFAR-10, resizes its images to 64x64, trains for 10
epochs, evaluates the model, and saves `models/cnn_cifar10.pth`.

## Run the API

```bash
uv run fastapi dev app/main.py
```

Open `http://127.0.0.1:8000/docs`. Use `POST /classify-image` to classify an
uploaded image or `POST /generate-images` to generate MNIST-style digits.

Example:

```bash
curl -X POST http://127.0.0.1:8000/classify-image \
  -F "image=@example.png"
```

## Docker

```bash
docker build -t sps-genai .
docker run --rm -p 8000:80 sps-genai
```

## Assignment 4 image generation

Train both models on the CIFAR-10 training split. The script saves
`models/diffusion_cifar10.pth` and `models/ebm_cifar10.pth`. It uses
Apple MPS or CUDA when available and otherwise uses CPU. The included
checkpoints were trained on all 50,000 training images with seed 42 and batch
size 128. Diffusion ran for 5 epochs. The EBM ran for 4 epochs with 8 Langevin
steps per training batch. These checkpoints provide a baseline for testing
the API.

```bash
uv run python -m app.train_advanced_images diffusion
uv run python -m app.train_advanced_images ebm
```

The diffusion U-Net learns to predict the noise added at a randomly sampled
timestep. The EBM learns to assign lower energy to real images than to
generated negatives. Its Langevin sampler differentiates energy with respect
to pixels. The EBM optimizer separately differentiates the training loss with
respect to the model weights.

Build the Docker image after both checkpoints are present. The Dockerfile copies
`models/` into the container. Include both checkpoints in the GitHub commit
so the instructor can build and query the image without retraining.

```bash
docker build -t sps-genai .
docker run --rm -p 8000:80 sps-genai
```

```bash
curl --fail -X POST 'http://127.0.0.1:8000/generate-images/diffusion?num_samples=4' -o diffusion.png
curl --fail -X POST 'http://127.0.0.1:8000/generate-images/ebm?num_samples=4' -o ebm.png
```

Both endpoints return PNG grids and accept 1–16 samples per request. They return
HTTP 503 when the corresponding checkpoint is missing.

## Assignment 5: RL post-training for GPT-2

The Assignment 5 implementation builds on the Module 9 GPT-2 question-answering
model. It uses the policy-gradient algorithm from the instructor's Module 11
practical to reward responses that follow this format:

```text
That is a great question. <answer> Let me know if you have any other questions.
```

In `app/train_llm_rl.py`, each generated response is one episode. The response
receives a terminal reward based on its prefix, suffix, and reasonable length.
`Policy.compute_loss` applies the same policy-gradient objective shown in class:

```python
-(log_probabilities * rewards).mean()
```

First create the Module 9 question-answering checkpoint, then run RL
post-training with the included question prompts:

```bash
uv sync
uv run python -m app.train_llm --epochs 3
uv run python -m app.train_llm_rl --epochs 100 --batch-size 4
```

To train with your own questions, provide a JSON file containing a list of
strings:

```bash
uv run python -m app.train_llm_rl --prompts-file questions.json
```

The Module 9 checkpoint is saved in `models/gpt2_qa`, and the RL checkpoint is
saved in `models/gpt2_format_rl`. The API loads the RL checkpoint first, then
the question-answering checkpoint, and finally `openai-community/gpt2` as a
fallback. This allows the instructor to build and query the Docker API without
first running the optional training commands.

The Docker build runs both training stages automatically with a short training
configuration. Therefore, a successfully built image contains
`models/gpt2_format_rl`, and `/generate_with_rl` reports that path as its
`model_source`. The longer commands above can be used outside Docker for a more
complete training run.

Start the API and query both GPT-2 endpoints:

```bash
uv run fastapi dev app/main.py

curl -X POST http://127.0.0.1:8000/generate_with_llm \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"What is reinforcement learning?","max_new_tokens":40}'

curl -X POST http://127.0.0.1:8000/generate_with_rl \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"What is reinforcement learning?","max_new_tokens":40}'
```

The `/generate_with_llm` endpoint exposes the Module 9 model. The
`/generate_with_rl` endpoint uses the RL response format and reports which
checkpoint was loaded. Both endpoints are included in the Docker deployment.
