# SurgDreamer

SurgDreamer studies latent world-model pre-training on surgical video for sample-efficient robotic policy learning. The project contains modules for motion factorisation, discrete latent actions, decoder-free dynamics, action alignment, policy learning and evaluation.

## Environment

The project declares Python 3.10 and its dependencies in `environment.yml` and `requirements.txt`.

```bash
conda env create -f environment.yml
conda activate surgdreamer
pip install -e .
```

## Data

`dataset_links.txt` lists the dataset locations. To create a video manifest, install `ffprobe` and run:

```bash
surgdreamer-prepare --videos data/open_h --output data/open_h.jsonl --source open_h
```

The manifest records the file path, source, SHA-256 digest, decoded frame count and frame rate. The `stop` frame index is exclusive.

## Evaluation

Results are supplied as CSV rows with `method,task,seed,budget,success` columns. The evaluator calculates the interquartile mean over task–seed runs and a 95% interval by resampling seeds within each task:

```bash
surgdreamer-evaluate --results runs/surrol.csv --method surgdreamer --budget 25
```

## Project layout

- `code/surgdreamer/models`: latent dynamics, factorisation, codebook and policy modules.
- `code/surgdreamer/training`: pre-training and downstream adaptation building blocks.
- `code/surgdreamer/data`: video manifests and dataset utilities.
- `code/surgdreamer/evaluation` and `metrics`: result aggregation and statistics.
- `configs`: experiment dimensions and model settings.
