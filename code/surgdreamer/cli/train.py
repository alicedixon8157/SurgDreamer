import argparse
import logging
from pathlib import Path

from omegaconf import OmegaConf


def parser() -> argparse.ArgumentParser:
    instance = argparse.ArgumentParser(prog="surgdreamer-train")
    instance.add_argument("--config", type=Path, required=True)
    instance.add_argument("--resume", type=Path)
    instance.add_argument("overrides", nargs="*")
    return instance


def main() -> None:
    arguments = parser().parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    configuration = OmegaConf.load(arguments.config)
    if arguments.overrides:
        configuration = OmegaConf.merge(
            configuration,
            OmegaConf.from_dotlist(arguments.overrides),
        )
    logging.getLogger(__name__).info(
        "loaded training configuration with seed %s",
        configuration.seed,
    )
    raise SystemExit(
        "Training is not available: this project does not yet connect the verified pretrained "
        "encoder, geometric supervision, demonstrations and simulator to a training loop. "
        "No training was performed."
    )


if __name__ == "__main__":
    main()
