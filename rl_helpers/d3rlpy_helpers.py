"""
Helper functions for d3rlpy.
"""

import json
import os
import pathlib
import wandb
from enum import Enum, IntEnum
from typing import Any, Dict, Optional
from tensorboardX import SummaryWriter

import numpy as np

from d3rlpy.logging import LOG, LoggerAdapter, LoggerAdapterFactory
from d3rlpy.logging.logger import SaveProtocol


# Default json encoder for numpy objects
def default_json_encoder(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (Enum, IntEnum)):
        return obj.value
    raise ValueError(f"invalid object type: {type(obj)}")


class CustomLoggerAdapter(LoggerAdapter):
    """
    A custom logger adapter that mixes features of FileAdapter, WandBAdapter, and
    TensorboardAdapter.
    """

    def __init__(
        self, run, log_path: str, config_path: str, model_path: str, tblog_path: str
    ) -> None:
        self.run = run
        self.log_path = log_path
        self.config_path = config_path
        self.model_path = model_path
        self.tblog_path = tblog_path
        # Initialize the tensorboard writer and the metrics.
        self._writer = SummaryWriter(logdir=tblog_path)
        self._metrics = {}

    def write_params(self, params: Dict[str, Any]) -> None:
        """Save the algorithm configuration."""
        # Save to wandb.
        self.run.config.update(params)
        # Save as json file.
        params_path = os.path.join(self.config_path, "algo_config.json")
        with open(params_path, "w") as f:
            json_str = json.dumps(params, default=default_json_encoder, indent=2)
            f.write(json_str)
        # Save the params for tensorboard.
        self._params = {k: v for k, v in params.items() if np.isscalar(v)}

    def before_write_metric(self, epoch: int, step: int) -> None:
        """Callback executed before writing metric."""
        self._metrics = {}

    def write_metric(self, epoch: int, step: int, name: str, value: float) -> None:
        """Writes metrics to WandB and a CSV file."""
        self.run.log({name: value, "epoch": epoch}, step=step)
        # Save CSV file.
        csv_path = os.path.join(self.log_path, f"{name}.csv")
        with open(csv_path, "a") as f:
            print(f"{epoch},{step},{value}", file=f)
        # Save the metrics for tensorboard.
        self._writer.add_scalar(f"metrics/{name}", value, epoch)
        self._metrics[name] = value

    def after_write_metric(self, epoch: int, step: int) -> None:
        """Callback executed after writing metric."""
        # Add the metrics to tensorboard.
        self._writer.add_hparams(
            self._params,
            self._metrics,
            name=self.run.id,
            global_step=epoch,
        )

    def save_model(self, epoch: int, algo: SaveProtocol) -> None:
        "Saves the model."
        model_file_path = os.path.join(self.model_path, f"model_{epoch}.d3")
        algo.save(model_file_path)
        if not self.run.disabled:
            wandb.save(model_file_path, base_path=self.model_path)
        LOG.info(f"Model is saved to {model_file_path}")

    def close(self) -> None:
        """Closes the logger and finishes the wandb run."""
        self.run.finish()


class CustomLoggerAdapterFactory(LoggerAdapterFactory):
    """
    The factory class for the custom logger.
    """

    def __init__(
        self,
        output_dir: str,
        wandb_activate: bool = False,
        project: Optional[str] = None,
    ) -> None:
        # Initialize the wandb run.
        if wandb_activate:
            self.run = wandb.init(project=project)
        else:
            self.run = wandb.init(mode="disabled")
        # Set the log paths based on the run ID.
        print(f"\n\n\tRun ID for logging: {self.run.id}\n\n")
        self.log_path = output_dir + f"/logs/{self.run.id}"
        self.config_path = output_dir + f"/configs/{self.run.id}"
        self.model_path = output_dir + f"/models/{self.run.id}"
        self.tblog_path = output_dir + f"/tensorboard/{self.run.id}"
        # Create dirs if they don't exist.
        pathlib.Path(self.log_path).mkdir(parents=True, exist_ok=True)
        pathlib.Path(self.config_path).mkdir(parents=True, exist_ok=True)
        pathlib.Path(self.model_path).mkdir(parents=True, exist_ok=True)
        pathlib.Path(self.tblog_path).mkdir(parents=True, exist_ok=True)
        # Get the params.
        self._output_dir = output_dir
        self._wandb_activate = wandb_activate
        self._project = project

    def create(self, experiment_name: str) -> LoggerAdapter:
        return CustomLoggerAdapter(
            run=self.run,
            log_path=self.log_path,
            config_path=self.config_path,
            model_path=self.model_path,
            tblog_path=self.tblog_path,
        )
