import os
import statistics
from omegaconf import DictConfig, OmegaConf
import wandb
from typing import Optional
from abc import ABC, abstractmethod
import logging

logger = logging.getLogger(__name__)


class MetricLogger(ABC):
    def __init__(self, config: Optional[OmegaConf] = None):
        self.heavy_metrics_calculation_interval = (
            1 if config is None else config.heavy_metrics_calculation_interval
        )
        self.accumulators = {}
        self.step = 0
        self.tokens = 0
        self.flops = 0
        self.heavy_metrics_this_step = self._should_log_heavy_metrics

    @property
    def _should_log_heavy_metrics(self) -> bool:
        return (
            self.step is not None
            and self.heavy_metrics_calculation_interval > 0
            and (
                self.step == 0
                # last step of each interval, so a run ends on step n_steps-1
                or (self.step + 1) % self.heavy_metrics_calculation_interval == 0
            )
        )

    @abstractmethod
    def log(self, name, value):
        pass

    def accumulate_metrics(self, layer_name, calculate_fn, metrics, transform_fn=None):
        if self._should_log_heavy_metrics:
            if transform_fn is not None:
                metrics = transform_fn(**metrics)

            if layer_name not in self.accumulators:
                self.accumulators[layer_name] = MetricAccumulator(calculate_fn, metrics)
            else:
                self.accumulators[layer_name].append(metrics)

    def flush_accumulated_metrics(self):
        if self._should_log_heavy_metrics:
            for name, accumulator in self.accumulators.items():
                for metric, result in accumulator.calculate().items():
                    self.log(f"{name}/{metric}", result)
                accumulator.reset()

    def flush(self):
        pass

    def set_step(self, step):
        self.step = step
        # A plain bool for compiled blocks to guard on; the property would trace step and recompile every step.
        self.heavy_metrics_this_step = self._should_log_heavy_metrics

    def set_tokens(self, tokens):
        self.tokens = tokens

    def set_flops(self, flops):
        self.flops = flops


class MetricAccumulator:
    def __init__(self, calculate_fn, metrics):
        self.acc_dict = {}
        self.calculate_fn = calculate_fn
        self.append(metrics)

    def append(self, metrics):
        for key, value in metrics.items():
            if key in self.acc_dict:
                self.acc_dict[key].append(value)
            else:
                self.acc_dict[key] = [value]

    def calculate(self):
        return self.calculate_fn(**self.acc_dict)

    def reset(self):
        for key in self.acc_dict:
            self.acc_dict[key] = []


class DummyLogger(MetricLogger):
    def log(self, _name, _value):
        pass


class WandbLogger(MetricLogger):
    def __init__(self, run, should_log, config=None):
        super().__init__(config)
        self.run = run
        self.should_log = should_log
        self._pending = {}

        if self.should_log and self.run is not None:
            wandb.define_metric("steps/*", step_metric="step")
            wandb.define_metric("tokens/*", step_metric="token_count")
            wandb.define_metric("flops/*", step_metric="flops")

    def log(self, name, value):
        if self.should_log:
            self._pending[f"steps/{name}"] = value
            self._pending[f"tokens/{name}"] = value
            self._pending[f"flops/{name}"] = value

    def flush(self):
        if self.should_log and self._pending:
            self._pending["step"] = self.step
            self._pending["token_count"] = self.tokens
            # Model FLOPs so far (src/core/mfu.py), as float: int64 overflows at scale.
            self._pending["flops"] = float(self.flops)
            self.run.log(self._pending)
            self._pending = {}


class StdoutLogger(MetricLogger):
    def __init__(self, config=None):
        super().__init__(config)
        self.rank = os.environ.get("RANK", 0)
        logger.info("Logging to stdout.")

    def log(self, name, value):
        logger.info(
            f"[device:{self.rank}] step:{self.step} tokens:{self.tokens} -> {name}: {value}"
        )


class RecorderLogger(MetricLogger):
    def __init__(self, config=None):
        super().__init__(config)
        self.data = {}

    def log(self, name, value):
        if name not in self.data:
            self.data[name] = []
        self.data[name].append((value, self.step))

    def clear(self):
        self.data = {}


def get_metric_logger(
    metric_logger_config: OmegaConf = None,
    tracker_run_id: Optional[str] = None,
    full_config: Optional[DictConfig] = None,
):
    _metric_logger = None

    # Callers reach this from several places, and one of them used to hand over a plain
    # dict (instantiate(..., _convert_="all")), which attribute access cannot read --
    # it killed both mem-eff -> HF conversion configs. Both forms describe the same
    # config, so normalise rather than making every caller remember which it holds.
    if isinstance(metric_logger_config, dict):
        metric_logger_config = OmegaConf.create(metric_logger_config)

    if metric_logger_config.type == "wandb":
        wandb_run_id = None if metric_logger_config.new_wandb_job else tracker_run_id
        rank = int(os.environ.get("RANK", 0))
        if rank == 0:
            wandb_config_dict = (
                OmegaConf.to_container(full_config, resolve=True)
                if full_config
                else None
            )
            wandb_logger = wandb.init(
                entity=metric_logger_config.wandb_entity,
                project=metric_logger_config.project_name,
                name=metric_logger_config.name,
                tags=list(metric_logger_config.tags),
                id=wandb_run_id,
                resume="allow",
                config=wandb_config_dict,
            )
            slurm_job_id = os.environ.get("SLURM_JOB_ID")
            slurm_array_task_id = os.environ.get("SLURM_ARRAY_TASK_ID")
            slurm_submit_dir = os.environ.get("SLURM_SUBMIT_DIR")
            if slurm_job_id and slurm_array_task_id:
                slurm_out = (
                    f"{slurm_submit_dir}/slurm-{slurm_job_id}_{slurm_array_task_id}.out"
                )
            elif slurm_job_id:
                slurm_out = f"{slurm_submit_dir}/slurm-{slurm_job_id}.out"
            else:
                slurm_out = None
            run_env = {
                "working_dir": os.getcwd(),
                "slurm_job_id": slurm_job_id,
                "slurm_array_task_id": slurm_array_task_id,
                "slurm_out": slurm_out,
            }
            # config only. These are fixed facts about where the run executed, so
            # they are run_env.* columns in the runs table. They used to be logged
            # into the history as well, which bought nothing -- the same four values
            # twice over, the second copy as one-point chart fields.
            wandb_logger.config.update({"run_env": run_env}, allow_val_change=True)
            _metric_logger = WandbLogger(
                run=wandb_logger, should_log=True, config=metric_logger_config
            )
        else:
            _metric_logger = WandbLogger(
                run=None, should_log=False, config=metric_logger_config
            )

    elif metric_logger_config.type == "stdout":
        _metric_logger = StdoutLogger(metric_logger_config)
    elif metric_logger_config.type == "record":
        _metric_logger = RecorderLogger(metric_logger_config)
    elif metric_logger_config.type == "dummy":
        _metric_logger = DummyLogger(metric_logger_config)
    elif metric_logger_config.type == None:
        raise RuntimeError("Metric logger is not initialized yet.")
    else:
        raise ValueError(f"Unknown logger type: {metric_logger_config.type}")
    return _metric_logger


class AveMetric:
    def __init__(self, average_tail_len, name):
        self.name = name
        self.tail_len = average_tail_len
        self.metric_stack = []

    def log(self, mlogger: MetricLogger, metric_val):
        self.metric_stack.append(metric_val)
        if len(self.metric_stack) >= self.tail_len:
            mlogger.log(self.name, statistics.mean(self.metric_stack))
            self.metric_stack = []


class AveDiffMetric(AveMetric):
    def __init__(self, average_tail_len, name, first_metric_val):
        super().__init__(average_tail_len, name)
        self.last_metric_val = first_metric_val

    def log(self, mlogger, metric_val):
        metric_val_diff = metric_val - self.last_metric_val
        self.last_metric_val = metric_val
        super().log(mlogger, metric_val_diff)
