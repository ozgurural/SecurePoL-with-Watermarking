"""SecurePoL: Proof-of-Learning with a watermark in the training run."""

__version__ = "2.0.0"

from .config import load_config
from .training import resume, train
from .verification import Report, detect, verify
from .watermarks import Evidence, Watermark, register

__all__ = ["Evidence", "Report", "Watermark", "detect", "load_config", "register", "resume", "train", "verify"]
