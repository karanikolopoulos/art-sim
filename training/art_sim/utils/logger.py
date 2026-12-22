import logging
import sys
import warnings


class Formatter(logging.Formatter):
    """Prefix each record with its level, the package it came from and the file that logged it."""

    def format(self, record: logging.LogRecord) -> str:
        source = record.name.split(".")[0]
        message = f"[{record.levelname} - {source}] [{record.filename}:{record.lineno}] {record.getMessage()}"

        if record.exc_info:
            message = f"{message}\n{self.formatException(record.exc_info)}"

        return message


def setup_logging(level: int = logging.INFO) -> None:
    """Send logs to stdout in the project format.

    The same console handler `training/conf/hydra/job_logging/custom.yaml` installs, for
    the entry points Hydra does not run: the data CLI, notebooks and the REPL.
    Call it once, from whatever owns the process. Modules ask for their logger
    with `logging.getLogger(__name__)` and configure nothing.

    Args:
        level: Threshold for the root logger.
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(Formatter())

    logging.basicConfig(level=level, handlers=[handler], force=True)
    log_warnings()


def _module_name(filename: str) -> str:
    """Name of the imported module defined in `filename`, or `py.warnings`."""
    for name, module in list(sys.modules.items()):
        if getattr(module, "__file__", None) == filename:
            return name

    return "py.warnings"


def _show_warning(message, category, filename, lineno, file=None, line=None) -> None:
    log = logging.getLogger(_module_name(filename))
    # handle() skips the level check that log.warning() would make
    if not log.isEnabledFor(logging.WARNING):
        return

    record = log.makeRecord(log.name, logging.WARNING, filename, lineno, "%s: %s", (category.__name__, message), None)
    log.handle(record)


def log_warnings() -> None:
    """Emit warnings as log records on the logger of the module that raised them."""
    warnings.showwarning = _show_warning
