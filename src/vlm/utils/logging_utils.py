import logging
import os
from logging import LogRecord
from typing import override

from rich.markup import escape


class RankZeroFilter(logging.Filter):
    @override
    def filter(self, record: logging.LogRecord) -> bool:
        return os.environ.get("LOCAL_RANK", "0") == "0"


class ColoredFormatter(logging.Formatter):
    @override
    def format(self, record: logging.LogRecord) -> str:
        # Create a copy of the record to avoid modifying the original
        # This is important because the same record might be used by multiple formatters
        colored_record: LogRecord = logging.makeLogRecord(record.__dict__)

        # Escape the message: RichHandler parses markup, so a bracketed path
        # such as "[/out/checkpoint-4000]" would otherwise raise MarkupError
        # out of the logging call and kill the caller.
        message: str = escape(colored_record.getMessage())

        # Add color based on level
        if colored_record.levelno == logging.INFO:
            colored_message: str = f"[bold green]{message}[/bold green]"
        elif colored_record.levelno == logging.WARNING:
            colored_message = f"[bold yellow]{message}[/bold yellow]"
        elif colored_record.levelno == logging.ERROR:
            colored_message = f"[bold red]{message}[/bold red]"
        elif colored_record.levelno == logging.DEBUG:
            colored_message = f"[bold blue]{message}[/bold blue]"
        else:
            colored_message = message

        # Replace the message in the copied record. getMessage() above already
        # interpolated %-style args into the message, so clear them — leaving
        # them set makes the base formatter re-apply `msg % args` to a string
        # with no placeholders left (TypeError: not all arguments converted),
        # which turns any library's lazy-args warning (urllib3, hf_hub, ...)
        # into a fatal crash.
        colored_record.msg = colored_message
        colored_record.args = None

        # Use the standard formatter to format the whole record
        return super().format(colored_record)
