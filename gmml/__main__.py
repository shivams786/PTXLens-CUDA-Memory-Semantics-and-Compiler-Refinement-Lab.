"""Support python -m gmml as well as the installed console script."""

from .cli import app

if __name__ == "__main__":
    app()
