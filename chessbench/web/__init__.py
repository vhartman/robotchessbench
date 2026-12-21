"""Web dashboard package for ChessBench."""

from .server import ChessWebServer, create_flask_app, launch_web_ui

__all__ = ["ChessWebServer", "create_flask_app", "launch_web_ui"]
