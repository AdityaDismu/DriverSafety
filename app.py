"""Vercel ASGI entry point for the existing AWAREX FastAPI application."""

from driver_safety.server import app

__all__ = ["app"]
