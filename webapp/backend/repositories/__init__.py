"""All SQL of the web app lives here (repository pattern). Pages and services never write SQL.

Each class gets an open connection from webapp/backend/database.py and groups the queries of one topic.
"""
from .gallery import Gallery
from .parts import Parts
from .searches import Searches
from .system import System
from .users import Users

__all__ = ["Gallery", "Parts", "Searches", "System", "Users"]
