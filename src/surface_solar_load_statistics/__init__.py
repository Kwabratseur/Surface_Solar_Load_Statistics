"""Surface Solar Load Statistics: learn the cloud pattern of a place, and get the sun on any window or solar panel."""
from .clouds import CloudModel
from .house import House, Opening
from .loads import Result, SolarLoads, calculate
from .surfaces import Surface
from .weather import Weather, WeatherError, fetch, read, suggest

__version__ = "1.0.0"
__all__ = ["CloudModel", "House", "Opening", "Result", "SolarLoads", "Surface", "Weather", "WeatherError", "calculate",
           "fetch", "read", "suggest"]
