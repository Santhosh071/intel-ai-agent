import requests
from datetime import datetime
from zoneinfo import ZoneInfo
from functools import lru_cache
from tenacity import retry, stop_after_attempt, wait_exponential
from langchain_core.tools import tool
from loguru import logger
from settings import get_settings

settings = get_settings()

def _get(url: str, params: dict) -> dict:
    """HTTP GET with timeout and retry logic."""
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=8)
    )
    def _fetch():
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        return response.json()
    return _fetch()

@tool
def get_weather(city: str) -> str:
    """Get current weather conditions for any city in the world."""
    logger.info(f"Tool: get_weather | city={city}")
    try:
        data = _get(
            "https://api.openweathermap.org/data/2.5/weather",
            {"q": city, "appid": settings.OPENWEATHER_API_KEY, "units": "metric"}
        )
        desc    = data["weather"][0]["description"].capitalize()
        temp    = data["main"]["temp"]
        feels   = data["main"]["feels_like"]
        humidity= data["main"]["humidity"]
        wind    = data["wind"]["speed"]
        return (
            f"Weather in {city.title()}:\n"
            f"  Condition : {desc}\n"
            f"  Temp      : {temp}°C (feels like {feels}°C)\n"
            f"  Humidity  : {humidity}%\n"
            f"  Wind      : {wind} m/s"
        )
    except Exception as e:
        logger.error(f"get_weather failed: {e}")
        return f"Could not fetch weather for '{city}'. Please check the city name."

@tool
def get_nasa_apod() -> str:
    """Get today's NASA Astronomy Picture of the Day with its description."""
    logger.info("Tool: get_nasa_apod")
    try:
        data = _get(
            "https://api.nasa.gov/planetary/apod",
            {"api_key": settings.NASA_API_KEY}
        )
        return (
            f"NASA Picture of the Day — {data.get('date', 'Today')}\n"
            f"Title      : {data['title']}\n"
            f"URL        : {data['url']}\n"
            f"Description: {data['explanation'][:500]}..."
        )
    except Exception as e:
        logger.error(f"get_nasa_apod failed: {e}")
        return "Could not fetch NASA APOD right now. Try again shortly."

TIMEZONE_MAP = {
    # Asia
    "kolkata": "Asia/Kolkata", "mumbai": "Asia/Kolkata",
    "delhi": "Asia/Kolkata", "chennai": "Asia/Kolkata",
    "bangalore": "Asia/Kolkata", "hyderabad": "Asia/Kolkata",
    "tiruppur": "Asia/Kolkata", "coimbatore": "Asia/Kolkata",
    "tokyo": "Asia/Tokyo", "beijing": "Asia/Shanghai",
    "shanghai": "Asia/Shanghai", "singapore": "Asia/Singapore",
    "dubai": "Asia/Dubai", "bangkok": "Asia/Bangkok",
    "jakarta": "Asia/Jakarta", "karachi": "Asia/Karachi",
    # Europe
    "london": "Europe/London", "paris": "Europe/Paris",
    "berlin": "Europe/Berlin", "madrid": "Europe/Madrid",
    "rome": "Europe/Rome", "moscow": "Europe/Moscow",
    "amsterdam": "Europe/Amsterdam", "zurich": "Europe/Zurich",
    # Americas
    "new york": "America/New_York", "los angeles": "America/Los_Angeles",
    "chicago": "America/Chicago", "toronto": "America/Toronto",
    "sao paulo": "America/Sao_Paulo", "mexico city": "America/Mexico_City",
    # Others
    "sydney": "Australia/Sydney", "melbourne": "Australia/Melbourne",
    "auckland": "Pacific/Auckland", "cairo": "Africa/Cairo",
    "nairobi": "Africa/Nairobi", "lagos": "Africa/Lagos",
}

@tool
def get_world_time(location: str) -> str:
    """Get the current date and time for any major city in the world."""
    logger.info(f"Tool: get_world_time | location={location}")
    key = location.lower().strip()
    tz_name = TIMEZONE_MAP.get(key)

    if not tz_name:
        available = ", ".join(sorted(set(TIMEZONE_MAP.keys()))[:20])
        return (
            f"Location '{location}' not found in timezone map.\n"
            f"Try one of: {available}... (and more)"
        )
    try:
        now = datetime.now(ZoneInfo(tz_name))
        return (
            f"Current time in {location.title()}:\n"
            f"  Date : {now.strftime('%A, %B %d, %Y')}\n"
            f"  Time : {now.strftime('%I:%M:%S %p')}\n"
            f"  Zone : {tz_name}"
        )
    except Exception as e:
        logger.error(f"get_world_time failed: {e}")
        return f"Error getting time for {location}."

@lru_cache(maxsize=32)
def _cached_crypto(coin: str) -> dict:
    """Cached crypto fetch — same coin won't re-hit API within process."""
    return _get(
        "https://api.coingecko.com/api/v3/simple/price",
        {"ids": coin.lower(), "vs_currencies": "usd,inr", "include_24hr_change": "true"}
    )

@tool
def get_crypto_price(coin: str) -> str:
    """Get the current price of any cryptocurrency (e.g. bitcoin, ethereum, solana)."""
    logger.info(f"Tool: get_crypto_price | coin={coin}")
    try:
        data = _cached_crypto(coin.lower().strip())
        if coin.lower() not in data:
            return f"Coin '{coin}' not found. Try: bitcoin, ethereum, solana, dogecoin, etc."
        info = data[coin.lower()]
        usd     = info.get("usd", "N/A")
        inr     = info.get("inr", "N/A")
        change  = info.get("usd_24h_change", 0)
        arrow   = "▲" if change >= 0 else "▼"
        return (
            f"{coin.capitalize()} Price:\n"
            f"  USD : ${usd:,}\n"
            f"  INR : ₹{inr:,}\n"
            f"  24h : {arrow} {abs(change):.2f}%"
        )
    except Exception as e:
        logger.error(f"get_crypto_price failed: {e}")
        return f"Could not fetch price for '{coin}'. Check the coin name and try again."