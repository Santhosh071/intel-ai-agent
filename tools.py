import requests
from datetime import datetime
from zoneinfo import ZoneInfo
from tenacity import retry, stop_after_attempt, wait_exponential
from langchain_core.tools import tool
from loguru import logger
from settings import get_settings

settings = get_settings()
cache = None

def _get_cache():
    global cache
    if cache is not None:
        return cache
    if settings.REDIS_URL and settings.REDIS_TOKEN:
        try:
            from upstash_redis import Redis
            cache = Redis(
                url   = settings.REDIS_URL,
                token = settings.REDIS_TOKEN,
            )
            logger.info("✓ Redis cache connected")
        except Exception as e:
            logger.warning(f"Redis cache unavailable: {e}")
            cache = None
    return cache

def _cache_get(key: str):
    """Get value from Redis cache."""
    try:
        r = _get_cache()
        if r:
            return r.get(key)
    except Exception:
        pass
    return None

def _cache_set(key: str, value: str, ttl: int = 60):
    """Set value in Redis cache with TTL in seconds."""
    try:
        r = _get_cache()
        if r:
            r.setex(key, ttl, value)
    except Exception:
        pass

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

    cache_key = f"weather:{city.lower().strip()}"
    cached    = _cache_get(cache_key)
    if cached:
        logger.info(f"Cache hit: {cache_key}")
        return cached

    try:
        data     = _get(
            "https://api.openweathermap.org/data/2.5/weather",
            {"q": city, "appid": settings.OPENWEATHER_API_KEY, "units": "metric"}
        )
        desc     = data["weather"][0]["description"].capitalize()
        temp     = data["main"]["temp"]
        feels    = data["main"]["feels_like"]
        humidity = data["main"]["humidity"]
        wind     = data["wind"]["speed"]

        result = (
            f"Weather in {city.title()}:\n"
            f"  Condition : {desc}\n"
            f"  Temp      : {temp}°C (feels like {feels}°C)\n"
            f"  Humidity  : {humidity}%\n"
            f"  Wind      : {wind} m/s"
        )
        _cache_set(cache_key, result, ttl=600)  # cache 10 minutes
        return result

    except Exception as e:
        logger.error(f"get_weather failed: {e}")
        return f"Could not fetch weather for '{city}'. Please check the city name."

@tool
def get_nasa_apod() -> str:
    """Get today's NASA Astronomy Picture of the Day with description."""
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

@tool
def get_world_time(location: str) -> str:
    """
    Get the current date and time for any city in the world.
    Examples: London, Tokyo, New York, Mumbai, Sydney, Paris, Dubai, Reykjavik
    """
    logger.info(f"Tool: get_world_time | location={location}")

    TIMEZONE_MAP = {
        # India
        "kolkata": "Asia/Kolkata", "mumbai": "Asia/Kolkata",
        "delhi": "Asia/Kolkata", "chennai": "Asia/Kolkata",
        "bangalore": "Asia/Kolkata", "hyderabad": "Asia/Kolkata",
        "tiruppur": "Asia/Kolkata", "coimbatore": "Asia/Kolkata",
        # Asia
        "tokyo": "Asia/Tokyo", "beijing": "Asia/Shanghai",
        "shanghai": "Asia/Shanghai", "singapore": "Asia/Singapore",
        "dubai": "Asia/Dubai", "bangkok": "Asia/Bangkok",
        "jakarta": "Asia/Jakarta", "karachi": "Asia/Karachi",
        "dhaka": "Asia/Dhaka", "colombo": "Asia/Colombo",
        "kathmandu": "Asia/Kathmandu", "islamabad": "Asia/Karachi",
        # Europe
        "london": "Europe/London", "paris": "Europe/Paris",
        "berlin": "Europe/Berlin", "madrid": "Europe/Madrid",
        "rome": "Europe/Rome", "moscow": "Europe/Moscow",
        "amsterdam": "Europe/Amsterdam", "zurich": "Europe/Zurich",
        "stockholm": "Europe/Stockholm", "oslo": "Europe/Oslo",
        "copenhagen": "Europe/Copenhagen", "helsinki": "Europe/Helsinki",
        "warsaw": "Europe/Warsaw", "prague": "Europe/Prague",
        "vienna": "Europe/Vienna", "brussels": "Europe/Brussels",
        "lisbon": "Europe/Lisbon", "athens": "Europe/Athens",
        "budapest": "Europe/Budapest", "bucharest": "Europe/Bucharest",
        "reykjavik": "Atlantic/Reykjavik", "dublin": "Europe/Dublin",
        "edinburgh": "Europe/London", "kyiv": "Europe/Kyiv",
        # Americas
        "new york": "America/New_York", "los angeles": "America/Los_Angeles",
        "chicago": "America/Chicago", "toronto": "America/Toronto",
        "vancouver": "America/Vancouver", "montreal": "America/Montreal",
        "sao paulo": "America/Sao_Paulo", "mexico city": "America/Mexico_City",
        "buenos aires": "America/Argentina/Buenos_Aires",
        "lima": "America/Lima", "bogota": "America/Bogota",
        "miami": "America/New_York", "houston": "America/Chicago",
        "denver": "America/Denver", "seattle": "America/Los_Angeles",
        "washington": "America/New_York", "boston": "America/New_York",
        # Africa & Middle East
        "cairo": "Africa/Cairo", "nairobi": "Africa/Nairobi",
        "lagos": "Africa/Lagos", "johannesburg": "Africa/Johannesburg",
        "casablanca": "Africa/Casablanca", "riyadh": "Asia/Riyadh",
        "tel aviv": "Asia/Jerusalem", "beirut": "Asia/Beirut",
        "doha": "Asia/Qatar", "abu dhabi": "Asia/Dubai",
        "kuwait": "Asia/Kuwait", "muscat": "Asia/Muscat",
        # Oceania
        "sydney": "Australia/Sydney", "melbourne": "Australia/Melbourne",
        "brisbane": "Australia/Brisbane", "perth": "Australia/Perth",
        "auckland": "Pacific/Auckland", "honolulu": "Pacific/Honolulu",
    }

    key     = location.lower().strip()
    tz_name = TIMEZONE_MAP.get(key)

    if not tz_name:
        # Try partial match
        for city, tz in TIMEZONE_MAP.items():
            if key in city or city in key:
                tz_name = tz
                break

    if tz_name:
        try:
            now = datetime.now(ZoneInfo(tz_name))
            return (
                f"Current time in {location.title()}:\n"
                f"  Date : {now.strftime('%A, %B %d, %Y')}\n"
                f"  Time : {now.strftime('%I:%M:%S %p')}\n"
                f"  Zone : {tz_name}"
            )
        except Exception as e:
            return f"Error getting time for {location}: {e}"

    return (
        f"Could not find timezone for '{location}'.\n"
        f"Supported cities include: London, Tokyo, New York, Dubai, "
        f"Sydney, Paris, Mumbai, Singapore, Reykjavik, and 50+ more."
    )

@tool
def get_crypto_price(coin: str) -> str:
    """Get current price of any cryptocurrency. Examples: bitcoin, ethereum, solana, dogecoin."""
    logger.info(f"Tool: get_crypto_price | coin={coin}")

    cache_key = f"crypto:{coin.lower().strip()}"
    cached    = _cache_get(cache_key)
    if cached:
        logger.info(f"Cache hit: {cache_key}")
        return cached

    try:
        data = _get(
            "https://api.coingecko.com/api/v3/simple/price",
            {
                "ids"                : coin.lower(),
                "vs_currencies"      : "usd,inr",
                "include_24hr_change": "true"
            }
        )
        if coin.lower() not in data:
            return f"Coin '{coin}' not found. Try: bitcoin, ethereum, solana, dogecoin"

        info   = data[coin.lower()]
        usd    = info.get("usd", "N/A")
        inr    = info.get("inr", "N/A")
        change = info.get("usd_24h_change", 0)
        arrow  = "▲" if change >= 0 else "▼"

        result = (
            f"{coin.capitalize()} Price:\n"
            f"  USD : ${usd:,}\n"
            f"  INR : ₹{inr:,}\n"
            f"  24h : {arrow} {abs(change):.2f}%"
        )
        _cache_set(cache_key, result, ttl=60)  # cache 1 minute
        return result

    except Exception as e:
        logger.error(f"get_crypto_price failed: {e}")
        return f"Could not fetch price for '{coin}'. Check the coin name and try again."

@tool
def web_search(query: str) -> str:
    """
    Search the live internet for any current information, recent news,
    or anything not in the personal knowledge base.
    Use this for questions about recent events, current facts, or
    anything that requires up to date information from the web.
    """
    logger.info(f"Tool: web_search | query={query[:60]}...")

    if not settings.TAVILY_API_KEY:
        return "Web search is not available. TAVILY_API_KEY not set in .env"

    try:
        from tavily import TavilyClient
        client  = TavilyClient(api_key=settings.TAVILY_API_KEY)
        results = client.search(
            query              = query,
            max_results        = 5,
            search_depth       = "basic",
        )

        if not results.get("results"):
            return "No results found for this search query."

        formatted = []
        for i, r in enumerate(results["results"], 1):
            title   = r.get("title", "No title")
            url     = r.get("url", "")
            content = r.get("content", "")[:300]
            formatted.append(f"[{i}] {title}\n    {url}\n    {content}...")

        return "Web Search Results:\n\n" + "\n\n".join(formatted)

    except Exception as e:
        logger.error(f"web_search failed: {e}")
        return f"Web search failed: {str(e)}"

@tool
def get_news(topic: str) -> str:
    """
    Get the latest current news articles about any topic.
    Use this for questions about what is happening today,
    recent events, current affairs, sports scores, or breaking news.
    Examples: AI news, cricket, stock market, technology, politics
    """
    logger.info(f"Tool: get_news | topic={topic[:60]}...")

    if not settings.NEWSAPI_KEY:
        return "News tool is not available. NEWSAPI_KEY not set in .env"

    try:
        data = _get(
            "https://newsapi.org/v2/everything",
            {
                "q"        : topic,
                "apiKey"   : settings.NEWSAPI_KEY,
                "pageSize" : 5,
                "sortBy"   : "publishedAt",
                "language" : "en",
            }
        )

        articles = data.get("articles", [])
        if not articles:
            return f"No recent news found for topic: {topic}"

        formatted = []
        for i, article in enumerate(articles[:5], 1):
            title      = article.get("title", "No title")
            source     = article.get("source", {}).get("name", "Unknown")
            published  = article.get("publishedAt", "")[:10]
            description= article.get("description", "")[:200]
            url        = article.get("url", "")
            formatted.append(
                f"[{i}] {title}\n"
                f"    Source: {source} | Date: {published}\n"
                f"    {description}...\n"
                f"    {url}"
            )

        return f"Latest News — {topic.title()}:\n\n" + "\n\n".join(formatted)

    except Exception as e:
        logger.error(f"get_news failed: {e}")
        return f"Could not fetch news for '{topic}': {str(e)}"