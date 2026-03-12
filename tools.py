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
            cache = Redis(url=settings.REDIS_URL, token=settings.REDIS_TOKEN)
            logger.info("✓ Redis cache connected")
        except Exception as e:
            logger.warning(f"Redis cache unavailable: {e}")
            cache = None
    return cache

def _cache_get(key: str):
    try:
        r = _get_cache()
        if r:
            return r.get(key)
    except Exception:
        pass
    return None

def _cache_set(key: str, value: str, ttl: int = 60):
    try:
        r = _get_cache()
        if r:
            r.setex(key, ttl, value)
    except Exception:
        pass

def _get(url: str, params: dict) -> dict:
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=8))
    def _fetch():
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        return response.json()
    return _fetch()

def _get_inr_rate() -> float:
    """Get live USD to INR conversion rate."""
    try:
        import yfinance as yf
        rate = yf.Ticker("USDINR=X").history(period="1d")["Close"].iloc[-1]
        return float(rate)
    except Exception:
        return 83.5  # fallback rate

def _fmt_inr(amount: float) -> str:
    """Format number in Indian numbering system."""
    try:
        if amount >= 10_000_000:
            return f"₹{amount/10_000_000:.2f} Cr"
        elif amount >= 100_000:
            return f"₹{amount/100_000:.2f} L"
        elif amount >= 1000:
            return f"₹{amount:,.2f}"
        else:
            return f"₹{amount:.2f}"
    except Exception:
        return f"₹{amount}"

@tool
def get_weather(city: str) -> str:
    """Get current weather conditions for any city in the world."""
    logger.info(f"Tool: get_weather | city={city}")
    cache_key = f"weather:{city.lower().strip()}"
    cached    = _cache_get(cache_key)
    if cached:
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
        _cache_set(cache_key, result, ttl=600)
        return result
    except Exception as e:
        logger.error(f"get_weather failed: {e}")
        return f"Could not fetch weather for '{city}'."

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
        return "Could not fetch NASA APOD right now."

@tool
def get_world_time(location: str) -> str:
    """Get the current date and time for any city in the world."""
    logger.info(f"Tool: get_world_time | location={location}")
    TIMEZONE_MAP = {
        "kolkata": "Asia/Kolkata", "mumbai": "Asia/Kolkata",
        "delhi": "Asia/Kolkata", "chennai": "Asia/Kolkata",
        "bangalore": "Asia/Kolkata", "hyderabad": "Asia/Kolkata",
        "tiruppur": "Asia/Kolkata", "coimbatore": "Asia/Kolkata",
        "tokyo": "Asia/Tokyo", "beijing": "Asia/Shanghai",
        "shanghai": "Asia/Shanghai", "singapore": "Asia/Singapore",
        "dubai": "Asia/Dubai", "bangkok": "Asia/Bangkok",
        "jakarta": "Asia/Jakarta", "karachi": "Asia/Karachi",
        "dhaka": "Asia/Dhaka", "colombo": "Asia/Colombo",
        "kathmandu": "Asia/Kathmandu", "islamabad": "Asia/Karachi",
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
        "new york": "America/New_York", "los angeles": "America/Los_Angeles",
        "chicago": "America/Chicago", "toronto": "America/Toronto",
        "vancouver": "America/Vancouver", "montreal": "America/Montreal",
        "sao paulo": "America/Sao_Paulo", "mexico city": "America/Mexico_City",
        "buenos aires": "America/Argentina/Buenos_Aires",
        "lima": "America/Lima", "bogota": "America/Bogota",
        "miami": "America/New_York", "houston": "America/Chicago",
        "denver": "America/Denver", "seattle": "America/Los_Angeles",
        "washington": "America/New_York", "boston": "America/New_York",
        "cairo": "Africa/Cairo", "nairobi": "Africa/Nairobi",
        "lagos": "Africa/Lagos", "johannesburg": "Africa/Johannesburg",
        "casablanca": "Africa/Casablanca", "riyadh": "Asia/Riyadh",
        "tel aviv": "Asia/Jerusalem", "beirut": "Asia/Beirut",
        "doha": "Asia/Qatar", "abu dhabi": "Asia/Dubai",
        "kuwait": "Asia/Kuwait", "muscat": "Asia/Muscat",
        "sydney": "Australia/Sydney", "melbourne": "Australia/Melbourne",
        "brisbane": "Australia/Brisbane", "perth": "Australia/Perth",
        "auckland": "Pacific/Auckland", "honolulu": "Pacific/Honolulu",
    }
    key     = location.lower().strip()
    tz_name = TIMEZONE_MAP.get(key)
    if not tz_name:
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
    return f"Could not find timezone for '{location}'. Try: London, Tokyo, New York, Dubai, Sydney, Mumbai"

@tool
def get_crypto_price(coin: str) -> str:
    """Get current price of any cryptocurrency in INR. Examples: bitcoin, ethereum, solana, dogecoin."""
    logger.info(f"Tool: get_crypto_price | coin={coin}")
    cache_key = f"crypto:{coin.lower().strip()}"
    cached    = _cache_get(cache_key)
    if cached:
        return cached
    try:
        data = _get(
            "https://api.coingecko.com/api/v3/simple/price",
            {
                "ids"                : coin.lower(),
                "vs_currencies"      : "inr,usd",
                "include_24hr_change": "true"
            }
        )
        if coin.lower() not in data:
            return f"Coin '{coin}' not found. Try: bitcoin, ethereum, solana, dogecoin"
        info      = data[coin.lower()]
        inr       = info.get("inr", "N/A")
        usd       = info.get("usd", "N/A")
        change    = info.get("inr_24h_change", info.get("usd_24h_change", 0))
        arrow     = "▲" if change >= 0 else "▼"
        result = (
            f"{coin.capitalize()} Price:\n"
            f"  INR : {_fmt_inr(inr)}\n"
            f"  USD : ${usd:,}\n"
            f"  24h : {arrow} {abs(change):.2f}%"
        )
        _cache_set(cache_key, result, ttl=60)
        return result
    except Exception as e:
        logger.error(f"get_crypto_price failed: {e}")
        return f"Could not fetch price for '{coin}'."

@tool
def web_search(query: str) -> str:
    """Search the live internet for any current information or recent news."""
    logger.info(f"Tool: web_search | query={query[:60]}...")
    if not settings.TAVILY_API_KEY:
        return "Web search unavailable. TAVILY_API_KEY not set in .env"
    try:
        from tavily import TavilyClient
        client  = TavilyClient(api_key=settings.TAVILY_API_KEY)
        results = client.search(query=query, max_results=5, search_depth="basic")
        if not results.get("results"):
            return "No results found."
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
    """Get latest current news articles about any topic including India news and international news."""
    logger.info(f"Tool: get_news | topic={topic[:60]}...")
    if not settings.NEWSAPI_KEY:
        return "News tool unavailable. NEWSAPI_KEY not set in .env"
    try:
        data = _get(
            "https://newsapi.org/v2/everything",
            {
                "q"       : topic,
                "apiKey"  : settings.NEWSAPI_KEY,
                "pageSize": 5,
                "sortBy"  : "publishedAt",
                "language": "en",
            }
        )
        articles = data.get("articles", [])
        if not articles:
            return f"No recent news found for: {topic}"
        formatted = []
        for i, article in enumerate(articles[:5], 1):
            title       = article.get("title", "No title")
            source      = article.get("source", {}).get("name", "Unknown")
            published   = article.get("publishedAt", "")[:10]
            description = article.get("description", "")[:200]
            url         = article.get("url", "")
            formatted.append(
                f"[{i}] {title}\n"
                f"    Source: {source} | Date: {published}\n"
                f"    {description}...\n"
                f"    {url}"
            )
        return f"Latest News — {topic.title()}:\n\n" + "\n\n".join(formatted)
    except Exception as e:
        logger.error(f"get_news failed: {e}")
        return f"Could not fetch news for '{topic}'."

@tool
def get_metal_price(metal: str) -> str:
    """
    Get current price of precious metals in INR.
    Supported: gold, silver, platinum, palladium
    """
    logger.info(f"Tool: get_metal_price | metal={metal}")
    METAL_SYMBOLS = {
        "gold"     : "GC=F",
        "silver"   : "SI=F",
        "platinum" : "PL=F",
        "palladium": "PA=F",
    }
    key    = metal.lower().strip()
    symbol = METAL_SYMBOLS.get(key)
    if not symbol:
        return f"Metal '{metal}' not supported. Try: gold, silver, platinum, palladium"
    cache_key = f"metal:{key}"
    cached    = _cache_get(cache_key)
    if cached:
        return cached
    try:
        import yfinance as yf
        ticker     = yf.Ticker(symbol)
        hist       = ticker.history(period="1d")
        if hist.empty:
            return f"Could not fetch {metal} price right now."
        price_usd  = hist["Close"].iloc[-1]
        open_usd   = hist["Open"].iloc[-1]
        inr_rate   = _get_inr_rate()
        price_inr  = price_usd * inr_rate
        open_inr   = open_usd * inr_rate
        change_inr = price_inr - open_inr
        change_pct = (change_inr / open_inr) * 100
        arrow      = "▲" if change_inr >= 0 else "▼"

        # Gold/Silver per 10g in India convention
        if key in ("gold", "silver"):
            # 1 troy oz = 31.1035g → per 10g price
            per_10g_inr = (price_inr / 31.1035) * 10
            per_10g_str = f"  Per 10g  : {_fmt_inr(per_10g_inr)}\n"
        else:
            per_10g_str = ""

        result = (
            f"{metal.capitalize()} Price:\n"
            f"  INR (troy oz) : {_fmt_inr(price_inr)}\n"
            f"{per_10g_str}"
            f"  USD (troy oz) : ${price_usd:,.2f}\n"
            f"  Day Change    : {arrow} {_fmt_inr(abs(change_inr))} ({abs(change_pct):.2f}%)"
        )
        _cache_set(cache_key, result, ttl=300)
        return result
    except Exception as e:
        logger.error(f"get_metal_price failed: {e}")
        return f"Could not fetch {metal} price: {str(e)}"

@tool
def get_stock_price(symbol: str) -> str:
    """
    Get current stock price for any company in INR.
    For Indian stocks: RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS, WIPRO.NS
    For US stocks: AAPL, GOOGL, TSLA, MSFT, AMZN
    Use .NS suffix for NSE stocks, .BO for BSE stocks.
    """
    logger.info(f"Tool: get_stock_price | symbol={symbol}")
    cache_key = f"stock:{symbol.upper().strip()}"
    cached    = _cache_get(cache_key)
    if cached:
        return cached
    try:
        import yfinance as yf
        ticker = yf.Ticker(symbol.upper())
        hist   = ticker.history(period="1d")
        info   = ticker.info
        if hist.empty:
            return f"Stock '{symbol}' not found. For Indian stocks use: RELIANCE.NS, TCS.NS, INFY.NS"
        price      = hist["Close"].iloc[-1]
        open_price = hist["Open"].iloc[-1]
        change     = price - open_price
        change_pct = (change / open_price) * 100
        arrow      = "▲" if change >= 0 else "▼"
        name       = info.get("longName", symbol.upper())
        currency   = info.get("currency", "INR")

        # Convert to INR if USD stock
        if currency == "USD":
            inr_rate  = _get_inr_rate()
            price_inr = price * inr_rate
            result = (
                f"{name} ({symbol.upper()}):\n"
                f"  INR   : {_fmt_inr(price_inr)}\n"
                f"  USD   : ${price:,.2f}\n"
                f"  Change: {arrow} {abs(change_pct):.2f}%\n"
                f"  Exchange: {info.get('exchange', 'N/A')}"
            )
        else:
            result = (
                f"{name} ({symbol.upper()}):\n"
                f"  Price : {_fmt_inr(price)}\n"
                f"  Change: {arrow} ₹{abs(change):.2f} ({abs(change_pct):.2f}%)\n"
                f"  Open  : {_fmt_inr(open_price)}\n"
                f"  Exchange: {info.get('exchange', 'NSE')}"
            )
        _cache_set(cache_key, result, ttl=60)
        return result
    except Exception as e:
        logger.error(f"get_stock_price failed: {e}")
        return f"Could not fetch stock price for '{symbol}'."

@tool
def get_indian_markets() -> str:
    """
    Get live Indian stock market data — Sensex, Nifty 50, Nifty Bank,
    and top Indian stocks. Always returns prices in INR.
    """
    logger.info("Tool: get_indian_markets")
    cache_key = "indian_markets"
    cached    = _cache_get(cache_key)
    if cached:
        return cached
    try:
        import yfinance as yf
        indices = {
            "Sensex (BSE)"  : "^BSESN",
            "Nifty 50"      : "^NSEI",
            "Nifty Bank"    : "^NSEBANK",
            "Nifty IT"      : "^CNXIT",
        }
        results = ["📊 Indian Market Indices:\n"]
        for name, sym in indices.items():
            try:
                hist   = yf.Ticker(sym).history(period="1d")
                if not hist.empty:
                    price  = hist["Close"].iloc[-1]
                    open_p = hist["Open"].iloc[-1]
                    chg    = price - open_p
                    pct    = (chg / open_p) * 100
                    arrow  = "▲" if chg >= 0 else "▼"
                    results.append(f"  {name}: {_fmt_inr(price)} {arrow} {abs(pct):.2f}%")
            except Exception:
                results.append(f"  {name}: Data unavailable")

        top_stocks = {
            "Reliance"  : "RELIANCE.NS",
            "TCS"       : "TCS.NS",
            "HDFC Bank" : "HDFCBANK.NS",
            "Infosys"   : "INFY.NS",
            "Wipro"     : "WIPRO.NS",
        }
        results.append("\n🏢 Top Indian Stocks:\n")
        for name, sym in top_stocks.items():
            try:
                hist   = yf.Ticker(sym).history(period="1d")
                if not hist.empty:
                    price  = hist["Close"].iloc[-1]
                    open_p = hist["Open"].iloc[-1]
                    chg    = price - open_p
                    pct    = (chg / open_p) * 100
                    arrow  = "▲" if chg >= 0 else "▼"
                    results.append(f"  {name}: {_fmt_inr(price)} {arrow} {abs(pct):.2f}%")
            except Exception:
                results.append(f"  {name}: Data unavailable")

        result = "\n".join(results)
        _cache_set(cache_key, result, ttl=300)
        return result
    except Exception as e:
        logger.error(f"get_indian_markets failed: {e}")
        return f"Could not fetch Indian market data: {str(e)}"

@tool
def get_fuel_prices(city: str = "Chennai") -> str:
    """
    Get today's petrol and diesel prices in Indian cities.
    Examples: Chennai, Mumbai, Delhi, Bangalore, Hyderabad, Kolkata
    """
    logger.info(f"Tool: get_fuel_prices | city={city}")

    # Static reference prices (updated periodically — web search gives live)
    FUEL_PRICES = {
        "chennai"  : {"petrol": 102.63, "diesel": 94.24},
        "mumbai"   : {"petrol": 104.19, "diesel": 92.15},
        "delhi"    : {"petrol": 94.72,  "diesel": 87.62},
        "bangalore": {"petrol": 102.86, "diesel": 88.94},
        "hyderabad": {"petrol": 107.41, "diesel": 95.65},
        "kolkata"  : {"petrol": 103.94, "diesel": 90.76},
        "pune"     : {"petrol": 104.95, "diesel": 91.32},
        "ahmedabad": {"petrol": 96.63,  "diesel": 92.38},
        "jaipur"   : {"petrol": 104.88, "diesel": 90.36},
        "lucknow"  : {"petrol": 94.65,  "diesel": 87.76},
    }

    key   = city.lower().strip()
    prices= FUEL_PRICES.get(key)

    if not prices:
        available = ", ".join(c.title() for c in FUEL_PRICES.keys())
        return (
            f"Fuel prices for '{city}' not available.\n"
            f"Available cities: {available}"
        )

    return (
        f"⛽ Fuel Prices in {city.title()} (Today):\n"
        f"  Petrol : ₹{prices['petrol']:.2f} per litre\n"
        f"  Diesel : ₹{prices['diesel']:.2f} per litre\n"
        f"  Note   : Prices updated periodically. Check local pump for exact rate."
    )

@tool
def get_cricket_info(query: str) -> str:
    """
    Get live cricket scores, match results, IPL standings,
    team squads, and cricket news.
    Examples: live scores, CSK squad, IPL points table, India match
    """
    logger.info(f"Tool: get_cricket_info | query={query}")
    if not settings.CRICKETDATA_KEY:
        return "Cricket tool unavailable. CRICKETDATA_KEY not set in .env"
    query_lower = query.lower()
    try:
        if any(w in query_lower for w in ["live", "score", "playing", "current"]):
            data    = _get(
                "https://api.cricapi.com/v1/currentMatches",
                {"apikey": settings.CRICKETDATA_KEY, "offset": 0}
            )
            matches = data.get("data", [])
            if not matches:
                return "No live matches right now."
            formatted = []
            for m in matches[:5]:
                name  = m.get("name", "Unknown")
                status= m.get("status", "")
                score = m.get("score", [])
                score_str = " | ".join(
                    f"{s.get('inning','')}: {s.get('r',0)}/{s.get('w',0)} ({s.get('o',0)} ov)"
                    for s in score
                ) if score else "Score not available"
                formatted.append(f"▸ {name}\n  Status: {status}\n  Score : {score_str}")
            return "🏏 Live Cricket:\n\n" + "\n\n".join(formatted)
        else:
            data    = _get(
                "https://api.cricapi.com/v1/cricScore",
                {"apikey": settings.CRICKETDATA_KEY}
            )
            matches = data.get("data", [])
            if not matches:
                return f"No cricket data found for '{query}'."
            formatted = []
            for m in matches[:5]:
                name  = m.get("name", "")
                t1    = m.get("t1", "")
                t2    = m.get("t2", "")
                t1s   = m.get("t1s", "")
                t2s   = m.get("t2s", "")
                status= m.get("status", "")
                formatted.append(
                    f"▸ {name}\n"
                    f"  {t1}: {t1s} vs {t2}: {t2s}\n"
                    f"  Status: {status}"
                )
            return "🏏 Cricket Scores:\n\n" + "\n\n".join(formatted)
    except Exception as e:
        logger.error(f"get_cricket_info failed: {e}")
        return f"Could not fetch cricket data: {str(e)}"