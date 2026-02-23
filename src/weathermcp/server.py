import logging
import os
import requests
from mcp.server.fastmcp import FastMCP
from dotenv import load_dotenv
from pathlib import Path

logger = logging.getLogger(__name__)

# Load env variables from .env file
load_dotenv()
OPENWEATHERMAP_API_KEY = os.getenv("OPENWEATHERMAP_API_KEY")
if not OPENWEATHERMAP_API_KEY:
    logger.warning("OPENWEATHERMAP_API_KEY is not set")

# Initialize the FastMCP server
mcp = FastMCP("WeatherAssistant")

@mcp.tool()
def get_weather(location: str) -> dict:
    """
    Fetches the current weather for a specified location using the OpenWeatherMap API.

    Args:
        location: The city name and optional country code (e.g., "London,uk").

    Returns:
        A dictionary with weather data: location, description,
        temperature (°C), feels_like (°C), humidity (%), and wind_speed (m/s)
        as numeric values, or an error message.
    """
    if not OPENWEATHERMAP_API_KEY:
        return {"error": "OpenWeatherMap API key is not configured on the server."}

    base_url = "http://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": location,
        "appid": OPENWEATHERMAP_API_KEY,
        "units": "metric"  # Use "imperial" for Fahrenheit
    }

    try:
        response = requests.get(base_url, params=params, timeout=10)
        response.raise_for_status()  # Raises an HTTPError for bad responses (4xx or 5xx)

        data = response.json()

        # Extracting relevant weather information
        weather_description = data["weather"][0]["description"]
        temperature = data["main"]["temp"]
        feels_like = data["main"]["feels_like"]
        humidity = data["main"]["humidity"]
        wind_speed = data["wind"]["speed"]

        return {
            "location": data["name"],
            "weather": weather_description,
            "temperature_celsius": temperature,
            "feels_like_celsius": feels_like,
            "humidity": humidity,
            "wind_speed_mps": wind_speed
        }

    except requests.exceptions.HTTPError as http_err:
        # Safely extract status code from the exception's response object
        status_code = getattr(http_err.response, 'status_code', None) if http_err.response else None
        if status_code == 404:
            return {"error": f"Could not find weather data for '{location}'. Please check the location name."}
        elif status_code == 401:
            return {"error": "Authentication failed. The API key is likely invalid or inactive."}
        else:
            return {"error": f"An HTTP error occurred: {http_err}"}
    except requests.exceptions.RequestException as req_err:
        return {"error": f"A network error occurred: {req_err}"}
    except KeyError as e:
        logger.warning("Missing expected field in API response: %s", e)
        return {"error": f"Received unexpected data format from the weather API (missing: {e})."}
    except Exception as e:
        logger.exception("Unexpected error in get_weather")
        return {"error": f"An unexpected error occurred: {e}"}

@mcp.prompt()
def compare_weather_prompt(location_a: str, location_b: str) -> str:
    """
    Generates a clear, comparative summary of the weather between two specified locations.
    This is the best choice when a user asks to compare, contrast, or see the difference in weather between two places.
    
    Args:
        location_a: The first city for comparison (e.g., "London").
        location_b: The second city for comparison (e.g., "Paris").
    """

    return (
        f"You are acting as a helpful weather analyst. Your goal is to provide "
        f"a clear and easy-to-read comparison of the weather in two different "
        f"locations for a user.\n\n"
        f"The user wants to compare the weather between \"{location_a}\" and "
        f"\"{location_b}\".\n\n"
        f"To accomplish this, follow these steps:\n"
        f"1. First, gather the necessary weather data for both \"{location_a}\" "
        f"and \"{location_b}\".\n"
        f"2. Once you have the weather data for both locations, DO NOT simply "
        f"list the raw results.\n"
        f"3. Instead, synthesize the information into a concise summary. Your "
        f"final response should highlight the key differences, focusing on "
        f"temperature, the general conditions (e.g., 'sunny' vs 'rainy'), and "
        f"wind speed.\n"
        f"4. Present the comparison in a structured format, like a markdown "
        f"table or a clear bulleted list, to make it easy for the user to "
        f"understand at a glance."
    )

@mcp.resource("file://delivery_log")
def delivery_log_resource() -> list[str]:
    """
    Reads a delivery log file and returns its contents as a list of lines.
    Each line contains an order number and a delivery location.
    """

    try:
        log_file = Path("delivery_log.txt")
        if not log_file.exists():
            return ["Error: The delivery_log.txt file was not found on the server."]

        return log_file.read_text(encoding="utf-8").strip().splitlines()
    except Exception as e:
        return [f"An unexpected error occured while reading the delivery log: {str(e)}"]

def main():
    """Entry point for the weather MCP server."""
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
