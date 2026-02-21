# Weather MCP Server

A Model Context Protocol (MCP) server that provides weather information using OpenWeatherMap API, integrated with LangGraph and Google's Gemini AI.
NOTE: Based on educative.io "Mastering MCP: Building Advanced Agentic Applications

## Features

- Get current weather information for any location worldwide
- Conversational AI interface powered by Google's Gemini 2.5 Flash
- MCP server/client architecture for extensibility
- Real-time weather data including temperature, humidity, and wind speed
- Compare weather between two cities using MCP prompt templates

## Prerequisites

- Python 3.12 or higher
- OpenWeatherMap API key ([Get one free here](https://openweathermap.org/api))
- Google API key for Gemini ([Get from Google Cloud Console](https://console.cloud.google.com/apis/credentials))

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/ivintoiu/py-weather-mcp.git
   cd py-weather-mcp
   ```

2. **Install the package and dependencies:**
   ```bash
   uv sync
   uv pip install -e .
   ```

3. **Set up environment variables:**

   Copy the example environment file:
   ```bash
   cp .env.example .env
   ```

4. **Add your API keys to `.env`:**
   ```env
   OPENWEATHERMAP_API_KEY=your_openweathermap_key_here
   GOOGLE_API_KEY=your_google_api_key_here
   ```

## Usage

### Option 1: Using Installed Commands (Recommended)

After installing the package, you can use the CLI commands:

**Run the interactive client:**
```bash
weathermcp-client
```

**Run the server standalone:**
```bash
weathermcp-server
```

### Option 2: Using Python Modules Directly

**Run the interactive client:**
```bash
python -m weathermcp.client
```

**Run the server standalone:**
```bash
python -m weathermcp.server
```

### Using the Client

Once the client is running, ask natural language questions about the weather:

**Example queries:**
- "What's the weather in London?"
- "How's the weather in Tokyo, Japan?"
- "Tell me the temperature in New York"
- "Is it raining in Paris?"

**Commands:**
- `/prompts` — List all available prompts and their arguments
- `/prompt <name> "arg1" "arg2"` — Run a specific prompt (e.g., `/prompt compare_weather_prompt "London" "Paris"`)
- `exit` / `quit` / `q` — Exit the client

### Server Details

The server runs on stdio transport and can be integrated with other MCP clients.

## Project Structure

```
  py-weather-mcp/
  ├── src/
  │   └── weathermcp/
  │       ├── __init__.py    # Package initialization
  │       ├── client.py       # LangGraph client with Gemini AI integration
  │       └── server.py       # MCP server with weather tools and prompts
  ├── pyproject.toml         # Project dependencies and configuration
  ├── .env                   # Environment variables (not in version control)
  ├── .env.example          # Example environment file template
  ├── .gitignore            # Git ignore rules
  └── README.md             # This file
```

## How It Works

1. **MCP Server** (`weathermcp/server.py`): Provides a `get_weather` tool that fetches current weather data from OpenWeatherMap API
2. **MCP Client** (`weathermcp/client.py`):
   - Connects to the MCP server
   - Uses LangGraph to create a conversational agent
   - Integrates with Google's Gemini AI to understand natural language queries
   - Automatically calls the weather tool when needed
3. **MCP Prompts**: The server provides reusable prompt templates (e.g., `compare_weather_prompt`) that instruct the AI to perform structured tasks like comparing weather between two cities

## API Response Format

The weather tool returns data in the following format:

```json
{
  "location": "London",
  "weather": "clear sky",
  "temperature_celsius": 15,
  "feels_like_celsius": 14,
  "humidity": 72,
  "wind_speed_mps": 3.5
}
```

## Error Handling

The application handles various error scenarios:
- Invalid location names
- Authentication failures
- Network timeouts (10 second timeout)
- API rate limits
- Malformed API responses

## Security Notes

**Important:** Never commit your `.env` file to version control. The `.gitignore` file is configured to exclude it.

If you accidentally committed your API keys:
1. Rotate (regenerate) both API keys immediately:
   - [OpenWeatherMap API Keys](https://home.openweathermap.org/api_keys)
   - [Google Cloud Credentials](https://console.cloud.google.com/apis/credentials)
2. Update your `.env` file with the new keys

## Troubleshooting

**Issue:** "GOOGLE_API_KEY environment variable is not set"
- **Solution:** Make sure you created the `.env` file and added your Google API key

**Issue:** "Authentication failed. The API key is likely invalid or inactive."
- **Solution:** Verify your OpenWeatherMap API key is valid and active

**Issue:** "Could not find weather data for 'CityName'"
- **Solution:** Check the spelling of the city name. Try adding the country code (e.g., "London,uk")

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License.

## Acknowledgments

- [Model Context Protocol (MCP)](https://github.com/modelcontextprotocol)
- [OpenWeatherMap API](https://openweathermap.org/)
- [Google Gemini AI](https://ai.google.dev/)
- [LangChain](https://www.langchain.com/)
