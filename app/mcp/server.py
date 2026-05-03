from fastmcp import FastMCP

from app.config import get_settings
from app.dependencies import create_memory

settings = get_settings()
memory = create_memory(settings)

mcp = FastMCP("folk-mem-zero")


if __name__ == "__main__":
    mcp.run(transport="sse", host="0.0.0.0", port=settings.mcp_port)
