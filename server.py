"""
FastMCP server bootstrap.
"""

from __future__ import annotations

import logging

from mcp.server.fastmcp import FastMCP

from mcp_app.tools import register_tools

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

mcp = FastMCP("Mrida")
register_tools(mcp)


def main() -> None:
    logger.info("=" * 60)
    logger.info("Mrida MCP Server | Modern Remote Data Agriculture")
    logger.info("=" * 60)
    logger.info("Tools available:")
    logger.info("  1. get_soil_data_tool")
    logger.info("  2. get_recommendations_tool")
    logger.info("  3. search_villages_tool")
    logger.info("  4. answer_soil_question_tool")
    logger.info("=" * 60)
    mcp.run()
