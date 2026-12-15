import logging
import sys
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

logging.basicConfig(level=logging.INFO, stream=sys.stderr)
logger = logging.getLogger("business-mcp")

server = MCPServer(
    "BusinessOperations",
    instructions="Business tools for order lookup, invoice totals, and inventory alerts.",
)

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)

ORDERS: dict[str, dict] = {
    "ORD-1001": {
        "customer": "Acme Retail",
        "status": "shipped",
        "items": [{"sku": "SKU-42", "qty": 3, "unit_price": 45.00}],
    },
    "ORD-1002": {
        "customer": "Northwind Supply",
        "status": "processing",
        "items": [{"sku": "SKU-99", "qty": 10, "unit_price": 19.50}],
    },
}

INVENTORY: dict[str, int] = {
    "SKU-42": 24,
    "SKU-99": 4,
}


def _find_order(order_id: str) -> dict:
    key = order_id.strip().upper()
    order = ORDERS.get(key)
    if not order:
        raise ToolError(f"Order '{order_id}' was not found.")
    return {"order_id": key, **order}


@server.tool(annotations=READ_ONLY)
def get_order_status(order_id: str) -> dict:
    """Look up a customer order by order ID (for example, ORD-1001)."""
    logger.info("Fetching order status for %s", order_id)
    return _find_order(order_id)


@server.tool(annotations=READ_ONLY)
def calculate_order_invoice(order_id: str, tax_rate: float = 0.18) -> dict:
    """Calculate subtotal, tax, and total for an existing order."""
    if tax_rate < 0:
        raise ToolError("tax_rate must be non-negative.")

    order = _find_order(order_id)
    subtotal = sum(item["qty"] * item["unit_price"] for item in order["items"])
    tax_amount = round(subtotal * tax_rate, 2)
    total = round(subtotal + tax_amount, 2)
    return {
        "order_id": order["order_id"],
        "customer": order["customer"],
        "subtotal": round(subtotal, 2),
        "tax_rate": tax_rate,
        "tax_amount": tax_amount,
        "total": total,
    }


@server.tool(annotations=READ_ONLY)
def list_low_stock_skus(threshold: int = 10) -> list[dict]:
    """List SKUs whose stock quantity is at or below threshold."""
    return [
        {"sku": sku, "stock": qty}
        for sku, qty in INVENTORY.items()
        if qty <= threshold
    ]


if __name__ == "__main__":
    server.run(transport="stdio")
