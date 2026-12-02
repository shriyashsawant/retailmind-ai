"""Day 21 tools: order status and inventory lookups over Online Retail data."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd
from langchain_core.tools import tool

from ..config import ONLINE_RETAIL_FILE


@lru_cache(maxsize=4)
def load_online_retail(path: str = ONLINE_RETAIL_FILE) -> pd.DataFrame:
    """Load the Online Retail dataset from CSV."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Online Retail data not found at {file_path}. "
            "Place the Online Retail II CSV at this path."
        )
    df = pd.read_csv(file_path)
    df.columns = [str(col).strip() for col in df.columns]
    return df


def _normalize_id(value) -> str:
    return str(value or "").strip().upper()


def _format_money(value) -> str:
    try:
        return f"${float(value):.2f}"
    except (TypeError, ValueError):
        return str(value)


def check_order_status_data(invoice_no: str, path: str = ONLINE_RETAIL_FILE) -> dict:
    """Look up an order/invoice in Online Retail data."""
    invoice_no = _normalize_id(invoice_no)
    if not invoice_no:
        return {"ok": False, "message": "Order/invoice number is required."}

    df = load_online_retail(str(path))
    matches = df[df["InvoiceNo"].astype(str).str.upper() == invoice_no]
    if matches.empty:
        return {
            "ok": False,
            "invoice_no": invoice_no,
            "message": f"No order found for invoice '{invoice_no}'.",
        }

    items = []
    total = 0.0
    for _, row in matches.iterrows():
        qty = float(row.get("Quantity", 0) or 0)
        price = float(row.get("UnitPrice", 0) or 0)
        line_total = qty * price
        total += line_total
        items.append(
            {
                "stock_code": str(row.get("StockCode", "")),
                "description": str(row.get("Description", "")),
                "quantity": int(qty),
                "unit_price": _format_money(price),
            }
        )

    first = matches.iloc[0]
    cancelled = invoice_no.startswith("C")
    status = "cancelled" if cancelled else "completed"
    return {
        "ok": True,
        "invoice_no": invoice_no,
        "status": status,
        "invoice_date": str(first.get("InvoiceDate", "")),
        "customer_id": str(first.get("CustomerID", "")),
        "country": str(first.get("Country", "")),
        "item_count": len(items),
        "total": _format_money(total),
        "items": items,
    }


def check_inventory_data(stock_code: str, path: str = ONLINE_RETAIL_FILE) -> dict:
    """Look up inventory/sales summary for a stock code."""
    stock_code = _normalize_id(stock_code)
    if not stock_code:
        return {"ok": False, "message": "Stock code is required."}

    df = load_online_retail(str(path))
    matches = df[df["StockCode"].astype(str).str.upper() == stock_code]
    if matches.empty:
        return {
            "ok": False,
            "stock_code": stock_code,
            "message": f"No inventory records found for stock code '{stock_code}'.",
        }

    qty = pd.to_numeric(matches["Quantity"], errors="coerce").fillna(0)
    sold_units = int(qty[qty > 0].sum())
    returned_units = int((-qty[qty < 0]).sum())
    net_units = int(qty.sum())
    latest = matches.iloc[-1]
    return {
        "ok": True,
        "stock_code": stock_code,
        "description": str(latest.get("Description", "")),
        "transactions": int(len(matches)),
        "sold_units": sold_units,
        "returned_units": returned_units,
        "net_units": net_units,
        "last_seen_date": str(latest.get("InvoiceDate", "")),
        "last_unit_price": _format_money(latest.get("UnitPrice", "")),
        "inventory_signal": "in stock movement" if net_units > 0 else "no positive net stock movement",
    }


def make_retail_tools(path: str = ONLINE_RETAIL_FILE):
    """Create LangChain tools bound to a dataset path."""

    @tool("check_order_status")
    def check_order_status(invoice_no: str) -> str:
        """Check order status by invoice number (e.g., 536365, C536379). Use this when the user asks about an order, invoice, purchase, or cancellation status."""
        result = check_order_status_data(invoice_no, path=path)
        if not result.get("ok"):
            return result.get("message", "Order not found.")
        lines = [
            f"Invoice {result['invoice_no']}: {result['status']}",
            f"Date: {result['invoice_date']}",
            f"Customer: {result['customer_id']} | Country: {result['country']}",
            f"Items: {result['item_count']} | Total: {result['total']}",
        ]
        for item in result["items"][:5]:
            lines.append(
                f"- {item['stock_code']} {item['description']} x{item['quantity']} @ {item['unit_price']}"
            )
        return "\n".join(lines)

    @tool("check_inventory")
    def check_inventory(stock_code: str) -> str:
        """Check inventory/product movement by stock code (e.g., 85123A, 22727). Use this when the user asks about stock, inventory, availability, or product movement for a stock code."""
        result = check_inventory_data(stock_code, path=path)
        if not result.get("ok"):
            return result.get("message", "Inventory not found.")
        return (
            f"Stock {result['stock_code']}: {result['description']}\n"
            f"Transactions: {result['transactions']}\n"
            f"Sold units: {result['sold_units']} | Returned units: {result['returned_units']} | Net units: {result['net_units']}\n"
            f"Last seen: {result['last_seen_date']} | Last unit price: {result['last_unit_price']}\n"
            f"Signal: {result['inventory_signal']}"
        )

    return [check_order_status, check_inventory]
