"""
utils/order_manager.py
───────────────────────
Manages mock order data per session.
In a production system this would query an actual database / ERP.
"""

import json
import random
import os
from datetime import datetime, timedelta
from typing import List, Dict

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)
ORDERS_FILE = os.path.join(DATA_DIR, "orders.json")

PRODUCTS = [
    {"name": "Wireless Earbuds Pro",    "img": "🎧", "price": 1999},
    {"name": "Running Shoes X2",        "img": "👟", "price": 3499},
    {"name": "Smart Watch Series 5",    "img": "⌚", "price": 7999},
    {"name": "Leather Wallet",          "img": "👜", "price": 1299},
    {"name": "Sunglasses UV400",        "img": "🕶️", "price": 1799},
    {"name": "Yoga Mat Premium",        "img": "🧘", "price": 999},
    {"name": "Coffee Maker Deluxe",     "img": "☕", "price": 3999},
    {"name": "Backpack 30L",            "img": "🎒", "price": 2499},
]

STATUSES = [
    {"label": "Delivered",        "color": "#1D9E75"},
    {"label": "Out for Delivery", "color": "#f59e0b"},
    {"label": "Shipped",          "color": "#3b82f6"},
    {"label": "Processing",       "color": "#8b5cf6"},
    {"label": "Cancelled",        "color": "#ef4444"},
]


class OrderManager:
    def _load(self) -> Dict:
        if os.path.exists(ORDERS_FILE):
            with open(ORDERS_FILE) as f:
                return json.load(f)
        return {}

    def _save(self, data: Dict):
        with open(ORDERS_FILE, "w") as f:
            json.dump(data, f, indent=2)

    def get_orders(self, session_id: str) -> List[Dict]:
        all_orders = self._load()
        if session_id not in all_orders:
            all_orders[session_id] = self._generate()
            self._save(all_orders)
        return all_orders[session_id]

    def _generate(self) -> List[Dict]:
        orders = []
        for i, product in enumerate(PRODUCTS):
            days_ago = random.randint(0, 30)
            order_date = datetime.now() - timedelta(days=days_ago)
            status = random.choice(STATUSES)
            order_id = f"SN-{random.randint(10000, 99999)}"
            orders.append({
                "id": order_id,
                "product": product["name"],
                "img": product["img"],
                "price": product["price"],
                "status": status["label"],
                "status_color": status["color"],
                "date": order_date.strftime("%d %b %Y"),
                "qty": random.randint(1, 3),
            })
        return orders
