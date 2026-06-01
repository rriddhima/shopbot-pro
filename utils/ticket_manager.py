"""
utils/ticket_manager.py
────────────────────────
Support ticket CRUD backed by a local JSON file.
"""

import json
import os
import random
from datetime import datetime
from typing import Dict, List, Optional

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)
TICKETS_FILE = os.path.join(DATA_DIR, "tickets.json")


class TicketManager:
    def _load(self) -> Dict:
        if os.path.exists(TICKETS_FILE):
            with open(TICKETS_FILE) as f:
                return json.load(f)
        return {}

    def _save(self, data: Dict):
        with open(TICKETS_FILE, "w") as f:
            json.dump(data, f, indent=2)

    def create(self, email: str, issue: str, session_id: str) -> Dict:
        all_tickets = self._load()
        ticket_id = f"TKT-{random.randint(10000, 99999)}"
        ticket = {
            "id": ticket_id,
            "email": email,
            "issue": issue,
            "status": "Open",
            "session_id": session_id,
            "created_at": datetime.now().isoformat(),
        }
        all_tickets[ticket_id] = ticket
        self._save(all_tickets)
        return ticket

    def get_all(self) -> List[Dict]:
        return list(self._load().values())

    def get(self, ticket_id: str) -> Optional[Dict]:
        return self._load().get(ticket_id)

    def close(self, ticket_id: str) -> bool:
        all_tickets = self._load()
        if ticket_id not in all_tickets:
            return False
        all_tickets[ticket_id]["status"] = "Closed"
        all_tickets[ticket_id]["closed_at"] = datetime.now().isoformat()
        self._save(all_tickets)
        return True
