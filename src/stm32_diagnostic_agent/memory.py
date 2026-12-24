"""Explicit, task-scoped long-term memory. No model-controlled namespace."""

from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

CONFIRMED = frozenset({"verified", "human_confirmed"})


def now():
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class MemoryAccess:
    context: object
    authorize: object

    def require(self):
        if not self.authorize(self.context):
            raise PermissionError("memory_access_denied")

    def namespace(self, device=False):
        self.require()
        context = self.context
        if device:
            if not context.device_id:
                raise PermissionError("memory_device_required")
            return ("users", context.user_id, "devices", context.device_id, "memories")
        return ("users", context.user_id, "preferences")


class MemoryService:
    """All operations bind namespace to the authenticated task context."""

    def __init__(self, store, access: MemoryAccess):
        self.store, self.access = store, access

    @staticmethod
    def _content(content):
        if not isinstance(content, str) or not content.strip() or len(content) > 2000:
            raise ValueError("invalid_memory_content")
        return content.strip()

    def _record(self, key, kind, content, verification, *, device, previous=None, status="active"):
        timestamp = now()
        context = self.access.context
        return {
            "memory_id": key, "user_id": context.user_id,
            "device_id": context.device_id if device else None,
            "memory_type": kind, "content": self._content(content),
            "source_task_id": context.task_id, "verification_status": verification,
            "status": status, "created_at": previous["created_at"] if previous else timestamp,
            "updated_at": timestamp,
        }

    def _matches(self, item, kind, *, device, key=None):
        context = self.access.context
        value = item.value
        return (
            value.get("memory_id") == item.key and (key is None or item.key == key)
            and value.get("user_id") == context.user_id
            and value.get("device_id") == (context.device_id if device else None)
            and value.get("memory_type") == kind
        )

    def get_report_language(self):
        namespace = self.access.namespace()
        item = self.store.get(namespace, "report_language")
        if (item and self._matches(item, "preference", device=False, key="report_language")
                and item.value.get("status") == "active" and item.value.get("verification_status") in CONFIRMED):
            return item.value
        return None

    def set_report_language(self, language):
        namespace = self.access.namespace()
        previous = self.store.get(namespace, "report_language")
        record = self._record("report_language", "preference", language, "human_confirmed",
                              device=False, previous=previous.value if previous else None)
        self.store.put(namespace, "report_language", record)
        return record

    def verified_experiences(self):
        namespace = self.access.namespace(device=True)
        items = self.store.search(namespace, limit=20)
        return [item.value for item in items if item.namespace == namespace
                and self._matches(item, "fault_experience", device=True)
                and item.value.get("verification_status") in CONFIRMED and item.value.get("status") == "active"]

    def save_confirmed_experience(self, content, verification_status):
        namespace = self.access.namespace(device=True)
        if verification_status not in CONFIRMED:
            raise ValueError("confirmation_required")
        key = uuid4().hex
        record = self._record(key, "fault_experience", content, verification_status, device=True)
        self.store.put(namespace, key, record)
        return record

    def update_experience(self, memory_id, content, verification_status, *, status="active"):
        namespace = self.access.namespace(device=True)
        if verification_status not in CONFIRMED or status not in {"active", "inactive"}:
            raise ValueError("invalid_memory_update")
        item = self.store.get(namespace, memory_id)
        if item is None or not self._matches(item, "fault_experience", device=True, key=memory_id):
            raise KeyError("memory_not_found")
        record = self._record(memory_id, "fault_experience", content, verification_status,
                              device=True, previous=item.value, status=status)
        self.store.put(namespace, memory_id, record)
        return record

    def delete_memory(self, memory_id):
        device = memory_id != "report_language"
        namespace = self.access.namespace(device=device)
        item = self.store.get(namespace, memory_id)
        if item is None or not self._matches(item, "fault_experience" if device else "preference",
                                              device=device, key=memory_id):
            raise KeyError("memory_not_found")
        self.store.delete(namespace, memory_id)

    def references(self):
        language = self.get_report_language()
        experiences = self.verified_experiences() if self.access.context.device_id else []
        return {
            "report_language": language["content"] if language else None,
            "history": [record["content"] for record in experiences[:5]],
        }
