"""Design a chat app, end to end: ordered conversations, safe retries, at-least-once delivery.

SIMULATION: the servers are one object, the network is method calls, and time is a number the
caller moves forward. What's real is the logic, and two chapters are imported unchanged:

    send:    phone -> its connection server -> conversation log (the sequence number is set here)
             retries are deduplicated by client_message_id (chapter 13)
    deliver: one small notice per member -> that member's delivery queue (chapter 06)
             the phone reads the notice, then the log, and only then acks the notice

Terms used below:
    sequence number - a message's position in its conversation: 1, 2, 3... Assigned in ONE
                      place, so every member sees the same order.
    notice          - "conversation C has message N". A doorbell, not the message: the
                      conversation log is the only source of truth.
    client_message_id - an ID the phone picks for each message, reused on every resend.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from enum import IntEnum
from itertools import count
from pathlib import Path
from typing import Callable

# Import the chapters, never copy them. Their folders aren't packages (names start with
# digits), so each one goes on the import path. parents[2] is the repo root.
REPO = Path(__file__).resolve().parents[2]
for chapter in ("06-message-queue", "13-idempotency-and-retries"):
    sys.path.insert(0, str(REPO / chapter))
from idempotency import IdempotencyStore  # noqa: E402
from message_queue import Queue  # noqa: E402

Clock = Callable[[], float]


@dataclass(frozen=True)
class ChatMessage:
    conversation: str
    seq: int  # the order. Every member sees message 7 after message 6, always.
    sender: str
    text: str
    sent_at: float  # the sender's server clock. Looks like an order; isn't one (see the demo)


class Receipt(IntEnum):
    """Ordered states: a read proves delivery, and retries cannot undo either."""

    SENT = 0
    DELIVERED = 1
    READ = 2


class ChatService:
    """Conversation logs, delivery queues, retry deduplication, receipts and presence."""

    def __init__(self, server_clock_offsets: dict[str, float], clock: Clock,
                 visibility_timeout: float = 30.0, dedupe_retries: bool = True,
                 presence_timeout: float = 60.0) -> None:
        if not server_clock_offsets:
            raise ValueError("need at least one connection server")
        if not math.isfinite(visibility_timeout) or visibility_timeout <= 0:
            raise ValueError(
                f"visibility_timeout must be finite and > 0, got {visibility_timeout}")
        if not math.isfinite(presence_timeout) or presence_timeout <= 0:
            raise ValueError("presence_timeout must be finite and > 0")
        self._presence_timeout = presence_timeout
        # Each connection server's clock is off by a little; offsets model that drift.
        self._offsets = dict(server_clock_offsets)
        self._clock = clock
        self._visibility_timeout = visibility_timeout
        self.dedupe_retries = dedupe_retries  # False only to show the demo's duplicates
        # A day is far longer than any phone keeps retrying one message.
        self._retries = IdempotencyStore(ttl_seconds=24 * 3600, clock=clock)
        self._members: dict[str, list[str]] = {}
        self._logs: dict[str, list[ChatMessage]] = {}  # message with seq n is at index n - 1
        self.inboxes: dict[str, Queue] = {}
        self._receipts: dict[tuple[str, int, str], Receipt] = {}
        # Each device has its own deadline: one silent phone must not hide another.
        self._heartbeats: dict[str, dict[str, float]] = {}

    def create(self, conversation: str, members: list[str]) -> None:
        if conversation in self._members:
            raise ValueError(f"conversation {conversation!r} already exists")
        if len(set(members)) != len(members) or len(members) < 2:
            raise ValueError("a conversation needs at least 2 distinct members")
        self._members[conversation], self._logs[conversation] = list(members), []
        for user in members:
            if user not in self.inboxes:
                self.inboxes[user] = Queue(f"inbox-{user}", self._visibility_timeout,
                                           clock=self._clock)

    def _check_member(self, user: str, conversation: str) -> None:
        if conversation not in self._members:
            raise KeyError(f"no conversation {conversation!r}")
        if user not in self._members[conversation]:
            raise PermissionError(f"{user} is not in {conversation!r}")

    def send(self, sender: str, conversation: str, text: str, client_message_id: str,
             via: str) -> ChatMessage:
        """Post a message. A resend with the same client_message_id returns the original."""
        self._check_member(sender, conversation)
        if via not in self._offsets:
            raise KeyError(f"no connection server {via!r}")
        if not self.dedupe_retries:
            return self._append(sender, conversation, text, via)
        # The key includes the sender: two phones may well pick the same ID. json.dumps
        # quotes each part, so names containing "/" can't run together into one key.
        key = json.dumps([conversation, sender, client_message_id])
        return self._retries.handle(key, {"text": text},
                                    lambda: self._append(sender, conversation, text, via))

    def _append(self, sender: str, conversation: str, text: str, via: str) -> ChatMessage:
        log = self._logs[conversation]
        # The ONE place this conversation's order is decided. In production this counter
        # lives on whichever server owns the conversation, so it is never assigned twice.
        message = ChatMessage(conversation, len(log) + 1, sender, text,
                              self._clock() + self._offsets[via])
        log.append(message)
        for user in self._members[conversation]:
            if user != sender:
                # Fan out a tiny notice, not the message: one copy of the text, in the log.
                self.inboxes[user].send("", message_id=f"{conversation}#{message.seq}")
        return message

    def history(self, user: str, conversation: str, after_seq: int = 0) -> list[ChatMessage]:
        """Messages after `after_seq`, in order. How a phone catches up after any gap."""
        if not isinstance(after_seq, int) or isinstance(after_seq, bool) or after_seq < 0:
            raise ValueError(f"after_seq must be a whole number >= 0, got {after_seq}")
        self._check_member(user, conversation)
        return self._logs[conversation][after_seq:]

    def _message(self, user: str, conversation: str, seq: int) -> ChatMessage:
        self._check_member(user, conversation)
        log = self._logs[conversation]
        if type(seq) is not int or not 1 <= seq <= len(log):
            raise ValueError("seq must refer to an existing message")
        return log[seq - 1]

    def record_receipt(self, user: str, conversation: str, seq: int, state: Receipt) -> None:
        """A recipient reports delivery or reading; the update is a monotonic maximum."""
        message = self._message(user, conversation, seq)
        if user == message.sender:
            raise ValueError("the sender is not a recipient of their own message")
        if not isinstance(state, Receipt) or state not in (Receipt.DELIVERED, Receipt.READ):
            raise ValueError("receipt must be DELIVERED or READ")
        key = (conversation, seq, user)
        self._receipts[key] = max(self._receipts.get(key, Receipt.SENT), state)

    def receipts(self, user: str, conversation: str, seq: int) -> dict[str, Receipt]:
        """Members may see each recipient's state; SENT is the implicit initial state."""
        message = self._message(user, conversation, seq)
        return {member: self._receipts.get((conversation, seq, member), Receipt.SENT)
                for member in self._members[conversation] if member != message.sender}

    def heartbeat(self, user: str, device: str) -> None:
        """Record a heartbeat for a known user's individual device, using server time."""
        if user not in self.inboxes:
            raise PermissionError(f"{user} has no conversations")
        if not isinstance(device, str) or not device:
            raise ValueError("device must be a non-empty ID")
        self._heartbeats.setdefault(user, {})[device] = self._clock()

    def is_online(self, viewer: str, conversation: str, user: str) -> bool:
        """Presence is visible only to members; any live device makes a user online."""
        self._check_member(viewer, conversation)
        self._check_member(user, conversation)
        devices = self._heartbeats.get(user, {})
        now = self._clock()
        for device, seen in list(devices.items()):
            if now - seen >= self._presence_timeout:
                del devices[device]
        return bool(devices)


class Phone:
    """One user's device: shows every message exactly once, in order, whatever the queue does."""

    _device_ids = count()

    def __init__(self, service: ChatService, user: str, device: str | None = None) -> None:
        self._service = service
        self.device = device if device is not None else f"phone-{next(self._device_ids)}"
        self.user = user
        self.shown: dict[str, list[ChatMessage]] = {}  # conversation -> messages on screen
        self.notices = 0  # notices handled, redeliveries included
        self.stale_notices = 0  # notices for messages already on screen (dropped)
        self.log_reads = 0

    def send(self, conversation: str, text: str, client_message_id: str,
             via: str) -> ChatMessage:
        message = self._service.send(self.user, conversation, text, client_message_id, via)
        self._catch_up(conversation, message.seq)  # your own message gets no notice
        return message

    def sync(self, crashes: Callable[[], bool] = lambda: False) -> None:
        """Handle every visible notice. `crashes()` True: the phone dies before acking."""
        # A user gets an inbox when they join their first conversation. Before that there is
        # nothing to show, and syncing must not create one: anyone could fill memory that way.
        inbox = self._service.inboxes.get(self.user)
        if inbox is None:
            return
        while (notice := inbox.receive()) is not None:
            self.notices += 1
            conversation, seq = notice.id.rsplit("#", 1)
            if not self._catch_up(conversation, int(seq)):
                # Redelivered, or covered by an earlier log read: at-least-once in action.
                self.stale_notices += 1
            if crashes():
                return  # dead before the ack: the queue hands this notice out again later
            inbox.delete(notice.receipt)  # ack only once the messages are saved on the phone

    def heartbeat(self) -> None:
        self._service.heartbeat(self.user, self.device)

    def open_chat(self, conversation: str) -> None:
        """A second phone can read history even if another phone acked the shared notice."""
        self._catch_up(conversation, None)

    def mark_read(self, conversation: str, seq: int) -> None:
        """Reading is explicit, not implied by background delivery."""
        screen = self.shown.get(conversation, [])
        if type(seq) is not int or not 1 <= seq <= len(screen):
            raise ValueError("the message must be on this phone before it can be read")
        self._service.record_receipt(self.user, conversation, seq, Receipt.READ)

    def _catch_up(self, conversation: str, seq: int | None) -> bool:
        """Fetch missing messages, or explicitly refresh from the conversation log."""
        screen = self.shown.get(conversation, [])
        if seq is not None and seq <= len(screen):
            return False
        # Read the log from the last message shown, not just message `seq`: that also fills
        # any gap left by a notice that's delayed, redelivered later or out of order.
        new = self._service.history(self.user, conversation, after_seq=len(screen))
        screen += new
        self.shown[conversation] = screen
        self.log_reads += 1
        for message in new:
            if message.sender != self.user:
                self._service.record_receipt(
                    self.user, conversation, message.seq, Receipt.DELIVERED)
        return bool(new)
