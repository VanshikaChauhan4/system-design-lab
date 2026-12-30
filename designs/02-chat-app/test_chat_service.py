from __future__ import annotations

import random
import unittest

from chat_service import ChatService, Phone, Receipt
from idempotency import IdempotencyConflict  # importable once chat_service has set up the paths


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def make_service(dedupe: bool = True) -> tuple[ChatService, FakeClock]:
    clock = FakeClock()
    service = ChatService({"chat-1": 0.0, "chat-2": -0.5}, clock, visibility_timeout=30.0,
                          dedupe_retries=dedupe)
    service.create("team", ["ana", "ben", "cat"])
    return service, clock


class SendTest(unittest.TestCase):
    def test_sequence_numbers_count_up_per_conversation(self) -> None:
        service, _ = make_service()
        service.create("dm", ["ana", "ben"])
        seqs = [service.send("ana", conv, "hi", f"id-{n}", "chat-1").seq
                for n, conv in enumerate(["team", "dm", "team", "team", "dm"])]
        self.assertEqual(seqs, [1, 1, 2, 3, 2])

    def test_the_timestamp_comes_from_the_senders_server_clock(self) -> None:
        service, clock = make_service()
        clock.now = 10.0
        first = service.send("ana", "team", "question", "q", "chat-1")
        clock.now = 10.1
        reply = service.send("ben", "team", "reply", "r", "chat-2")
        # 100 ms later in real time, yet stamped earlier: chat-2's clock is 500 ms behind.
        self.assertLess(reply.sent_at, first.sent_at)
        self.assertGreater(reply.seq, first.seq)

    def test_every_other_member_gets_one_notice(self) -> None:
        service, _ = make_service()
        service.send("ana", "team", "hi", "id-1", "chat-1")
        self.assertEqual({user: len(q) for user, q in service.inboxes.items()},
                         {"ana": 0, "ben": 1, "cat": 1})

    def test_only_members_can_send_or_read(self) -> None:
        service, _ = make_service()
        service.create("other", ["eve", "zed"])
        with self.assertRaises(PermissionError):
            service.send("eve", "team", "hi", "id-1", "chat-1")
        with self.assertRaises(PermissionError):
            service.history("eve", "team")
        self.assertEqual(service.history("ana", "team"), [])

    def test_unknown_conversation_or_server_is_an_error(self) -> None:
        service, _ = make_service()
        with self.assertRaises(KeyError):
            service.send("ana", "nope", "hi", "id-1", "chat-1")
        with self.assertRaises(KeyError):
            service.send("ana", "team", "hi", "id-1", "chat-9")

    def test_bad_conversations_and_settings_are_rejected(self) -> None:
        service, _ = make_service()
        for members in (["ana"], ["ana", "ana"]):
            with self.assertRaises(ValueError):
                service.create("new", members)
        with self.assertRaises(ValueError):
            service.create("team", ["ana", "ben"])
        with self.assertRaises(ValueError):
            ChatService({}, FakeClock())


class RetryTest(unittest.TestCase):
    def test_a_resend_returns_the_original_and_stores_nothing(self) -> None:
        service, clock = make_service()
        first = service.send("ana", "team", "hi", "id-1", "chat-1")
        clock.now += 5
        again = service.send("ana", "team", "hi", "id-1", "chat-1")
        self.assertEqual(again, first)
        self.assertEqual(len(service.history("ana", "team")), 1)
        self.assertEqual(len(service.inboxes["ben"]), 1)  # no second notice either

    def test_two_senders_may_pick_the_same_id(self) -> None:
        service, _ = make_service()
        service.send("ana", "team", "hi", "id-1", "chat-1")
        service.send("ben", "team", "hi", "id-1", "chat-1")
        self.assertEqual(len(service.history("ana", "team")), 2)

    def test_a_slash_in_a_name_cannot_make_two_sends_share_a_key(self) -> None:
        # Joined with "/", both sends below would be "a/b/c/m1", and the second would be lost.
        service, _ = make_service()
        service.create("a/b", ["c", "x"])
        service.create("a", ["b/c", "x"])
        service.send("c", "a/b", "hello", "m1", "chat-1")
        message = service.send("b/c", "a", "hello", "m1", "chat-1")
        self.assertEqual((message.conversation, message.sender), ("a", "b/c"))
        self.assertEqual(len(service.history("x", "a")), 1)
        self.assertEqual(len(service.history("x", "a/b")), 1)

    def test_the_same_id_with_different_text_is_refused(self) -> None:
        service, _ = make_service()
        service.send("ana", "team", "hi", "id-1", "chat-1")
        with self.assertRaises(IdempotencyConflict):
            service.send("ana", "team", "bye", "id-1", "chat-1")

    def test_without_deduplication_a_resend_is_a_duplicate(self) -> None:
        service, _ = make_service(dedupe=False)
        service.send("ana", "team", "hi", "id-1", "chat-1")
        service.send("ana", "team", "hi", "id-1", "chat-1")
        self.assertEqual(len(service.history("ana", "team")), 2)


class PhoneTest(unittest.TestCase):
    def test_a_phone_shows_its_own_and_others_messages_in_order(self) -> None:
        service, _ = make_service()
        ana, ben = Phone(service, "ana"), Phone(service, "ben")
        ana.send("team", "one", "a1", "chat-1")
        ben.send("team", "two", "b1", "chat-1")
        ana.sync()
        self.assertEqual([m.text for m in ana.shown["team"]], ["one", "two"])
        self.assertEqual(len(service.inboxes["ana"]), 0)  # acked

    def test_a_user_in_no_conversation_syncs_to_an_empty_screen(self) -> None:
        service, _ = make_service()
        dan = Phone(service, "dan")
        dan.sync()  # no inbox yet: nothing to show, not a KeyError
        self.assertEqual((dan.shown, dan.notices), ({}, 0))
        self.assertNotIn("dan", service.inboxes)  # syncing must not create one
        service.create("dm", ["ana", "dan"])
        service.send("ana", "dm", "welcome", "a1", "chat-1")
        dan.sync()
        self.assertEqual([m.text for m in dan.shown["dm"]], ["welcome"])

    def test_an_offline_phone_catches_up_with_one_log_read(self) -> None:
        service, _ = make_service()
        for n in range(50):
            service.send("ana", "team", f"m{n}", f"id-{n}", "chat-1")
        ben = Phone(service, "ben")
        ben.sync()
        self.assertEqual(len(ben.shown["team"]), 50)
        self.assertEqual((ben.log_reads, ben.stale_notices), (1, 49))

    def test_a_crash_before_the_ack_redelivers_and_nothing_shows_twice(self) -> None:
        service, clock = make_service()
        service.send("ana", "team", "one", "a1", "chat-1")
        ben = Phone(service, "ben")
        ben.sync(crashes=lambda: True)  # saw message 1, died before acking it
        service.send("ana", "team", "two", "a2", "chat-1")
        ben.sync()  # notice 2 arrives first: notice 1 is still hidden
        clock.now += 31  # past the visibility timeout
        ben.sync()  # now notice 1 comes back, after notice 2
        self.assertEqual([m.seq for m in ben.shown["team"]], [1, 2])
        self.assertEqual((ben.notices, ben.stale_notices), (3, 1))  # notice 1 came twice
        self.assertEqual(len(service.inboxes["ben"]), 0)

    def test_any_crashes_and_timing_end_with_every_phone_matching_the_log(self) -> None:
        # The property the design exists for, under random crashes, syncs and senders.
        for seed in range(20):
            rng = random.Random(seed)
            service, clock = make_service()
            phones = {user: Phone(service, user) for user in ("ana", "ben", "cat")}
            for n in range(60):
                clock.now += rng.uniform(0, 20)
                phones[rng.choice(list(phones))].send("team", f"m{n}", f"id-{n}", "chat-1")
                for phone in phones.values():
                    if rng.random() < 0.5:
                        phone.sync(crashes=lambda: rng.random() < 0.3)
            clock.now += 31
            for user, phone in phones.items():
                phone.sync()
                with self.subTest(seed=seed, user=user):
                    self.assertEqual(phone.shown["team"], service.history(user, "team"))
                    self.assertEqual(len(service.inboxes[user]), 0)

    def test_negative_after_seq_raises(self) -> None:
        service, _ = make_service()
        service.send("ana", "team", "hello", "m1", "chat-1")
        with self.assertRaises(ValueError):
            service.history("ana", "team", after_seq=-1)

    def test_history_rejects_non_whole_after_seq(self) -> None:
        # True is 1 as an int, and 0.5 / NaN fail as slice indices: none of
        # them is a position in the log, so each is rejected up front instead
        # of silently skipping a message or leaking a TypeError.
        service, _ = make_service()
        service.send("ana", "team", "hello", "m1", "chat-1")
        for bad in (True, 0.5, float("nan"), float("inf")):
            with self.subTest(after_seq=bad), self.assertRaises(ValueError):
                service.history("ana", "team", after_seq=bad)
        self.assertEqual([m.text for m in service.history("ana", "team", after_seq=0)],
                         ["hello"])

    def test_bad_visibility_timeout_rejected_at_construction(self) -> None:
        for bad in (float("nan"), float("inf"), 0, -1):
            with self.subTest(visibility_timeout=bad), self.assertRaises(ValueError):
                ChatService({"chat-1": 0.0}, FakeClock(), visibility_timeout=bad)


class ReceiptTest(unittest.TestCase):
    def test_group_receipts_are_per_recipient_and_read_is_explicit(self) -> None:
        service, _ = make_service()
        ana, ben, cat = (Phone(service, user) for user in ("ana", "ben", "cat"))
        message = ana.send("team", "hi", "m1", "chat-1")
        self.assertEqual(service.receipts("ana", "team", message.seq),
                         {"ben": Receipt.SENT, "cat": Receipt.SENT})
        ben.sync()
        self.assertEqual(service.receipts("ana", "team", 1),
                         {"ben": Receipt.DELIVERED, "cat": Receipt.SENT})
        with self.assertRaises(ValueError):
            cat.mark_read("team", 1)
        ben.mark_read("team", 1)
        cat.sync()
        self.assertEqual(service.receipts("ana", "team", 1),
                         {"ben": Receipt.READ, "cat": Receipt.DELIVERED})

    def test_duplicate_out_of_order_and_retried_send_never_regress(self) -> None:
        service, _ = make_service()
        service.create("dm", ["ana", "ben"])
        msg = service.send("ana", "dm", "hi", "m1", "chat-1")
        service.record_receipt("ben", "dm", msg.seq, Receipt.READ)
        for state in (Receipt.READ, Receipt.DELIVERED, Receipt.DELIVERED):
            service.record_receipt("ben", "dm", msg.seq, state)
        self.assertEqual(service.send("ana", "dm", "hi", "m1", "chat-1"), msg)
        self.assertEqual(service.receipts("ana", "dm", 1), {"ben": Receipt.READ})
        service.send("ana", "dm", "next", "m2", "chat-1")
        self.assertEqual(service.receipts("ana", "dm", 2), {"ben": Receipt.SENT})

    def test_two_phones_share_user_receipt_but_keep_their_own_screen(self) -> None:
        service, _ = make_service()
        service.send("ana", "team", "hi", "m1", "chat-1")
        first, second = Phone(service, "ben"), Phone(service, "ben")
        first.sync()
        self.assertEqual(len(service.inboxes["ben"]), 0)
        first.mark_read("team", 1)
        second.open_chat("team")
        self.assertEqual(second.shown["team"], first.shown["team"])
        self.assertEqual(service.receipts("ana", "team", 1)["ben"], Receipt.READ)

    def test_crash_and_redelivery_do_not_reset_read(self) -> None:
        service, clock = make_service()
        service.send("ana", "team", "hi", "m1", "chat-1")
        first, second = Phone(service, "ben"), Phone(service, "ben")
        first.sync(crashes=lambda: True)
        first.mark_read("team", 1)
        clock.now += 31
        second.sync()
        self.assertEqual(service.receipts("ana", "team", 1)["ben"], Receipt.READ)

    def test_membership_invalid_sequence_and_sender_are_rejected(self) -> None:
        service, _ = make_service()
        service.send("ana", "team", "hi", "m1", "chat-1")
        with self.assertRaises(PermissionError):
            service.record_receipt("eve", "team", 1, Receipt.READ)
        with self.assertRaises(PermissionError):
            service.receipts("eve", "team", 1)
        with self.assertRaises(ValueError):
            service.record_receipt("ana", "team", 1, Receipt.READ)
        for seq in (0, -1, 2, True, 1.0):
            with self.subTest(seq=seq), self.assertRaises(ValueError):
                service.record_receipt("ben", "team", seq, Receipt.READ)
            with self.subTest(seq=seq), self.assertRaises(ValueError):
                service.receipts("ana", "team", seq)
        for state in (Receipt.SENT, 2, "READ"):
            with self.subTest(state=state), self.assertRaises(ValueError):
                service.record_receipt("ben", "team", 1, state)
        self.assertEqual(service.receipts("ana", "team", 1),
                         {"ben": Receipt.SENT, "cat": Receipt.SENT})

    def test_receipts_are_isolated_between_conversations(self) -> None:
        service, _ = make_service()
        service.create("dm", ["ana", "ben"])
        for conv in ("dm", "team"):
            service.send("ana", conv, "hi", "m1", "chat-1")
        service.record_receipt("ben", "dm", 1, Receipt.READ)
        self.assertEqual(service.receipts("ana", "team", 1)["ben"], Receipt.SENT)


class PresenceTest(unittest.TestCase):
    def test_two_devices_expire_independently_and_can_reconnect(self) -> None:
        clock = FakeClock()
        service = ChatService({"chat-1": 0.0}, clock, presence_timeout=10.0)
        service.create("dm", ["ana", "ben"])
        first, second = Phone(service, "ben"), Phone(service, "ben")
        self.assertFalse(service.is_online("ana", "dm", "ben"))
        first.heartbeat()
        clock.now = 5.0
        second.heartbeat()
        clock.now = 10.0
        self.assertTrue(service.is_online("ana", "dm", "ben"))
        clock.now = 14.999
        self.assertTrue(service.is_online("ana", "dm", "ben"))
        clock.now = 15.0
        self.assertFalse(service.is_online("ana", "dm", "ben"))
        first.heartbeat()
        self.assertTrue(service.is_online("ana", "dm", "ben"))

    def test_presence_is_scoped_to_shared_conversation(self) -> None:
        service, _ = make_service()
        service.create("other", ["ana", "eve"])
        Phone(service, "ben").heartbeat()
        with self.assertRaises(PermissionError):
            service.is_online("eve", "team", "ben")
        with self.assertRaises(PermissionError):
            service.is_online("ana", "other", "ben")
        with self.assertRaises(PermissionError):
            Phone(service, "unknown").heartbeat()
        self.assertFalse(service.is_online("ana", "other", "eve"))

    def test_invalid_timeout_and_device_id(self) -> None:
        for bad in (0, -1, float("inf"), float("nan")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ChatService({"chat-1": 0.0}, FakeClock(), presence_timeout=bad)
        service, _ = make_service()
        with self.assertRaises(ValueError):
            service.heartbeat("ben", "")


if __name__ == "__main__":
    unittest.main()
