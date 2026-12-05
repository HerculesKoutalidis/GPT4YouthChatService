"""Clean-up job: run with  python tests/test_retention.py  (temporary database, no email)."""
import os
import sys
import tempfile
import time

os.environ["GPT4YOUTH_DB_PATH"] = os.path.join(tempfile.mkdtemp(), "t.db")
os.environ["GPT4YOUTH_ADMINS"] = "boss@example.org"
for _k in ("GPT4YOUTH_KC_CLIENT_ID", "GPT4YOUTH_KC_CLIENT_SECRET"):  # never the real Keycloak
    os.environ.pop(_k, None)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "ui"))

import access_store as access  # noqa: E402
import chat_store as store  # noqa: E402
import retention as r  # noqa: E402

NOW = time.time()
DAY = r.DAY


def ago(days):
    return NOW - days * DAY


def names(table="users"):
    with store._connect() as c:
        return {x["user_id"] for x in c.execute(f"SELECT user_id FROM {table}")}


def main():
    store.init_db()
    access.init_access()
    with store._connect() as c:
        c.execute("CREATE TABLE feedback (id INTEGER PRIMARY KEY, conversation_id TEXT, seq INTEGER, "
                  "user_id TEXT, rating INTEGER)")
        for u, seen in (("new@x.org", 10), ("soon@x.org", 705), ("old@x.org", 800),
                        ("never@x.org", None), ("boss@example.org", 900)):
            c.execute("INSERT INTO users (user_id, status, created_at, last_seen) VALUES (?, 'approved', ?, ?)",
                      (u, ago(1000), None if seen is None else ago(seen)))
        for cid, u, upd in (("c-old", "old@x.org", 800), ("c-new", "new@x.org", 800),
                            ("c-gone", "nobody", 800), ("c-gone2", "nobody", 100)):
            c.execute("INSERT INTO conversations VALUES (?, ?, 't', ?, ?)", (cid, u, ago(upd), ago(upd)))
            c.execute("INSERT INTO messages (conversation_id, seq, role, content, created_at) "
                      "VALUES (?, 0, 'user', 'q', ?)", (cid, ago(upd)))
        c.execute("INSERT INTO feedback (conversation_id, seq, user_id, rating) VALUES ('c-old', 1, 'old@x.org', 1)")
        for days in (10, 800):
            c.execute("INSERT INTO usage_log (ts, user_id) VALUES (?, 'new@x.org')", (ago(days),))
            c.execute("INSERT INTO audit_log (ts, actor, action) VALUES (?, 'boss@example.org', 'test')", (ago(days),))

    # 0. a dry run changes nothing, not even the tables
    p = r.plan(NOW)
    assert set(p["warn"]) == {"soon@x.org", "old@x.org", "never@x.org"} and p["delete"] == []
    assert p["usage_records"] == 1 and p["ownerless_conversations"] == 1
    assert p["audit_entries"] == 1

    # 1. mail server refuses: nobody is warned, nobody is deleted, not even later
    def refuse(_):
        raise OSError("refused")
    for d in (0, 40, 100):
        out = r.run(NOW + d * DAY, send=refuse)
        assert out["deleted"] == 0 and out["warned"] == 0
    assert len(names()) == 5

    # 2. warned: no deletion before 30 days, one email only
    sent = []
    assert r.run(NOW, send=sent.append)["warned"] == 3
    out = r.run(NOW + 29 * DAY, send=sent.append)
    assert out["deleted"] == 0 and len(sent) == 3

    # 3. signing in cancels it; the others go once both periods have passed
    with store._connect() as c:
        c.execute("UPDATE users SET last_seen=? WHERE user_id='never@x.org'", (NOW + 29 * DAY,))
    out = r.run(NOW + 30 * DAY, send=sent.append)
    assert out["deleted"] == 2 and len(sent) == 3  # old, and soon (705 + 30 days)
    assert names() == {"new@x.org", "never@x.org", "boss@example.org"}

    # 4. what went and what stayed
    with store._connect() as c:
        left = {x["id"] for x in c.execute("SELECT id FROM conversations")}
        assert left == {"c-new", "c-gone2"}, left
        assert c.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 2
        assert [tuple(x) for x in c.execute("SELECT user_id, rating FROM feedback")] == [(r.DELETED, 1)]
        assert c.execute("SELECT COUNT(*) FROM usage_log").fetchone()[0] == 1
        assert c.execute("SELECT COUNT(*) FROM audit_log WHERE action='test'").fetchone()[0] == 1
        details = " ".join(str(tuple(x)) for x in c.execute("SELECT target, detail FROM audit_log"))
    assert "@x.org" not in details

    # 5. used between the plan and the deletion: kept
    with store._connect() as c:
        c.execute("UPDATE users SET last_seen=? WHERE user_id='new@x.org'", (NOW,))
    assert r.delete_account("new@x.org", NOW) is False and "new@x.org" in names()

    # 6. Keycloak: only old accounts that the assistant does not know
    class FakeKc:
        def __init__(self, users):
            self.all, self.gone = users, []

        def users(self):
            return self.all

        def delete(self, kc_id):
            self.gone.append(kc_id)

    def kc_user(i, email, days, username=None):
        return {"id": i, "email": email, "username": username or email, "createdTimestamp": ago(days) * 1000}
    kc = FakeKc([kc_user("1", "OLD@x.org", 800), kc_user("2", "New@x.org", 800), kc_user("3", "young@x.org", 100),
                 kc_user("4", "boss@example.org", 900), kc_user("5", None, 900, "service-account-job"),
                 {"id": "6", "username": "nodate"}])
    assert r.run(NOW, send=sent.append, connect_kc=lambda: kc)["sign_in_accounts"] == 1 and kc.gone == ["1"]

    def broken():
        raise OSError("down")
    assert r.run(NOW, send=sent.append, connect_kc=broken)["keycloak_failed"] == 1
    assert r.keycloak() is None  # not set up: nothing is contacted
    with store._connect() as c:
        c.execute("DELETE FROM users")
    assert r.unused_sign_ins(kc, NOW) == []  # empty database: nobody is deleted

    # 7. off unless switched on
    os.environ.pop("GPT4YOUTH_RETENTION", None)
    r.start_worker()
    assert r._thread is None
    print("all retention tests passed")


if __name__ == "__main__":
    main()
