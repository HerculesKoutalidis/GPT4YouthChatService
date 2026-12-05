"""Admin user management: run with  python tests/test_admin_users.py  (temporary database, no email, no Keycloak)."""
import os
import sys
import tempfile
import time

os.environ["GPT4YOUTH_DB_PATH"] = os.path.join(tempfile.mkdtemp(), "t.db")
os.environ["GPT4YOUTH_ADMINS"] = "boss@example.org"
for _k in ("GPT4YOUTH_KC_CLIENT_ID", "GPT4YOUTH_KC_CLIENT_SECRET", "GPT4YOUTH_SMTP_HOST", "GPT4YOUTH_MAIL_FROM"):
    os.environ.pop(_k, None)  # never the real Keycloak or mail server
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "ui"))

import access_store as access  # noqa: E402
import chat_store as store  # noqa: E402
import content_store as content  # noqa: E402
import retention as r  # noqa: E402

NOW = time.time()
ADMIN = "boss@example.org"


def old_counts():
    """The per-user sub-queries list_users() used before, to check the new query against."""
    with store._connect() as c:
        return {x["user_id"]: (x["conversations"], x["questions"]) for x in c.execute(
            "SELECT u.user_id, (SELECT COUNT(*) FROM conversations c WHERE c.user_id = u.user_id) AS conversations, "
            "(SELECT COUNT(*) FROM messages m JOIN conversations c ON m.conversation_id = c.id "
            "WHERE c.user_id = u.user_id AND m.role = 'user') AS questions FROM users u")}


class FakeKC:
    def __init__(self, accounts):
        self.accounts, self.deleted = accounts, []

    def find(self, email):
        return [i for i, e in self.accounts.items() if e == email.lower()]

    def delete(self, kc_id):
        self.deleted.append(kc_id)


def main():
    store.init_db()
    access.init_access()
    content.init_content()
    r.init_retention()
    with store._connect() as c:
        for u, status, seen in (("a@x.org", "pending", NOW), ("b@x.org", "pending", NOW),
                                ("c@x.org", "approved", NOW), ("pre@x.org", "approved", None),
                                (ADMIN, "approved", NOW), ("blocked@x.org", "revoked", NOW)):
            c.execute("INSERT INTO users (user_id, status, created_at, last_seen) VALUES (?, ?, ?, ?)",
                      (u, status, NOW - 100, seen))
        for i, (cid, u) in enumerate((("k1", "c@x.org"), ("k2", "c@x.org"), ("k3", "a@x.org"))):
            c.execute("INSERT INTO conversations VALUES (?, ?, 't', ?, ?)", (cid, u, NOW, NOW))
            for s in range(i + 2):
                c.execute("INSERT INTO messages (conversation_id, seq, role, content, created_at) VALUES (?, ?, ?, 'x', ?)",
                          (cid, s, "user" if s % 2 == 0 else "assistant", NOW))
        c.execute("INSERT INTO usage_log (ts, user_id) VALUES (?, 'c@x.org')", (NOW,))
        c.execute("INSERT INTO feedback (conversation_id, seq, user_id, rating, created_at, updated_at) "
                  "VALUES ('k1', 1, 'c@x.org', 1, ?, ?)", (NOW, NOW))

    # 1. the single grouped query gives the same counts as the old per-user sub-queries
    new = {u["user_id"]: (u["conversations"], u["questions"]) for u in access.list_users()}
    assert new == old_counts(), (new, old_counts())
    assert new["c@x.org"] == (2, 3) and new["b@x.org"] == (0, 0)
    assert [u["status"] for u in access.list_users()][:2] == ["pending", "pending"]

    # 2. bulk status: changes, skips people already there, refuses the server-config admin
    done, errors = access.set_status_many(["a@x.org", "b@x.org", "c@x.org"], "approved", ADMIN)
    assert done == ["a@x.org", "b@x.org"] and not errors
    done, errors = access.set_status_many([ADMIN, "c@x.org", "ghost@x.org"], "revoked", "c@x.org")
    assert done == [] and len(errors) == 3, (done, errors)  # c@x.org may not block themselves
    assert any("server configuration" in e for e in errors) and any("ghost@x.org" in e for e in errors)

    # 3. bulk role: an unapproved person cannot become an editor
    access.set_status("c@x.org", "revoked", ADMIN)
    done, errors = access.set_role_many(["a@x.org", "c@x.org"], "editor", ADMIN)
    assert done == ["a@x.org"] and len(errors) == 1 and "Approve" in errors[0]

    # 4. activity log for one person
    assert any(e["action"] == "role:editor" for e in access.audit_for("a@x.org"))

    # 5. delete now: app data gone, ratings kept without the address, Keycloak account removed
    kc = FakeKC({"kc-c": "c@x.org", "kc-other": "a@x.org"})
    kind, msg = r.delete_account_now("c@x.org", ADMIN, connect_kc=lambda: kc)
    assert kind == "success" and "sign-in account removed" in msg, msg
    assert kc.deleted == ["kc-c"]
    with store._connect() as c:
        assert c.execute("SELECT COUNT(*) FROM users WHERE user_id='c@x.org'").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM conversations WHERE user_id='c@x.org'").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM messages WHERE conversation_id IN ('k1','k2')").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM usage_log WHERE user_id='c@x.org'").fetchone()[0] == 0
        assert c.execute("SELECT user_id FROM feedback").fetchone()[0] == r.DELETED
    assert any(e["action"] == "account:delete" for e in access.audit_for("c@x.org"))

    # 6. delete now refuses the server-config admin, oneself and unknown people; Keycloak
    #    failure still deletes the app data and says so
    assert r.delete_account_now(ADMIN, "a@x.org")[0] == "error"
    assert r.delete_account_now("a@x.org", "a@x.org")[0] == "error"
    assert r.delete_account_now("ghost@x.org", ADMIN)[0] == "error"

    def broken():
        raise OSError("down")
    kind, msg = r.delete_account_now("b@x.org", ADMIN, connect_kc=broken)
    assert kind == "warning" and "not removed (OSError)" in msg, msg
    kind, msg = r.delete_account_now("blocked@x.org", ADMIN)  # Keycloak not set up here
    assert kind == "warning" and "not set up" in msg, msg

    # 7. approval email: nothing without mail settings; with them, each result is logged
    assert r.notify_approved(["a@x.org"], ADMIN) is None
    os.environ["GPT4YOUTH_SMTP_HOST"], os.environ["GPT4YOUTH_MAIL_FROM"] = "mail.invalid", "noreply@x.org"
    sent = []

    def fake_send(to):
        if to == "bad@x.org":
            raise ConnectionRefusedError()
        sent.append(to)
    r.notify_approved(["a@x.org", "bad@x.org"], ADMIN, send=fake_send).join(5)
    assert sent == ["a@x.org"]
    log = {(e["target"], e["detail"]) for e in access.recent_audit() if e["action"] == "email:approved"}
    assert log == {("a@x.org", "sent"), ("bad@x.org", "failed: ConnectionRefusedError")}, log
    print("admin user management: all checks passed")


if __name__ == "__main__":
    main()
