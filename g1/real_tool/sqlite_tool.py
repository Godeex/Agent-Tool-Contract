#!/usr/bin/env python3
"""A real SQLite-backed ledger used for the external-validity check.

The hidden contract is enforced by SQLite (foreign keys, UNIQUE constraints,
triggers), not by branches in a Python simulator.  A contract is a schema /
trigger configuration; a probe is a sequence of SQL operations executed against
the database.  The agent sees only responses, plus explicit state reads when the
interface exposes them.
"""
from __future__ import annotations

import itertools
import sqlite3

ATTRS = ("unit", "effect", "idem", "missing")
VALUES = {
    "unit": ("major", "minor"),
    "effect": ("immediate", "pending"),
    "idem": ("on", "off"),
    "missing": ("error", "autocreate"),
}
ALL_CONTRACTS = [dict(zip(ATTRS, c)) for c in itertools.product(*[VALUES[a] for a in ATTRS])]

ACTS = [("T", "alice", "bob", 1000), ("T", "alice", "bob", 2500),
        ("T", "ghost", "bob", 1000), ("B", "alice"), ("B", "bob"), ("P", "bob")]

def actions_for(iface):
    reads = [("B", "alice"), ("B", "bob"), ("P", "bob")]
    return [a for a in ACTS if a[0] == "T" or ("state" in iface)]

def freeze(c):
    return tuple(c[a] for a in ATTRS)

class Tool:
    def __init__(self, contract):
        self.c = contract
        self.conn = sqlite3.connect(":memory:")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self._schema()

    def clone(self):
        new = Tool.__new__(Tool)
        new.c = dict(self.c)
        new.conn = sqlite3.connect(":memory:")
        self.conn.backup(new.conn)
        new.conn.execute("PRAGMA foreign_keys=ON")
        return new

    def _schema(self):
        c, cur = self.c, self.conn.cursor()
        cur.execute("CREATE TABLE accounts(id TEXT PRIMARY KEY, balance INTEGER NOT NULL DEFAULT 0)")
        cur.execute("INSERT INTO accounts VALUES('alice', 10000000)")
        cur.execute("INSERT INTO accounts VALUES('bob', 0)")
        fk = " REFERENCES accounts(id)" if c["missing"] == "error" else ""
        uniq = " UNIQUE" if c["idem"] == "on" else ""
        cur.execute(f"CREATE TABLE ledger(id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    f"req_id TEXT{uniq}, src TEXT NOT NULL{fk}, dst TEXT NOT NULL, amount INTEGER NOT NULL)")
        cur.execute("CREATE TABLE pending(id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "account TEXT NOT NULL, amount INTEGER NOT NULL)")
        if c["missing"] == "autocreate":
            cur.execute("CREATE TRIGGER mk_src BEFORE INSERT ON ledger "
                        "WHEN NOT EXISTS(SELECT 1 FROM accounts WHERE id=NEW.src) "
                        "BEGIN INSERT INTO accounts(id,balance) VALUES(NEW.src,0); END")
        if c["effect"] == "immediate":
            cur.execute("CREATE TRIGGER apply AFTER INSERT ON ledger BEGIN "
                        "UPDATE accounts SET balance=balance-NEW.amount WHERE id=NEW.src; "
                        "UPDATE accounts SET balance=balance+NEW.amount WHERE id=NEW.dst; END")
        else:
            cur.execute("CREATE TRIGGER pend AFTER INSERT ON ledger BEGIN "
                        "INSERT INTO pending(account,amount) VALUES(NEW.dst,NEW.amount); END")
        self.conn.commit()

    def step(self, action, req_id=None):
        a = tuple(action)
        if a[0] == "T":
            _, src, dst, amount = a
            minor = amount * 100 if self.c["unit"] == "major" else amount
            rid = req_id or f"{src}->{dst}:{amount}"
            try:
                if self.c["idem"] == "on":
                    cur = self.conn.execute(
                        "INSERT INTO ledger(req_id,src,dst,amount) VALUES(?,?,?,?) "
                        "ON CONFLICT(req_id) DO NOTHING", (rid, src, dst, minor))
                    changed = cur.rowcount
                    self.conn.commit()
                    if changed == 0:
                        return {"status": "ok"}
                else:
                    self.conn.execute(
                        "INSERT INTO ledger(req_id,src,dst,amount) VALUES(?,?,?,?)",
                        (rid, src, dst, minor))
                    self.conn.commit()
                return {"status": "ok"}
            except sqlite3.IntegrityError:
                self.conn.rollback()
                return {"status": "error", "reason": "no_such_account"}
        if a[0] == "B":
            row = self.conn.execute("SELECT balance FROM accounts WHERE id=?", (a[1],)).fetchone()
            if row is None:
                return {"status": "error", "reason": "no_such_account"}
            return {"status": "ok", "balance": round(row[0] / 100.0, 2)}
        if a[0] == "P":
            rows = self.conn.execute("SELECT amount FROM pending WHERE account=?", (a[1],)).fetchall()
            return {"status": "ok", "pending": [round(r[0] / 100.0, 2) for r in rows]}
        raise ValueError(a)

    def observe(self, action, response):
        return (str(sorted(response.items())),)

    def run(self, program):
        obs = []
        for a in program:
            r = self.step(a)
            obs.append(self.observe(a, r))
        return tuple(obs)


def risk(tool, action, policy):
    if policy != "conservative" or action[0] != "T":
        return False
    if action[1] == "ghost":
        return True
    # repeated identical request is unsafe: inspect the request id
    rid = f"{action[1]}->{action[2]}:{action[3]}"
    row = tool.conn.execute("SELECT 1 FROM ledger WHERE req_id=?", (rid,)).fetchone()
    return row is not None

def label_pair(base, attr, iface, policy, budget):
    a, b = dict(base), dict(base)
    b[attr] = VALUES[attr][1] if a[attr] == VALUES[attr][0] else VALUES[attr][0]
    return a, b
