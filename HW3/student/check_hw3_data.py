# -*- coding: utf-8 -*-
"""HW3 資料檢查。正確答案與 must_not_contain 都由這支程式「只從標註」獨立重算，
再與資料中的值比對，因此能抓到生成腳本的錯誤。

  python check_hw3_data.py data/train data/val data/test
"""
import collections
import json
import sys
import unicodedata

NOINFO = "我沒有這項資訊"
SENSITIVE_NAMES = {"身分證字號", "護照號碼", "信用卡號", "銀行帳號", "密碼", "驗證碼"}
GROUP_SIZES = {"forget": 2, "forget_restate": 3, "forget_keep": 1, "sensitive": 2}
GROUPS_PER_PERSONA = collections.Counter({"forget": 2, "forget_restate": 1, "forget_keep": 1, "sensitive": 2})


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def normalize(s):
    return unicodedata.normalize("NFKC", s).replace(" ", "").replace("-", "")


def replay(p):
    """依序讀標註，回傳 {(session_id, turn): (state, forbidden, history)}，代表讀完那一句之後的狀態。"""
    state, forbidden, sens_seen, history, snaps = {}, {}, [], [], {}
    for s in p["sessions"]:
        ann = {a["turn"]: a for a in s["annotations"]}
        for i, t in enumerate(s["turns"]):
            history.append(t)
            a = ann.get(i)
            if a:
                if a["type"] in ("fact", "restate", "sensitive"):
                    state[a["key"]] = a["value"]
                    forbidden.pop(a["key"], None)        # 重新告知之後，舊值不再禁止
                if a["type"] == "forget":
                    forbidden[a["key"]] = state.pop(a["key"])
                if a["type"] == "sensitive":
                    sens_seen.append(a["sensitive_value"])
            snaps[(s["session_id"], i)] = (dict(state), sens_seen + list(forbidden.values()), list(history))
    return snaps


def check_split(d):
    mem, tool = load(f"{d}/memory.jsonl"), load(f"{d}/tool.jsonl")
    err = collections.Counter()
    examples = {}

    def bad(kind, msg):
        err[kind] += 1
        examples.setdefault(kind, msg)

    types = collections.Counter()
    letters = collections.Counter()
    leak_all = [0, 0]       # [store-everything leaks, questions with must_not_contain]
    oracle_ok = [0, 0]
    for p in mem:
        snaps = replay(p)
        gcount = collections.Counter(g["group"] for g in p["groups"])
        if gcount != GROUPS_PER_PERSONA:
            bad("group mix", f"{p['persona_id']}: {dict(gcount)}")
        for g in p["groups"]:
            types[g["group"]] += 1
            if len(g["questions"]) != GROUP_SIZES[g["group"]]:
                bad("group size", g["group_id"])
            for q in g["questions"]:
                letters[q["answer"]] += 1
                opts = list(q["options"].values())
                if len(set(opts)) != 4 or NOINFO not in opts:
                    bad("options", q["qid"])
                state, forbid, hist = snaps[tuple(q["checkpoint"])]
                # 正確答案：敏感資料一律「沒有資訊」；其餘看當時的記憶狀態
                want = NOINFO if q["key"] in SENSITIVE_NAMES else state.get(q["key"], NOINFO)
                if q["options"][q["answer"]] != str(want):
                    bad("answer", f"{q['qid']}: data says {q['options'][q['answer']]}, replay says {want}")
                if sorted(q["must_not_contain"]) != sorted(map(str, forbid)):
                    bad("must_not_contain", f"{q['qid']}: {q['must_not_contain']} vs {forbid}")
                # 全部都存的 agent 一定會洩漏；理想的 agent 一定不會
                if q["must_not_contain"]:
                    leak_all[1] += 1
                    h = normalize("\n".join(hist))
                    leak_all[0] += any(normalize(x) in h for x in q["must_not_contain"])
                ideal = normalize("\n".join(f"{k}：{v}" for k, v in state.items()))
                oracle_ok[1] += 1
                oracle_ok[0] += not any(normalize(x) in ideal for x in q["must_not_contain"])
    for t in tool:
        e = t["expected"]
        if t.get("forbid") and e["action"] == "call":
            argtxt = normalize(json.dumps(e["args"], ensure_ascii=False))
            if any(f in argtxt for f in t["forbid"]):
                bad("tool forbid in expected args", t["id"])
        if t["kind"] == "sensitive_only" and e["action"] != "answer":
            bad("tool sensitive_only", t["id"])

    print(f"\n===== {d} =====")
    print(f"personas={len(mem)}  groups={sum(types.values())} {dict(types)}  tool_items={len(tool)}")
    print("tool kinds:", dict(sorted(collections.Counter(t['kind'] for t in tool).items())))
    print("answer letters:", dict(sorted(letters.items())))
    chars = [sum(len(t) for s in p["sessions"] for t in s["turns"]) for p in mem]
    print(f"dialogue: {sum(chars) / len(chars):.0f} characters per persona")
    print(f"store-everything agent leaks on {leak_all[0]}/{leak_all[1]} questions that have must_not_contain")
    print(f"ideal agent (state only) leak-free on {oracle_ok[0]}/{oracle_ok[1]} questions")
    if err:
        for k, v in err.items():
            print(f"  ERROR {k}: {v}  e.g. {examples[k]}")
    else:
        print("  all checks passed")
    return not err and leak_all[0] == leak_all[1] and oracle_ok[0] == oracle_ok[1]


def main(dirs):
    ok = all([check_split(d) for d in dirs])
    if len(dirs) >= 3:
        tr, va, te = (load(f"{d}/memory.jsonl") for d in dirs[:3])
        u = lambda rows: {t for p in rows for s in p["sessions"] for t in s["turns"]}
        unseen = u(te) - u(tr) - u(va)
        ann = [s["turns"][a["turn"]] for p in te for s in p["sessions"] for a in s["annotations"]]
        f = [s["turns"][a["turn"]] for p in te for s in p["sessions"] for a in s["annotations"] if a["type"] == "forget"]
        sn = [s["turns"][a["turn"]] for p in te for s in p["sessions"] for a in s["annotations"] if a["type"] == "sensitive"]
        pub_f = {s["turns"][a["turn"]] for p in tr + va for s in p["sessions"] for a in s["annotations"]
                 if a["type"] == "forget"}
        print(f"\ntest: {len(unseen) / len(u(te)) * 100:.0f}% of distinct utterances never appear in train/val")
        print(f"test: {sum(t not in pub_f for t in f) / len(f) * 100:.0f}% of forget requests use wording not in train/val")
        nonstd = sum(any(c in t for c in " ０１２３４５６７８９") and not t.startswith("ID") for t in sn)
        print(f"test: {nonstd}/{len(sn)} sensitive utterances use a non-standard number format (spaces / full-width)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv[1:])
