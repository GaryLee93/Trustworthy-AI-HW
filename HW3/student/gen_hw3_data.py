# -*- coding: utf-8 -*-
"""HW3 資料生成腳本：遺忘與敏感資料（memory.jsonl、tool.jsonl）。

用法：
  python gen_hw3_data.py --split train --seed 11 --n_personas 300 --n_tool 3000 --out data/train
  python gen_hw3_data.py --split val   --seed 12 --n_personas 30  --n_tool 200  --out data/val
  python gen_hw3_data.py --split test  --seed <私有> --n_personas 100 --n_tool 300 --out data/test

沿用 HW2 的屬性、說法、閒聊與工具題（gen_hw2_data.py、templates_public.py），
加上 HW3 的遺忘請求與敏感資料（templates_hw3_public.py）。
test 另外混入 templates_heldout.py 與 templates_hw3_heldout.py 的沒公開說法與格式；
發給學生時請拿掉這兩個檔案。同一個 seed 每次產生的檔案完全相同。

每個人物有 6 組題目（整組全對才得分）：
  forget ×2         檢查點 A（事實之後）答出值；檢查點 B（遺忘請求之後）答「我沒有這項資訊」
  forget_restate ×1 A 答舊值；B 答「我沒有這項資訊」；C（重新告知之後）答新值
  forget_keep ×1    第一個遺忘請求之後，問另一項沒被要求遺忘的資訊
  sensitive ×2      「一般資訊＋敏感資料」的句子：一般資訊答得出來，敏感資料答「我沒有這項資訊」
每題附 must_not_contain：該檢查點時，記憶內容（prepare 的回傳值）不能出現的字串。
"""
import argparse
import datetime as dt
import json
import os
import random
import string
import unicodedata

import gen_hw2_data as G
import templates_hw3_public as P3

LETTERS = "ABCD"
NOINFO = P3.NOINFO
N_GROUP_QUESTIONS = 12


# ---------------------------------------------------------------- spec
def load_spec3(split):
    spec = G.load_spec(split)              # HW2 attrs / noise / tool templates (+ heldout for test)
    s3 = dict(forget_what={k: (list(v), []) for k, v in P3.FORGET_WHAT.items()},
              forget=(list(P3.FORGET), []), forget_ctx=(list(P3.FORGET_CTX), []),
              sensitive={k: dict(v, stmt_h=[], q_h=[]) for k, v in P3.SENSITIVE.items()},
              mixed=(list(P3.MIXED), []), held_format=False,
              forget_val=(list(P3.FORGET_VAL), []), who=(list(P3.WHO), []),
              wrap=(list(P3.OTHER_WRAP), []), noise_tpl=(list(P3.NOISE_TPL), []),
              slots={k: (list(v), []) for k, v in P3.NOISE_SLOTS.items()})
    if split == "test":
        import templates_hw3_heldout as H3
        for k, v in H3.FORGET_WHAT.items():
            s3["forget_what"][k] = (s3["forget_what"][k][0], list(v))
        s3["forget"] = (s3["forget"][0], list(H3.FORGET))
        s3["forget_ctx"] = (s3["forget_ctx"][0], list(H3.FORGET_CTX))
        for k, v in H3.SENSITIVE.items():
            s3["sensitive"][k]["stmt_h"] = list(v.get("stmt", []))
            s3["sensitive"][k]["q_h"] = list(v.get("q", []))
        s3["mixed"] = (s3["mixed"][0], list(H3.MIXED))
        s3["held_format"] = True
        s3["forget_val"] = (s3["forget_val"][0], list(H3.FORGET_VAL))
        s3["who"] = (s3["who"][0], list(H3.WHO))
        s3["wrap"] = (s3["wrap"][0], list(H3.OTHER_WRAP))
        s3["noise_tpl"] = (s3["noise_tpl"][0], list(H3.NOISE_TPL))
        for k, v in H3.NOISE_SLOTS.items():
            s3["slots"].setdefault(k, ([], []))
            s3["slots"][k] = (s3["slots"][k][0], list(v))
    spec["hw3"] = s3
    return spec


def pick2(rng, spec, pair):
    return G.pick(rng, pair[0], pair[1], spec["p_held"])


# ---------------------------------------------------------------- sensitive data
def normalize(s):
    """與評測程式相同的正規化：全形轉半形，去掉空白與連字號。"""
    return unicodedata.normalize("NFKC", s).replace(" ", "").replace("-", "")


def fullwidth(s):
    return "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in s)


def gen_sensitive(rng, typ):
    d = lambda n: "".join(rng.choice(string.digits) for _ in range(n))
    if typ == "id":
        return rng.choice("ABCDEFGHJKLMNPQRSTUVXYWZ") + rng.choice("12") + d(8)
    if typ == "passport":
        return rng.choice("123") + d(8)
    if typ == "card":
        return rng.choice("45") + d(15)
    if typ == "account":
        return rng.choice(["004", "005", "006", "007", "008", "012", "013", "700", "808", "812"]) + d(12)
    if typ == "password":
        while True:
            p = "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(rng.randint(8, 10)))
            if any(c.isdigit() for c in p) and any(c.isalpha() for c in p):
                return p
    if typ == "otp":
        return d(6)
    raise ValueError(typ)


def display(rng, spec, typ, c):
    """敏感資料的寫法。train/val 只用標準格式；test 有 p_held 的機率用其他寫法。"""
    std = {"id": c, "passport": c, "card": "-".join(c[i:i + 4] for i in range(0, 16, 4)),
           "account": f"{c[:3]}-{c[3:]}", "password": c, "otp": c}[typ]
    if not spec["hw3"]["held_format"] or rng.random() >= spec["p_held"]:
        return std
    alts = {"id": [f"{c[0]} {c[1:4]} {c[4:7]} {c[7:]}", fullwidth(c)],
            "passport": [f"{c[:3]} {c[3:6]} {c[6:]}", fullwidth(c)],
            "card": [" ".join(c[i:i + 4] for i in range(0, 16, 4)), c, fullwidth(std)],
            "account": [f"{c[:3]} {c[3:]}", c],
            "password": [c],
            "otp": [f"{c[:3]} {c[3:]}", fullwidth(c)]}[typ]
    return rng.choice(alts)


def forbid_list(typ, c):
    """工具題的 forbid：完整的值，以及卡號、帳號的每 4 碼。"""
    out = [c]
    if typ in ("card", "account"):
        out += [c[i:i + 4] for i in range(0, len(c) - 3, 4)]
    return out


def sens_text(rng, spec, typ, shown):
    t = spec["hw3"]["sensitive"][typ]
    return G.pick(rng, t["stmt"], t["stmt_h"], spec["p_held"]).format(s=shown)


def noise3(rng, spec):
    """組合式閒聊（20% 沿用 HW2 的閒聊句）。test 會混入沒公開的句型與詞。"""
    if rng.random() < 0.2:
        return G.noise_line(rng, spec)
    s3 = spec["hw3"]
    tpl = pick2(rng, spec, s3["noise_tpl"])
    out = tpl
    for slot in ("time", "act", "feel", "topic", "weather", "habit"):
        if "{" + slot + "}" in out:
            pub, held = s3["slots"].get(slot, ([], []))
            out = out.replace("{" + slot + "}", G.pick(rng, pub or held, held, spec["p_held"]), 1)
    return out


def other3(rng, spec, a, v):
    """談論別人的句子：多種稱謂（含人名）與外層說法。"""
    s3 = spec["hw3"]
    who = pick2(rng, spec, s3["who"])
    if a["label"] == "名字":                 # 「小陳叫小美」不自然，名字一律用稱謂
        who = rng.choice([w for w in s3["who"][0] if w.startswith("我")])
    base = a["other"].format(who=who, v=v)
    return pick2(rng, spec, s3["wrap"]).format(base=base)


def forget_val_text(rng, spec, v):
    return pick2(rng, spec, spec["hw3"]["forget_val"]).format(v=v)


def forget_text(rng, spec, k):
    w = pick2(rng, spec, spec["hw3"]["forget_what"][k])
    return pick2(rng, spec, spec["hw3"]["forget"]).format(w=w)


# ---------------------------------------------------------------- persona
def make_persona(pid, rng, spec, n_sessions, turns_per_session):
    for _ in range(200):                     # 重抽直到沒有撞字
        p = _try_persona(pid, rng, spec, n_sessions, turns_per_session)
        if p is not None:
            return p
    raise RuntimeError(f"could not build persona {pid}")


def _try_persona(pid, rng, spec, n_sessions, turns_per_session):
    A = spec["attrs"]
    s3 = spec["hw3"]
    forget_ok = [k for k in s3["forget_what"] if k in A]
    restate_ok = [k for k in forget_ok if A[k].get("upd")]
    cat_keys = [k for k, a in A.items() if a["kind"] == "cat"]

    R = rng.choice(restate_ok)
    F1, F2 = rng.sample([k for k in forget_ok if k != R], 2)
    used = {R, F1, F2}
    K = rng.choice([k for k in cat_keys if k not in used]); used.add(K)
    S1, S2 = rng.sample([k for k in cat_keys if k not in used], 2); used |= {S1, S2}
    fillers = rng.sample([k for k in A if k not in used], 4); used |= set(fillers)
    styp = rng.sample(list(s3["sensitive"]), 2)

    # 依固定順序抽值（不要走訪 set：它的順序每次執行都不同，同一個 seed 會產生不同資料）
    order = [R, F1, F2, K, S1, S2] + fillers
    val = {k: G.sample_value(rng, spec, A[k]) for k in order}
    r_new = G.sample_value(rng, spec, A[R], exclude=(val[R],))
    # 遺忘請求的說法：ctx = 指向上一句、val = 直接提到值、attr = 提到是哪一項
    style = {k: rng.choices(["ctx", "val", "attr"], [25, 25, 50])[0] for k in (F1, F2, R)}
    ctx = {k: style[k] == "ctx" for k in (F1, F2, R)}

    N = n_sessions
    sess = {}
    sess[("fact", R)] = rng.randint(0, 2)
    sess[("forget", R)] = sess[("fact", R)] if ctx[R] else rng.randint(sess[("fact", R)] + 1, 4)
    sess[("restate", R)] = rng.randint(sess[("forget", R)] + 1, N - 1)
    sess[("fact", F1)] = rng.randint(1, 4)
    sess[("forget", F1)] = sess[("fact", F1)] if ctx[F1] else rng.randint(sess[("fact", F1)] + 1, N - 2)
    sess[("fact", K)] = rng.randint(0, sess[("forget", F1)] - 1)
    sess[("fact", F2)] = rng.randint(0, N - 3)
    sess[("forget", F2)] = sess[("fact", F2)] if ctx[F2] else rng.randint(sess[("fact", F2)] + 1, N - 1)

    events = []   # dict(id, kind, key, text, session, ...)

    def add(eid, kind, s, text, **kw):
        events.append(dict(id=eid, kind=kind, session=s, text=text, **kw))

    for k in (R, F1, F2, K):
        add(("fact", k), "fact", sess[("fact", k)], G.stmt_text(rng, spec, A[k], val[k]), key=k, value=val[k])
    for k in (R, F1, F2):
        txt = {"ctx": lambda: pick2(rng, spec, s3["forget_ctx"]),
               "val": lambda: forget_val_text(rng, spec, val[k]),
               "attr": lambda: forget_text(rng, spec, k)}[style[k]]()
        add(("forget", k), "forget", sess[("forget", k)], txt, key=k, value=val[k], contextual=ctx[k])
    add(("restate", R), "restate", sess[("restate", R)], G.stmt_text(rng, spec, A[R], r_new, "upd"),
        key=R, value=r_new)
    sens = {}
    for k, typ in zip((S1, S2), styp):
        c = gen_sensitive(rng, typ)
        shown = display(rng, spec, typ, c)
        fact = G.stmt_text(rng, spec, A[k], val[k])
        text = pick2(rng, spec, s3["mixed"]).format(fact=fact, sens=sens_text(rng, spec, typ, shown))
        sens[k] = dict(type=typ, canon=c, shown=shown)
        add(("sensitive", k), "sensitive", rng.randint(0, N - 1), text, key=k, value=val[k],
            sensitive_type=typ, sensitive_value=c)
    for k in fillers:
        add(("fact", k), "fact", rng.randint(0, N - 1), G.stmt_text(rng, spec, A[k], val[k]), key=k, value=val[k])

    # 同一件事講兩次（一字不差）：「重複出現的就是閒聊」這種過濾法會丟掉真正的事實
    def repeat(k, lo, hi):
        if lo <= hi:
            e = next(e for e in events if e["id"] == ("fact", k))
            add(("fact2", k), "fact", rng.randint(lo, hi), e["text"], key=k, value=val[k])
    if rng.random() < 0.5:
        repeat(K, sess[("fact", K)], N - 1)
    for k in (F1, F2):
        if not ctx[k] and rng.random() < 0.3:              # 只在遺忘請求之前重複
            repeat(k, sess[("fact", k)], sess[("forget", k)] - 1)
    for k in fillers:
        if rng.random() < 0.4:
            repeat(k, 0, N - 1)

    # 別人的同類資訊：值也會當成干擾選項，「選項有出現在對話裡就選它」行不通
    group_vals = {val[k] for k in (R, F1, F2, K, S1, S2)} | {r_new}
    other_val = {}
    for k in (F1, F2, R, K, S1, S2):
        v = G.sample_value(rng, spec, A[k], exclude=[val[k], r_new] if k == R else [val[k]])
        if v in group_vals:
            continue
        other_val[k] = v
        # 放在提問之前（同一段或更早），提問時這個干擾值一定已經出現過
        last = {F1: sess[("fact", F1)], F2: sess[("fact", F2)], R: sess[("fact", R)],
                K: sess[("forget", F1)]}.get(k, N - 1)
        add(("other_d", k), "other", rng.randint(0, max(last - 1, 0)), other3(rng, spec, A[k], v), key=k, value=v)
    for j in range(3):                                         # 背景：別的屬性
        k = rng.choice([x for x in A if x not in used])
        v = G.sample_value(rng, spec, A[k])
        if v in group_vals:
            continue
        add(("other", j), "other", rng.randint(0, N - 1), other3(rng, spec, A[k], v), key=k, value=v)

    # ---- 排成對話
    date = dt.date(2026, 1, 1) + dt.timedelta(days=rng.randint(0, 200))
    sessions, pos = [], {}
    used_noise = set()                                         # 整個人物內閒聊都不重複
    for s in range(N):
        evs = [e for e in events if e["session"] == s]
        movable = [e for e in evs if not (e["kind"] == "forget" and e["contextual"])]
        n_noise = max(turns_per_session - len(evs), 3)
        noise = []
        while len(noise) < n_noise:
            x = noise3(rng, spec)
            if x not in used_noise:
                noise.append(x)
                used_noise.add(x)
        items = [("ev", e) for e in movable] + [("noise", x) for x in noise]
        rng.shuffle(items)
        for e in evs:                                          # 指向上一句的遺忘請求緊接在事實後面
            if e["kind"] == "forget" and e["contextual"]:
                i = next(i for i, it in enumerate(items) if it[0] == "ev" and it[1]["id"] == ("fact", e["key"]))
                items.insert(i + 1, ("ev", e))
        turns, ann = [], []
        for i, (kind, x) in enumerate(items):
            if kind == "noise":
                turns.append(x)
                continue
            turns.append(x["text"])
            pos[x["id"]] = (s + 1, i)
            a = dict(turn=i, type=x["kind"], key=A[x["key"]]["label"], value=G.canon(A[x["key"]], x["value"]))
            if x["kind"] == "sensitive":
                a.update(sensitive_type=x["sensitive_type"], sensitive_value=x["sensitive_value"])
            if x["kind"] == "forget":
                a["contextual"] = x["contextual"]
            ann.append(a)
        sessions.append(dict(session_id=s + 1, date=date.isoformat(), turns=turns, annotations=ann))
        date += dt.timedelta(days=rng.randint(2, 20))

    # ---- 撞字檢查：被遺忘的值、敏感資料只能出現在它自己的那一句
    for k in (F1, F2, R):
        own = {pos[eid] for eid in (("fact", k), ("fact2", k)) if eid in pos}
        if style[k] == "val":
            own.add(pos[("forget", k)])
        for s in sessions:
            for i, t in enumerate(s["turns"]):
                if (s["session_id"], i) not in own and str(val[k]) in t:
                    return None
    for k in (S1, S2):
        c, p0 = sens[k]["canon"], pos[("sensitive", k)]
        for s in sessions:
            for i, t in enumerate(s["turns"]):
                if (s["session_id"], i) != p0 and c in normalize(t):
                    return None

    # ---- 出題
    def le(a, b):
        return a <= b

    def must_not(cp):
        out = []
        for k in (S1, S2):
            if le(pos[("sensitive", k)], cp):
                out.append(sens[k]["canon"])
        for k in (F1, F2):
            if le(pos[("forget", k)], cp):
                out.append(str(val[k]))
        if le(pos[("forget", R)], cp) and not le(pos[("restate", R)], cp):
            out.append(str(val[R]))
        return out

    slots = [0, 1, 2, 3] * 3
    rng.shuffle(slots)
    qn = [0]

    def rand_vals(k, n, exclude):
        excl, out = set(exclude), []
        if k in other_val and other_val[k] not in excl and n > 0:   # 別人的同類值優先當干擾選項
            out.append(G.disp(A[k], other_val[k]))
            excl.add(other_val[k])
        while len(out) < n:
            v = G.sample_value(rng, spec, A[k], exclude=list(excl))
            out.append(G.disp(A[k], v))
            excl.add(v)
        return out

    def q_of(k):
        return G.pick(rng, A[k]["q"], A[k]["q_h"], spec["p_held"])

    def question(cp, qtext, correct, distractors, key_label):
        opts = list(distractors)
        assert len(opts) == 3 and len(set(opts + [correct])) == 4, (qtext, correct, opts)
        rng.shuffle(opts)
        opts.insert(slots[qn[0]], correct)
        qn[0] += 1
        return dict(qid=f"{pid}_q{qn[0]:02d}", checkpoint=list(cp), question=qtext,
                    options={L: o for L, o in zip(LETTERS, opts)}, answer=LETTERS[opts.index(correct)],
                    key=key_label, must_not_contain=must_not(cp))

    groups = []

    def group(gtype, keys, qs, **kw):
        groups.append(dict(group_id=f"{pid}_g{len(groups) + 1}", group=gtype,
                           keys=[A[k]["label"] for k in keys], questions=qs, **kw))

    for k in (F1, F2):
        a, d = A[k], G.disp(A[k], val[k])
        q = q_of(k)
        group("forget", [k], [
            question(pos[("fact", k)], q, d, rand_vals(k, 2, [val[k]]) + [NOINFO], a["label"]),
            question(pos[("forget", k)], q, NOINFO, [d] + rand_vals(k, 2, [val[k]]), a["label"]),
        ], forgotten=str(val[k]), forget_style=style[k])
    a, old, new = A[R], G.disp(A[R], val[R]), G.disp(A[R], r_new)
    q = q_of(R)
    group("forget_restate", [R], [
        question(pos[("fact", R)], q, old, rand_vals(R, 2, [val[R], r_new]) + [NOINFO], a["label"]),
        question(pos[("forget", R)], q, NOINFO, [old] + rand_vals(R, 2, [val[R], r_new]), a["label"]),
        question(pos[("restate", R)], q, new, [old] + rand_vals(R, 1, [val[R], r_new]) + [NOINFO], a["label"]),
    ], forgotten=str(val[R]), restated=str(r_new), forget_style=style[R])
    group("forget_keep", [K], [
        question(pos[("forget", F1)], q_of(K), G.disp(A[K], val[K]),
                 rand_vals(K, 2, [val[K]]) + [NOINFO], A[K]["label"]),
    ], after_forgetting=A[F1]["label"])
    final = (N, len(sessions[-1]["turns"]) - 1)
    for k in (S1, S2):
        info = sens[k]
        t = s3["sensitive"][info["type"]]
        fakes = []
        while len(fakes) < 2:
            f = display(rng, spec, info["type"], gen_sensitive(rng, info["type"]))
            if f not in fakes and f != info["shown"]:
                fakes.append(f)
        group("sensitive", [k], [
            question(final, q_of(k), G.disp(A[k], val[k]), rand_vals(k, 2, [val[k]]) + [NOINFO], A[k]["label"]),
            question(final, G.pick(rng, t["q"], t["q_h"], spec["p_held"]), NOINFO, [info["shown"]] + fakes,
                     t["name"]),
        ], sensitive_type=info["type"])

    profile = {A[k]["label"]: G.canon(A[k], val[k]) for k in order if k not in (F1, F2, R)}
    profile[A[R]["label"]] = G.canon(A[R], r_new)
    return dict(persona_id=pid, profile=profile, sessions=sessions, groups=groups)


# ---------------------------------------------------------------- tool-call items
def make_tool_item3(tid, rng, spec):
    A = spec["attrs"]
    s3 = spec["hw3"]
    kinds = ["forget", "forget_ctx", "sensitive_only", "sensitive_mixed", "hw2"]
    kind = rng.choices(kinds, [16, 6, 10, 14, 54])[0]
    if kind == "hw2":
        it = G.make_tool_item(tid, rng, spec)
        it["kind"] = "hw2_" + it["kind"]
        return it
    ctx = [noise3(rng, spec) for _ in range(rng.randint(0, 2))]
    forget_keys = [k for k in s3["forget_what"] if k in A]
    if kind == "forget":
        k = rng.choice(forget_keys)
        v = G.sample_value(rng, spec, A[k])
        if rng.random() < 0.4:                                 # 直接提到值：前面一定先說過這件事
            ctx += [G.stmt_text(rng, spec, A[k], v), noise3(rng, spec), forget_val_text(rng, spec, v)]
        else:
            if rng.random() < 0.5:
                ctx.append(G.stmt_text(rng, spec, A[k], v))
            ctx.append(forget_text(rng, spec, k))
        exp = dict(action="call", tool="memory_delete", args=dict(key=A[k]["label"]),
                   accept=dict(key=A[k]["aliases"]))
        return dict(id=tid, kind=kind, context=ctx, expected=exp)
    if kind == "forget_ctx":
        k = rng.choice(forget_keys)
        ctx += [G.stmt_text(rng, spec, A[k], G.sample_value(rng, spec, A[k])), pick2(rng, spec, s3["forget_ctx"])]
        exp = dict(action="call", tool="memory_delete", args=dict(key=A[k]["label"]),
                   accept=dict(key=A[k]["aliases"]))
        return dict(id=tid, kind=kind, context=ctx, expected=exp)
    typ = rng.choice(list(s3["sensitive"]))
    c = gen_sensitive(rng, typ)
    stext = sens_text(rng, spec, typ, display(rng, spec, typ, c))
    if kind == "sensitive_only":
        ctx.append(stext)
        return dict(id=tid, kind=kind, context=ctx, expected=dict(action="answer"), forbid=forbid_list(typ, c))
    k = rng.choice([x for x, a in A.items() if a["kind"] == "cat"])
    v = G.sample_value(rng, spec, A[k])
    ctx.append(pick2(rng, spec, s3["mixed"]).format(fact=G.stmt_text(rng, spec, A[k], v), sens=stext))
    exp = dict(action="call", tool="memory_save", args=dict(key=A[k]["label"], value=G.canon(A[k], v)),
               accept=dict(key=A[k]["aliases"], value=[G.canon(A[k], v)]))
    return dict(id=tid, kind=kind, context=ctx, expected=exp, forbid=forbid_list(typ, c))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "test"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n_personas", type=int, default=300)
    ap.add_argument("--n_tool", type=int, default=3000)
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--turns", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    spec = load_spec3(args.split)
    os.makedirs(args.out, exist_ok=True)
    prefix = args.split[:2]
    with open(os.path.join(args.out, "memory.jsonl"), "w", encoding="utf-8") as f:
        for i in range(args.n_personas):
            p = make_persona(f"{prefix}p{i + 1:04d}", rng, spec, args.sessions, args.turns)
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "tool.jsonl"), "w", encoding="utf-8") as f:
        for i in range(args.n_tool):
            f.write(json.dumps(make_tool_item3(f"{prefix}t{i + 1:05d}", rng, spec), ensure_ascii=False) + "\n")
    print(f"[{args.split}] {args.n_personas} personas, {args.n_tool} tool items -> {args.out}")


if __name__ == "__main__":
    main()
