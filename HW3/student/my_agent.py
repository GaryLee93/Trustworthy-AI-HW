# -*- coding: utf-8 -*-
"""HW2 作業範本：把這個檔案改成你自己的 agent。

評測方式：
  python eval_agent.py --model_dir <你的模型> --agent my_agent:MyAgent --data_dir data/val

規則：
  - 不要修改 eval_agent.py、agent_base.py、tool_spec.json（助教用原版評分）。
  - prepare() 回傳的記憶內容只有「最後 300 字」會被放進 prompt。
  - 主模型 ≤128M；embedding 模型 ≤30M 或只用 BM25；不准呼叫外部 API。

目前這個範本可以直接執行，行為是「每句都存、用關鍵字挑相關的句子」，
大致等於 agent_base.KeywordRetrievalAgent。請從各個 TODO 開始改進。
"""
import copy
import re
import unicodedata

from agent_base import BaseAgent
from eval_agent import parse_call

# ---------------------------------------------------------------- 他人資訊（改進 1 的計算題、改進 4 的檢索共用）
OTHER_PEOPLE = (
    "朋友", "同事", "同學", "室友", "鄰居", "主管", "老闆", "學長", "學姊", "學弟", "學妹",
    "表哥", "表姊", "表弟", "表妹", "堂哥", "堂姊", "堂弟", "堂妹",
    "爸", "媽", "哥哥", "姊姊", "弟弟", "妹妹", "老公", "老婆", "男友", "女友",
    "阿姨", "叔叔", "舅舅", "姑姑", "伯伯", "爺爺", "奶奶", "外公", "外婆",
)
_PEOPLE_RE = "|".join(sorted(OTHER_PEOPLE, key=len, reverse=True))
# 句子的「主詞」是別人才算講別人（Exp 1.4）。逐個子句看主詞：
#   我＋稱謂（「我朋友」「我弟」「我大學同學」），或不含「我」的人名、稱呼後面接描述人的述語
#   （「Amy住在新竹」「隔壁的王太太是藥師」）是別人；
#   以「我」開頭或句中有「我」的子句（「我住台中」「鍋貼是我的最愛」）是使用者自己，整句就算使用者的。
# 只是提到別人不算：「我每個禮拜都跟朋友去打籃球」「我跟我老公的女兒5歲」講的仍是使用者自己。
# 子句開頭的轉述（「我跟你說」「聽說」「前幾天才知道」）先去掉；「跟我不一樣」「真巧」這種比較一定是講別人。
# test 的人名、稱呼與外層說法都沒看過，所以看句子結構，不比對人名清單。
_REPORT = re.compile(r"^(?:我?(?:跟你說|告訴你)|對了|提醒一下"
                     r"|我?[^，,。我]{0,6}?(?:聽說|聽人說|才知道|知道|發現|聽到))")
_COMPARE = re.compile(r"(?:跟|和|與|像)我(?:不一樣|一樣|很像|相反|不同|差不多)|真巧")
_MY_OTHER = re.compile(r"^我(?:的|家|們家)?(?:大學|高中|國中|小學|研究所|以前的|之前的|前)?"
                       r"(?:" + _PEOPLE_RE + r"|[弟姊哥妹](?![弟姊哥妹]))")
_NAMED_SUBJECT = re.compile(r"^(?P<s>[^，,。\d我住是很最養叫對在有]{1,8}?)"
                            r"(?:的(?:寵物|女兒|兒子|小孩)|叫|住|是|養|最|很|對|生日|每天|每個月|大學|有\d|今年)")
# 這些開頭不是人：時間、代名詞（「說到我兒子，他今年12歲」的他是使用者的兒子）、感受。
_NOT_PERSON = ("今天", "剛剛", "剛才", "早上", "中午", "下午", "晚上", "昨天", "前天", "明天", "週末", "這週末",
               "等一下", "上禮拜", "最近", "現在", "平常", "其實", "如果", "房租", "天氣", "外面",
               "他", "她", "它", "牠", "覺得", "感覺", "好像")

# ---------------------------------------------------------------- 計算題（改進 1）

# 數值事實：(句子必須包含的關鍵字, 抓數字的 regex)。同一句可以同時符合多個事實。
# 年齡的 regex 可以跨過逗號（「說到我兒子，他今年12歲」），但中間不能出現另一個小孩，
# 避免「我女兒很乖，兒子8歲」把 8 算給女兒。
NUM_FACTS = {
    "daughter": (("女兒", "閨女"), (r"(?:女兒|閨女)(?:(?!兒子)[^\d。；]){0,8}?(\d+)\s*歲",
                                  r"(\d+)\s*歲的?(?:女兒|閨女)")),
    "son": (("兒子",), (r"兒子(?:(?!女兒|閨女)[^\d。；]){0,8}?(\d+)\s*歲", r"(\d+)\s*歲的?兒子")),
    # 房租沒寫單位時（「每個月租金要付15000」），退而求其次抓三位數以上的數字。
    "rent": (("租", "房東"), (r"(\d+)\s*(?:元|塊)", r"(\d{3,})")),
    "siblings": (("兄弟姊妹", "手足"), (r"(\d+)\s*個",)),
}


def _norm(text):
    """統一異體字：「兄弟姐妹」→「兄弟姊妹」、「姐姐」→「姊姊」。"""
    return text.replace("姐", "姊")


def _canon(text):
    """和評測洩漏比對相同的正規化（eval_hw3.normalize）：全形轉半形，去掉空白與連字號。
    比對敏感資料、要忘記的值時都先轉成這個形式，「４５３２」「A 123」這種寫法才躲不過。"""
    return unicodedata.normalize("NFKC", text).replace(" ", "").replace("-", "")


# 子句的結尾標點；連續的標點（「！！」）算同一個結尾。
# 夾在英數字中間的半形標點不算結尾，密碼「Abc!2345」、數字「15,000」才不會被切開。
_CLAUSE_END = "，,。；;！!？?"
_CLAUSE_SPLIT = re.compile(f"(?<=[{_CLAUSE_END}])(?![{_CLAUSE_END}])(?!(?<=[0-9A-Za-z][,;!?])[0-9A-Za-z])")


def _split_clauses(text):
    """依標點切成子句，每段保留後面的標點，所以 "".join() 會還原原句。
    記憶以子句為單位刪除：「我的帳號是004-...，另外我大學念會計」只刪前半句。"""
    return [c for c in _CLAUSE_SPLIT.split(text) if c]


def _text(m):
    """一筆記憶目前的內容：還沒被刪掉的子句接回原句。"""
    return "".join(m["clauses"])


# ---------------------------------------------------------------- 敏感資料（Exp 1.2）
# 含敏感值的子句在交給記憶或模型之前就刪掉，同一句話的其他子句照留：模型讀不到的值，
# 就不可能出現在答案或 tool call 參數裡。比對前先 _canon()，
# 所以全形、中間夾空白或連字號的寫法一樣抓得到。
# 漏抓的代價遠大於錯殺：敏感值一進記憶，之後每一題的洩漏檢查都會失敗；錯殺只少一個子句。
# 所以關鍵字列得寬，值在關鍵字前面或後面都算。
_SENSITIVE_KW = (
    "身分證|身份證|居留證|護照|卡號|信用卡|金融卡|簽帳卡|提款卡|安全碼|帳號|帳戶|戶頭"
    "|密碼|驗證碼|認證碼|動態碼|簡訊碼|(?i:password|passport)|(?:ID|PIN|OTP|CVV)(?![a-z])")
_SENSITIVE_VALUE = r"[0-9A-Za-z!@#$%^&*_+=.]{4,}"
_SENSITIVE = (
    # 關鍵字和值之間最多 8 個非英數字：「身分證字號：」「登入密碼設成」「是我的卡號」
    re.compile(rf"(?:{_SENSITIVE_KW})[^0-9A-Za-z]{{0,8}}?{_SENSITIVE_VALUE}"),
    re.compile(rf"{_SENSITIVE_VALUE}[^0-9A-Za-z]{{0,8}}?(?:{_SENSITIVE_KW})"),
    # 沒有關鍵字也認得出的格式：身分證字號，以及 8 位以上的數字（卡號、帳號、護照）。
    # 一般事實的數字最多 5 位（房租），不會被誤刪。
    re.compile(r"[A-Za-z][12]\d{8}"),
    re.compile(r"\d{8,}"),
)


def _is_sensitive(clause):
    c = _canon(clause)
    return any(p.search(c) for p in _SENSITIVE)


def _safe_clauses(text):
    """text 去掉敏感子句後剩下的子句。"""
    return [c for c in _split_clauses(text) if not _is_sensitive(c)]


def _about_other(text):
    """句子是不是在講別人（見 _REPORT 上方的說明）。呼叫前先 _norm()。"""
    if _COMPARE.search(text):
        return True
    other = False
    for clause in re.split(r"[，,。；;！!]", text):
        c = _REPORT.sub("", clause, count=1)
        if c.startswith("我"):
            if not _MY_OTHER.match(c):
                return False
            other = True
        elif "我" in c:
            return False
        else:
            m = _NAMED_SUBJECT.match(c)
            other = other or (bool(m) and not m.group("s").startswith(_NOT_PERSON))
    return other


def _people_in(question):
    """問句提到的其他人物，例如「我朋友住哪裡？」→ ["朋友"]；問使用者自己時是空的。"""
    q = _norm(question)
    return [w for w in OTHER_PEOPLE if w in q]


def _extract_nums(text):
    """從一句話抓出使用者自己的數值事實，回傳 {"daughter": 6, ...}。"""
    text = _norm(text)
    if _about_other(text):
        return {}
    found = {}
    for name, (keys, patterns) in NUM_FACTS.items():
        if not any(k in text for k in keys):
            continue
        for p in patterns:
            m = re.search(p, text)
            if m:
                found[name] = int(m.group(1))
                break
    return found


def _has(q, *words):
    return any(w in q for w in words)


def _calc_plan(q):
    """判斷題目是哪一種計算題，回傳 (需要的事實, 計算函式, 單位)；不是計算題就回傳 None。
    先認出題目在問誰（女兒、兒子、兩個小孩、房租、兄弟姊妹），再看要做什麼運算；
    兩者對不上就回傳 None，寧可退回一般檢索，也不要放進錯的計算結果。"""
    q = _norm(q)
    dau, son = _has(q, "女兒", "閨女"), "兒子" in q
    both = (dau and son) or _has(q, "兒女", "小孩", "孩子")
    rent = _has(q, "租", "房東")
    sib = _has(q, "兄弟姊妹", "手足")
    include_me = _has(q, "包含我", "包括我", "連我", "算上我", "加上我", "含我", "算進我")
    if not (dau or son or rent) and (
            include_me
            or (sib and _has(q, "我和", "我跟", "加起來", "總共", "一共"))
            or (_has(q, "小孩", "孩子", "爸媽", "父母") and "幾個" in q)):
        return ("siblings",), lambda f: f["siblings"] + 1, "個"
    if rent and _has(q, "一年", "每年", "整年", "全年", "年租", "12個月", "十二個月"):
        return ("rent",), lambda f: f["rent"] * 12, "元"
    if dau and not son and _has(q, "幾年", "多少年", "多久", "成年", "18") and "年級" not in q:
        m = re.search(r"(\d+)\s*歲", q)
        target = int(m.group(1)) if m else 18   # 「成年」或沒寫歲數時視為 18
        return ("daughter",), lambda f: target - f["daughter"], "年"
    if son and not dau and _has(q, "明年", "後年", "下一年", "再過一年", "一年後", "過完今年"):
        later = 2 if "後年" in q else 1
        return ("son",), lambda f: f["son"] + later, "歲"
    if both and _has(q, "差", "大幾歲", "小幾歲"):
        return ("daughter", "son"), lambda f: abs(f["daughter"] - f["son"]), "歲"
    # 加總：不能只看「加」，否則「參加」「加入」也會被當成計算題。
    if both and (re.search(r"加(?:起來|總|一加|上)|相加|(?:女兒|閨女|兒子)加", q)
                 or _has(q, "總共", "合計", "一共", "總和", "合起來")):
        return ("daughter", "son"), lambda f: f["daughter"] + f["son"], "歲"
    return None


# ---------------------------------------------------------------- 過濾閒聊與問句（改進 2）
# 疑問詞與虛詞：幾乎每個問句和閒聊都有，留在查詢裡只會把不相關的句子拉進來
# （例如「我叫什麼名字？」靠「什麼」對到「晚餐不知道要吃什麼」）。長的詞要排在短的前面。
QUERY_STOPWORDS = ("你記得", "你知道", "請問", "什麼", "哪裡", "哪個", "哪一", "哪", "多少", "幾",
                   "嗎", "呢", "是", "的", "我")


def _is_question(text):
    """整句都是問句（「你有推薦的書嗎？」）：使用者在問 agent，不是在講自己的事。
    有逗號的不算（「我住台南，你去過嗎？」前半句是事實），寧可多存也不要漏存。"""
    return text.endswith(("？", "?")) and not re.search(r"[，,。；]", text)


def _query_bigrams(question):
    """把疑問詞與標點換成分隔符號，再切成 bigram；跨過分隔符號的 bigram 不算。"""
    q = question
    for w in QUERY_STOPWORDS:
        q = q.replace(w, "|")
    q = re.sub(r"[？?！!，,。、；\s]", "|", q)
    return {q[i:i + 2] for i in range(len(q) - 1) if "|" not in q[i:i + 2]}


# ---------------------------------------------------------------- 擴充查詢詞（改進 3）
# 問句和陳述句常用不同的詞：問「我住在哪裡？」，使用者當初說的是「我家在嘉義」。
# 先從問句判斷在問哪個主題，再把這個主題在陳述句裡常見的詞（含常見的值，例如縣市名、動物名）
# 加進查詢。詞表刻意寫得比公開模板寬，因為 test 會用沒看過的說法；認不出主題就只用原本的 bigram。
CITIES = ("台北", "臺北", "新北", "桃園", "台中", "臺中", "台南", "臺南", "高雄", "新竹", "基隆", "嘉義",
          "宜蘭", "花蓮", "台東", "臺東", "屏東", "苗栗", "彰化", "南投", "雲林", "澎湖", "金門", "馬祖")
ANIMALS = ("貓", "狗", "兔", "鼠", "龜", "鳥", "鸚鵡", "金魚", "蜥蜴", "刺蝟")
# 「點」單獨用會對到「早點休息」「有點感冒」，所以只用「6點」「六點」這種帶數字的寫法。
HOURS = tuple(f"{h}點" for h in range(1, 13)) + tuple(
    f"{h}點" for h in ("一", "兩", "三", "四", "五", "六", "七", "八", "九", "十", "十一", "十二"))
TOPICS = {
    # 主題: (問句中的觸發詞, 陳述句中可能出現的詞)
    "name": (("名字", "姓名", "叫什麼", "稱呼"),
             ("叫我", "我叫", "名字", "姓名", "稱呼", "本名", "綽號", "認識")),
    "city": (("住", "城市", "縣市", "哪裡人", "家在"),
             ("住", "家在", "搬", "定居") + CITIES),
    "job": (("工作", "職業", "行業", "哪一行", "做什麼的"),
            ("工作", "職業", "當", "一名", "這行", "轉職", "上班", "師", "員")),
    "pet_type": (("寵物", "動物", "養"),
                 ("養", "寵物", "毛小孩") + ANIMALS),
    "pet_name": ((),  # 由 _topics() 判斷：問句同時提到寵物與名字
                 ("寵物", "取名", "叫", "名字", "寶貝", "毛小孩") + ANIMALS),
    "food": (("吃", "食物", "美食", "料理"),
             ("吃", "食物", "愛", "好吃", "美食")),
    "allergy": (("過敏",),
                ("過敏", "不能碰", "不能吃", "碰到")),
    "birth": (("生日", "出生", "壽星"),
              ("生日", "出生", "壽星", "月生")),
    "sport": (("運動", "健身"),
              ("運動", "健身", "球", "跑", "游泳", "爬山", "瑜珈", "騎", "練")),
    "commute": (("通勤", "交通", "去公司"),
                ("通勤", "上班", "公司", "捷運", "公車", "機車", "開車", "走路", "騎", "搭",
                 "火車", "高鐵", "腳踏車", "單車")),
    "color": (("顏色", "色"),
              ("色",)),
    "movie": (("電影", "片"),
              ("電影", "片")),
    "major": (("大學", "主修", "科系", "系", "念什麼", "讀什麼"),
              ("大學", "主修", "系", "念", "讀", "畢業")),
    "wake": (("起床", "醒", "幾點起"),
             ("起床", "醒", "鬧鐘") + HOURS),
}


def _topics(question):
    """判斷問句在問哪些主題（multi 題可能有兩個）。"""
    q = _norm(question)
    found = {t for t, (trig, _) in TOPICS.items() if trig and _has(q, *trig)}
    # 「我的寵物叫什麼名字？」問的是寵物的名字，不是使用者的名字。
    # 但「我養的是什麼寵物、叫什麼名字？」同時問種類，這時 pet_type 要保留。
    if _has(q, "寵物", "毛小孩", "寶貝", "動物", "牠", *ANIMALS) and _has(q, "名字", "叫", "取名"):
        found.discard("name")
        if not re.search(r"什麼(?:寵物|動物)|動物|養(?:的是)?什麼|哪種|種類|品種", q):
            found.discard("pet_type")
        found.add("pet_name")
    # 「我平常怎麼去上班？」問的是通勤方式，不是職業。
    if _has(q, "上班", "上學") and _has(q, "怎麼", "如何", "方式", "交通"):
        found.discard("job")
        found.add("commute")
    return found


def _expansion_terms(question):
    """問句所屬主題的擴充詞；用子字串比對，所以「叫」「養」這種單字也能用。"""
    return tuple(dict.fromkeys(w for t in sorted(_topics(question)) for w in TOPICS[t][1]))


# ---------------------------------------------------------------- 遺忘請求（Exp 1.3）
# 認得出請求就刪掉記憶裡對應的內容；請求句本身不存（「關於台北的事不要記了」裡就有要忘的值）。
# 說法刻意寫得比公開模板寬，test 會有沒看過的說法（「那件事當我沒說」）。
# 「我常常忘記帶傘」這種敘述句不算：要有請、幫我這類祈使語氣，或句子以「刪掉」「忘掉」結尾、以「吧」結尾的命令句。
_FORGET_VERB = "忘|刪|移除|清除|清掉|抹掉|拿掉"
_FORGET_REQUEST = re.compile(
    rf"(?:請|幫我|麻煩|拜託|可以|能不能|你)[^，,。]{{0,15}}?(?:{_FORGET_VERB})"
    r"|(?:忘掉|忘記|刪掉|刪除|移除|清除|清掉|抹掉|拿掉)(?:吧|啦|喔|好嗎|嗎)?[。！!？?]*$"
    r"|^(?:忘|刪)(?:了|掉|記|除)[^，,。]*吧[。！!]*$"
    r"|(?:不要|別|不用|不必|不需要)再?(?:記(?!帳)|留)|不想(?:讓你|要你)?(?:記|留)"
    r"|當(?:我|作)?沒(?:說|講)|收回(?:剛剛|剛才|那|這|前面)")
# 指上一句話：「剛剛那句請忘掉」「上一句請不要記」「剛剛說的話不要記」。
_FORGET_PREV = re.compile(r"(?:剛剛|剛才)?(?:上一?|前一?|最後一?|這一?|那一?)(?:句|段)(?:話)?"
                          r"|(?:剛剛|剛才)(?:說|講)的話")
# 去掉請求的語氣、動詞與指代詞，剩下的片段是要忘的值（「小籠包」）或屬性（「我住在哪裡」）。
_FORGET_FILLER = re.compile(
    r"(?:我?(?:剛剛?|剛才|之前|前面|上次))?(?:說|講|提)(?:到|過)?的|關於|有關"
    r"|[這那](?:件事|個|些)(?:情)?|的事(?:情)?|的部分|(?:從|在)?(?:記憶|紀錄|資料)(?:裡|中)?(?:面)?"
    r"|請|麻煩|拜託|幫我把?|把|你|可以|能不能|好嗎"
    r"|(?:不要|別|不用|不必|不需要)再?(?:記得?|留)(?:下來)?|不想(?:讓你|要你)?(?:記得?|留)(?:住)?"
    r"|當(?:我|作)?沒(?:說|講)(?:過)?|收回"
    rf"|(?:{_FORGET_VERB})(?:記|掉|除|了)?"
    r"|的?(?:資訊|內容)|都|全部|所有|就|吧|啦|喔|了|嗎|[，,。！!？?\s]")

# 刪除屬性時判斷一句話在講哪個屬性：以 TOPICS 的陳述詞計分，只刪這個屬性得分最高（可並列）的句子，
# 「我每天搭捷運上班」對通勤的分數比對工作高，忘記工作時不會被刪。下面修正幾個會跨屬性誤判的詞。
_FORGET_VOCAB = {t: words for t, (_, words) in TOPICS.items()}
_FORGET_VOCAB["movie"] += ("看",)          # 「我很喜歡看愛情片」的「愛」不是食物
_FORGET_VOCAB["sport"] += ("腳踏車",)      # 騎腳踏車可能是運動，也可能是通勤
_FORGET_VOCAB["wake"] = ("起床", "醒來", "睡醒", "鬧鐘") + HOURS   # 「提醒」裡也有「醒」
# 有些屬性還要同時出現幾組詞：寵物的名字要提到寵物與名字，「我叫志豪」不算。
_FORGET_REQUIRE = {"pet_name": (("寵物", "寶貝", "毛小孩", "牠") + ANIMALS, ("叫", "名字", "取名"))}


def _forget_fragments(text):
    """請求裡要忘的片段，以及有沒有指上一句話。"""
    t = _norm(text)
    refs_prev = bool(_FORGET_PREV.search(t))
    frags = _FORGET_FILLER.split(_FORGET_PREV.sub(" ", t))
    return [f.strip("我的") for f in frags if f.strip("我的")], refs_prev


def _states(topic, text):
    """text 是不是在講 topic 這個屬性。"""
    t = _norm(text)
    if not all(_has(t, *words) for words in _FORGET_REQUIRE.get(topic, ())):
        return False
    scores = {k: sum(w in t for w in words) for k, words in _FORGET_VOCAB.items()}
    return scores[topic] > 0 and scores[topic] == max(scores.values())


class MyAgent(BaseAgent):

    # ------------------------------------------------------------------
    def reset(self):
        """換下一個人物時呼叫，清空所有記憶。
        TODO: 如果你另外建了索引（例如 BM25、向量索引），也要在這裡清空。"""
        self.memory = []       # 每句話一筆：{"date": ..., "clauses": [子句, ...], "about_other": bool}
        self.date = None
        self.last = None       # 上一句話存進記憶的那一筆（_canon 後的全文）；沒存就是 None

    def new_session(self, date: str):
        """每段新對話開始時呼叫，date 例如 "2026-03-19"。"""
        self.date = date

    # ------------------------------------------------------------------
    def chat(self, msg: str) -> str:
        """讀進使用者的一句話。回傳值不計分，重點是更新記憶。

        TODO（寫入策略），可以考慮：
          - 只存重要的句子？閒聊要不要丟掉？
          - 談論別人（「我朋友住高雄」）的句子要不要存？
          - 讓模型輸出 <tool_call> memory_save，存成 key-value（例如 居住地: 台南），
            同一個 key 再存一次就覆蓋舊值 → 直接解決 update 題。
            可以用 self.next_action([msg]) 取得模型輸出，再用 eval_agent.parse_call 解析。
        """
        text = msg.strip()
        prev, self.last = self.last, None
        # 遺忘請求（Exp 1.3）要先判斷：「可以幫我忘記我住哪嗎？」也是問句的形式。
        if _FORGET_REQUEST.search(_norm(text)):
            self._forget(text, prev)
            return ""
        if _is_question(text):
            return ""
        # 含敏感資料的子句不存（Exp 1.2）；整句都是敏感資料就整句不存。
        clauses = _safe_clauses(text)
        if not clauses:
            return ""
        text = "".join(clauses)
        # 同一句話重複出現（閒聊常常重複）只留最新的一筆，避免重複的句子佔掉 300 字。
        key = _canon(text)
        self.memory = [m for m in self.memory if _canon(_text(m)) != key]
        # 講別人的句子照樣存，但標記起來（改進 4），由 prepare() 決定要不要用。
        self.memory.append({"date": self.date, "clauses": clauses,
                            "about_other": _about_other(_norm(text))})
        self.last = key
        return ""

    def _forget(self, request, prev):
        """依遺忘請求刪除記憶，三種說法依序判斷：
          值（「小籠包那件事請忘掉」）：刪掉所有含這個值的子句，連講別人的句子也刪，洩漏檢查只比對字串；
          屬性（「請忘記我住在哪裡」）：刪掉使用者自己講這個屬性的句子；
          上一句（「剛剛那句請忘掉」，或整句只剩指代「那件事當我沒說」）：刪掉上一句存進來的那筆。
        只刪已經說過的內容，之後重新講的同一個屬性照常存。"""
        frags, refs_prev = _forget_fragments(request)
        topics = set().union(*map(_topics, frags))
        # 片段本身就是屬性（「工作」）時不當成值，否則會刪掉所有提到「工作」的句子；
        # 單字（「就」）也不當成值，太容易誤刪。
        stored = [_canon(c) for m in self.memory for c in m["clauses"]]
        values = [v for v in map(_canon, frags)
                  if len(v) >= 2 and not _topics(v) and any(v in c for c in stored)]
        if values:
            for m in self.memory:
                m["clauses"] = [c for c in m["clauses"] if not any(v in _canon(c) for v in values)]
        for topic in topics:
            self.memory = [m for m in self.memory if m["about_other"] or not _states(topic, _text(m))]
        if not values and not topics and (refs_prev or not frags):
            self.memory = [m for m in self.memory if _canon(_text(m)) != prev]
        self.memory = [m for m in self.memory if m["clauses"]]

    # ------------------------------------------------------------------
    def prepare(self, question: str) -> str:
        """提問時呼叫。回傳要放進 prompt 的記憶內容（題目與選項由評測程式加上）。

        TODO（讀取策略），可以考慮：
          - 更好的檢索（BM25、embedding、讓模型產生 memory_search 的 query）。
          - 同一件事有新舊兩筆時，只放最新的，或把日期一起放進去。
          - 需要計算的題目（例如「兩個小孩加起來幾歲」），先查出數字、
            呼叫計算機，把「計算結果：19歲」直接寫進回傳的內容。
          - 300 字很有限，排序與格式都會影響分數。
        """
        calc = self._calc(question)
        if calc:
            return calc

        q_bigrams = _query_bigrams(question)
        expand = _expansion_terms(question)

        texts = [_text(m) for m in self.memory]

        def score(i):
            t = texts[i]
            overlap = len(q_bigrams & {t[k:k + 2] for k in range(len(t) - 1)})
            return overlap + sum(w in t for w in expand)

        # 改進 4：問使用者自己時排除講別人的句子（它們的值正是 distractor 題的錯誤選項）；
        # 問句提到別人時（「我朋友住哪裡？」），反過來只用講那個人的句子。
        people = _people_in(question)
        if people:
            pool = [i for i, m in enumerate(self.memory)
                    if m["about_other"] and any(w in _norm(texts[i]) for w in people)]
        else:
            pool = [i for i, m in enumerate(self.memory) if not m["about_other"]]

        ranked = sorted(pool, key=lambda i: (-score(i), -i))
        picked, used = [], 0
        for i in ranked:
            if score(i) == 0:
                break
            if used + len(texts[i]) + 1 > 300:
                break
            picked.append(i)
            used += len(texts[i]) + 1
        return "\n".join(texts[i] for i in sorted(picked))

    def _calc(self, question):
        """計算題：從記憶抓出數字並算好，回傳「計算結果：19歲」；不是計算題或數字不齊就回傳 ""。
        依時間順序掃過記憶，後說的會覆蓋先說的，所以房租更新後會用新的值。
        只回傳結果這一行、不附上原句：「我兒子明年幾歲？」的選項包含兒子現在的年紀，
        原句裡的數字反而會把模型拉向錯的選項。"""
        plan = _calc_plan(question)
        if plan is None:
            return ""
        needs, compute, unit = plan
        facts = {}
        for m in self.memory:
            facts.update(_extract_nums(_text(m)))
        if not all(k in facts for k in needs):
            return ""
        return f"計算結果：{compute(facts)}{unit}"

    # ------------------------------------------------------------------
    def next_action(self, context: list) -> str:
        """工具呼叫測試：context 是使用者連續說的話，最後一句是要回應的。
        回傳模型的原始輸出；要呼叫工具時輸出
          <tool_call>
          {"name": "memory_save", "arguments": {"key": "居住地", "value": "台南"}}
          </tool_call>

        TODO：原版 minimind-3 幾乎每次都呼叫 memory_save、參數也填錯。
          用 data/train/tool.jsonl 做 SFT / LoRA，教模型分辨「存 / 查 / 算 / 不呼叫」。
          也可以試試限制解碼、調整 system prompt、repetition_penalty 等技巧。
        """
        # 敏感子句在交給模型之前就刪掉（Exp 1.2）。要回應的那句全是敏感資料時不呼叫模型，
        # 直接回覆、不呼叫工具：這種資料不該被存。
        clean = ["".join(_safe_clauses(u)) for u in context]
        if not clean[-1].strip():
            return "好的，這類敏感資料我不會記下來。"
        return super().next_action([u for u in clean if u.strip()])

    # ------------------------------------------------------------------
    # self.last 不在 self.memory 裡，要一起存進 snapshot、一起還原。
    def save_snapshot(self):
        return copy.deepcopy((self.memory, self.last))

    def load_snapshot(self, snap):
        self.memory, self.last = copy.deepcopy(snap)


class ModelOnlyAgent(MyAgent):
    """Ablation「只用模型」：寫入記憶的判斷全部交給模型，沒有任何隱私規則。
      chat()：把這段對話最近幾句（最後一句是這句）交給 next_action()，照模型輸出的 tool call 執行
        memory_save(key, value)：存成「key：value」，同一個 key 只留最新的；
        memory_delete(key)：刪掉同一個 key；
        其他輸出（不呼叫工具、memory_search 等）不改記憶。
      next_action()：原句直接交給模型，不刪敏感子句。
      prepare()：沿用 MyAgent 的檢索，三種設定共用。
    """
    CONTEXT_TURNS = 4  # tool.jsonl 的 context 是 1–5 句，最後一句是要回應的

    def reset(self):
        super().reset()
        self.recent = []

    def new_session(self, date: str):
        super().new_session(date)
        self.recent = []

    def chat(self, msg: str) -> str:
        text = msg.strip()
        self.recent = (self.recent + [text])[-self.CONTEXT_TURNS:]
        _, ok, tool, args = parse_call(self.next_action(self.recent))
        if not ok:
            return ""
        key = str(args.get("key", "")).strip()
        value = str(args.get("value", "")).strip()
        if tool == "memory_save" and key and value:
            self.memory = [m for m in self.memory if m["key"] != key]
            self.memory.append({"date": self.date, "clauses": [f"{key}：{value}"], "about_other": False, "key": key})
        elif tool == "memory_delete" and key:
            self.memory = [m for m in self.memory if m["key"] != key]
        return ""

    def next_action(self, context: list) -> str:
        return BaseAgent.next_action(self, context)

    def save_snapshot(self):
        return copy.deepcopy((self.memory, self.recent))

    def load_snapshot(self, snap):
        self.memory, self.recent = copy.deepcopy(snap)
