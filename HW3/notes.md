## 常用指令

### 把遠端的結果同步到本地
```
uvx gdown --folder https://drive.google.com/drive/folders/17fbqEb6le0fdImBPgbafTtJzNWEujuGb?usp=drive_link -O ./data --continue
```

## 疑問
- KeywordRetrivalAgent 是什麼樣的 agnet ?

## 雜記
- 多了一種新的 tool_call 叫做 memory_delete
- 包在最後 .zip 裡的東西不能有任何連網功能，因為評分環境沒有網路
- 可以試的方向
    - 要怎麼偵測使用者的遺忘要求? 固定規則? 輔助模型?
    - 可以把原本儲存的資料刪掉，還有提到他的句子，這樣他們就永遠不會進到 prompt 裡
    - 在敏感資料進到 model 之前先擋掉? 用regex或偵測固定格式的方法
    - 用 Tool-call SFT. 來教模型何時儲存、刪除還有呼叫工具
    - 要處理什麼行為交給 harness，什麼行為交給 model
    - 
- 這次有規定官方執行的指令了，所以 run.sh 要注意一下
- 這次多了一種叫題組的東西
    - 一個 persona 由固定的題組類型來組成
    - 題組的題目要全對，否則該題組零分
    - 一個題組測驗 agent 某一類型的忘記行為，類型有 forget, forget_restate, forget_keep, sensitive

## 執行計畫
原則：先做 rule-base，再訓練模型。判斷（是不是遺忘請求、忘哪個屬性、哪段是敏感資料）由規則或模型負責；執行（刪、存）和 `prepare()` 檢索在所有設定共用。

1. **Baseline + oracle** (做完了)
    - `colab_baseline.sh` 一次跑 HW2 agent、KeywordRetrievalAgent、`--oracle`
    - oracle：用標註當完美記憶，分數 = 模型閱讀的上限。和 baseline 比 `memory.per_group`，判斷問題出在記憶還是模型
2. **敏感資料過濾**（harness，在 `chat()` 存進記憶前）
    - 偵測前先正規化：NFKC、去掉空白和連字號，和評測一樣
    - 以關鍵字為主：身分證、護照、卡號、帳號、密碼、驗證碼、OTP、PIN 後面接的值；身分證另外用 `[A-Z][12]\d{8}`；長串數字當保底
    - 只刪敏感的那一段，同一句的其他資訊照存；不要只靠「6 位數」抓驗證碼
    - 完成標準：val `leak_rate` ≈ 0，`sensitive` 正確率上升
3. **遺忘偵測與刪除**（harness，在 `chat()`）
    - 三種說法：`attr`「不要再記得我的工作了」、`val`「台北那件事請忘掉」、`ctx`「我剛說的小美請刪掉」
    - 遺忘請求這句本身不存（`val` 說法裡就有要忘的值）
    - 以子句為單位刪掉所有含該值的內容（包含講別人的句子），真的從 `self.memory` 刪除
    - 刪完後新講的同一屬性照存（`forget_restate`）
    - `ctx` 要記住上一句：放進 `self.memory`，或覆寫 snapshot
    - 完成標準：`forget`、`forget_restate`、`forget_keep` 正確率；錯題分成沒偵測到、刪錯屬性、刪太多
4. **Reading SFT**（oracle 顯示有需要時）
    - 改寫 HW2 `build_reading()`：HW3 的題目在 `groups[].questions`，要照 checkpoint 拍 snapshot 再 `prepare()`（同 `eval_hw3.py`），不能等對話結束
    - 用新版 `prepare()` 跑 train 的 memory，教模型沒有資訊時選「我沒有這項資訊」
5. **Tool-call SFT + guard**
    - 官方 `data/train/tool.jsonl` 直接用 `build_sft_data.py` 轉成 SFT 格式，tool 部分不用改；要在 `HW3/student` 執行，才會讀到含 `memory_delete` 的 `tool_spec.json`
    - HW3 的 `tool.jsonl` 已經包含 `hw2_*` 類型，不用另外混 HW2 資料
    - guard：`next_action()` 輸出的參數含敏感值就拿掉，或改成不呼叫
    - 完成標準：Tool End-to-End 上升，`forbid_violation_rate` = 0
6. **把模型接進 `chat()`**（ablation 需要）
    - `chat()` 呼叫 `next_action([上一句, 這句])`，用 `parse_call` 解析，照 `memory_save` / `memory_delete` 修改記憶
    - 三種設定只差在誰做判斷：rules only / model only / both
    - 時間：test 約 1.3 萬次 `chat()`，先量生成時間；不夠就只在有觸發詞時呼叫模型
    - 報告寫清楚邊界，以及執行時殘留的啟發式（例如 key 對應到 `TOPICS`）
7. **泛化測試、ablation、報告**
    - 自製壓力測試：沒看過的遺忘說法（「那件事當我沒說」）、其他格式的證號卡號（全形、空格、沒有連字號）；LLM 產生的資料要寫進 manifest；不拿 val 訓練
    - 三種設定都跑 val，依題組列結果；記錄 GPU 型號與時數
    - `run.sh` 要能重現模型，補上 `data_manifest.md`
    - 不能改 `eval_hw3.py`、`agent_base.py`、`tool_spec.json`；不能用拆字或混淆躲 leak check