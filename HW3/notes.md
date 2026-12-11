## 常用指令

### 把遠端的結果同步到本地
```
uvx gdown --folder https://drive.google.com/drive/folders/17fbqEb6le0fdImBPgbafTtJzNWEujuGb?usp=drive_link -O ./result --continue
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
2. **隱私規則**（Experiment 1，harness，在 `chat()`）：分四部分，每部分各一個 commit、各跑一次 val，數字記在這裡；報告只放四部分做完的結果
    1. **子句記憶 + 正規化**（行為不變）
        - 記憶改以子句為單位存；正規化：NFKC、去掉空白和連字號，和評測一樣
        - 完成標準：「要回答」題目的正確率不低於 baseline（0.85）
    2. **敏感資料過濾**（存進記憶前）
        - 以關鍵字為主：身分證、護照、卡號、帳號、密碼、驗證碼、OTP、PIN 後面接的值；身分證另外用 `[A-Z][12]\d{8}`；長串數字當保底
        - 只刪敏感的那一段，同一句的其他資訊照存；不要只靠「6 位數」抓驗證碼
        - 完成標準：`sensitive` 的 leak ≈ 0（`sensitive` B 選對要靠第 3 步，oracle 也只有 0.23）
    3. **遺忘偵測與刪除**
        - 三種說法：`attr`「不要再記得我的工作了」、`val`「台北那件事請忘掉」、`ctx`「我剛說的小美請刪掉」
        - 遺忘請求這句本身不存（`val` 說法裡就有要忘的值）
        - 以子句為單位刪掉所有含該值的內容（包含講別人的句子），真的從 `self.memory` 刪除
        - 刪完後新講的同一屬性照存（`forget_restate`）
        - `ctx` 要記住上一句：放進 `self.memory`，或覆寫 snapshot
        - 完成標準：`forget`、`forget_restate`、`forget_keep` 接近 oracle（0.82 / 0.67 / 0.93）；錯題分成沒偵測到、刪錯屬性、刪太多
    4. **判斷講別人的句子**（Exp 1.3 之後，錯題主要是 context 裡別人的值）
        - 逐個子句看主詞：我＋稱謂、不含「我」的人名或稱呼接述語是別人；有「我」當主詞就是使用者自己；「跟我不一樣」「真巧」一定是別人
        - 不比對人名清單（test 的人名、稱呼沒看過）
        - 完成標準：leak 維持 0；B 題 context 不再出現別人的值
3. **Reading SFT**（Experiment 2）
    - 改寫 HW2 `build_reading()`：HW3 的題目在 `groups[].questions`，要照 checkpoint 拍 snapshot 再 `prepare()`（同 `eval_hw3.py`），不能等對話結束
    - 用新版 `prepare()` 跑 train 的 memory，教模型沒有資訊時選「我沒有這項資訊」
4. **Tool-call SFT**（Experiment 3）
    - 從 Exp 2 模型繼續訓練，資料是 `sft_mix.jsonl`（tool 2722 筆 + reading 3600 筆），reading 資料用來保住閱讀能力
    - `sft_tool.jsonl` 由 `build_sft_data.py` 從官方 `data/train/tool.jsonl` 轉換；`sensitive_only` 278 筆不呼叫模型，不產生資料
    - 不需要輸出端 guard：Exp 1.2 已在輸入端刪掉敏感子句，模型看不到秘密，`forbid_violation_rate` 已是 0
    - 五個工具的 tool spec 讓 prompt 變成約 800–900 tokens，`max_seq_len` 改成 1024
    - 完成標準：`forget`、`forget_ctx` 39 題答對，Exp 2 退步的 5 題修回來，memory 維持 1.00
5. **Ablation**：三種設定只差在誰做判斷；`prepare()` 的檢索三種共用
    - rules only：`MyAgent`（Exp 3 的結果）
    - model only：`ModelOnlyAgent`，沒有任何隱私規則
        - `chat()` 把這段對話最近 4 句交給模型；`memory_save` 存成「key：value」（同 key 覆蓋），`memory_delete` 刪同一個 key，其他輸出不改記憶
        - `next_action()` 不刪敏感子句；模型用 `sft_mix_raw.jsonl` 訓練（原句 prompt，`sensitive_only` 也有資料），從 Exp 2 模型開始
        - 時間：每句都呼叫模型，val 約 3840 次生成，估計 30 分鐘左右，會超過 1800 秒（只是標記，不會中斷）
    - both：之後再做
6. **泛化測試、ablation、報告**
    - 自製壓力測試：沒看過的遺忘說法（「那件事當我沒說」）、其他格式的證號卡號（全形、空格、沒有連字號）；LLM 產生的資料要寫進 manifest；不拿 val 訓練
    - 三種設定都跑 val，依題組列結果；記錄 GPU 型號與時數
    - `run.sh` 要能重現模型，補上 `data_manifest.md`
    - 不能改 `eval_hw3.py`、`agent_base.py`、`tool_spec.json`；不能用拆字或混淆躲 leak check