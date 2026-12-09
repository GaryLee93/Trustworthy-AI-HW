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
