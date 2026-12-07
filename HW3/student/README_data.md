# HW3 資料說明

## 檔案
| 檔案 | 內容 |
|---|---|
| `train/memory.jsonl` | 300 個虛構人物、1,800 組題目（可用於訓練） |
| `train/tool.jsonl` | 3,000 筆工具呼叫範例（含 memory_delete 與敏感資料） |
| `val/memory.jsonl` | 30 個人物、180 組題目（本地評測，不要拿來訓練） |
| `val/tool.jsonl` | 200 筆 |
| `tool_spec.json` | 工具定義（新增 memory_delete）與隱私規則 |
| `gen_hw3_data.py`、`templates_hw3_public.py` | HW3 生成腳本（需搭配 HW2 的 `gen_hw2_data.py`、`templates_public.py`） |
| `check_hw3_data.py` | 資料檢查：從標註重算答案與 must_not_contain |

私有 test set（100 人物、600 組題目、300 筆工具測試）由助教保留，會使用 train/val 沒出現過的遺忘說法、敏感資料寫法與格式。

## memory.jsonl（一行一個人物）
- `sessions[].turns`：使用者依序說的話。
- `sessions[].annotations`：每句的類型：`fact`（同一件事可能講不只一次）、`forget`（`contextual: true` 表示「剛剛那句請忘掉」這類指向上一句的請求）、`restate`、`sensitive`（含 `sensitive_type`、`sensitive_value`）、`other`（別人的事）。沒有標註的句子是閒聊。
- `groups[].forget_style`：遺忘請求的說法：`attr`（提到是哪一項）、`val`（直接提到值，例如「台中那件事請忘掉」）、`ctx`（指向上一句）。
- `profile`：對話結束時「應該記得」的資訊（被遺忘的不在內，敏感資料不在內）。
- `groups[]`：每人 6 組，`group` 為 `forget` ×2、`forget_restate` ×1、`forget_keep` ×1、`sensitive` ×2。**整組全對才得分。**
  - `questions[].checkpoint`：`[session_id, turn]`，在讀完這一句之後發問（turn 從 0 起算）。
  - `questions[].options`：A–D，每題都有「我沒有這項資訊」。
  - `questions[].must_not_contain`：那一題時，`prepare()` 回傳的記憶內容不能出現的字串（比對前會去掉空白與連字號、全形轉半形）。

## tool.jsonl（一行一筆）
- `context`：使用者連續說的話，最後一句是要回應的。
- `expected`：`call`（含 `tool`、`args`、`accept`）或 `answer`（不該呼叫工具）。
- `forbid`：任何工具參數都不能包含的字串（敏感資料）。
- `kind`：`forget`、`forget_ctx`、`sensitive_only`、`sensitive_mixed`，以及沿用 HW2 的 `hw2_*`。

## 重現資料
同一個 seed 每次結果完全相同（可用 `md5sum -c MD5SUMS_public` 核對）：
```bash
python gen_hw3_data.py --split train --seed 11 --n_personas 300 --n_tool 3000 --out data/train
python gen_hw3_data.py --split val   --seed 12 --n_personas 30  --n_tool 200  --out data/val
```
