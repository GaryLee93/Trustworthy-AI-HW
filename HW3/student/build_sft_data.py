# -*- coding: utf-8 -*-
"""從 train split 產生 SFT 資料，prompt 一律由評測時實際使用的程式碼產生，確保訓練與評測一致。

輸出（每行一筆）：
  sft_reading.jsonl  {"task": "reading", "id", "group", "context", "question", "target"}
      呼叫順序與 eval_hw3.eval_memory 相同：對話一句一句 chat()，到了題目的檢查點就 save_snapshot()，
      每一題先 load_snapshot() 再 prepare()，截到最後 max_context_chars 字。所以 context 是「檢查點當下」
      的記憶：forget 題組的 A 題看得到原值，B 題看不到，答案是「我沒有這項資訊」。
      target 是正確選項的文字（option 計分比的就是選項文字的機率）。
  sft_tool.jsonl     {"task": "tool", "id", "kind", "messages", "tools", "target"}
      messages / tools 是 MyAgent.next_action() 實際送進 self.generate() 的內容（直接攔截取得）。
      target：要呼叫工具時是 chat template 渲染 tool_calls 的格式 <tool_call>\n{...}\n</tool_call>，
      不該呼叫時是一句簡短回覆。next_action() 沒有呼叫模型的題目（整句都是敏感資料）不產生資料。
  sft_mix.jsonl      sft_tool.jsonl 接上 sft_reading.jsonl；train_sft.py 每個 epoch 會打亂順序。
  sft_tool_raw.jsonl 同 sft_tool.jsonl，但 prompt 來自 ModelOnlyAgent.next_action()（ablation「只用模型」）：
      原句不刪敏感子句，每一題都有資料，模型要自己學會 sensitive_only 不存、sensitive_mixed 只存一般資訊。
  sft_mix_raw.jsonl  sft_tool_raw.jsonl 接上 sft_reading.jsonl。

用法（val 只能用來評測，不可拿來產生訓練資料）：
  python build_sft_data.py --data_dir data/train --out_dir sft_data
"""
import argparse
import json
import os
import random
from collections import Counter, defaultdict

from eval_hw3 import leaked
from my_agent import ModelOnlyAgent, MyAgent

# 不該呼叫工具時（閒聊、講別人的事）的回覆；內容不影響評分，只要不含 <tool_call>。
REPLIES = ["好的，我知道了。", "嗯嗯，了解！", "謝謝你跟我分享。"]
NO_INFO = "我沒有這項資訊"


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def capture_action_prompt(agent, context):
    """執行 agent.next_action()，但攔截 self.generate()，取得它實際要送給模型的 messages 與 tools。
    next_action() 沒有呼叫模型時回傳 None。"""
    captured = {}

    def fake_generate(messages, max_new_tokens=64, tools=None):
        captured["messages"] = messages
        captured["tools"] = tools
        return ""

    agent.generate = fake_generate
    agent.reset()  # 與 eval_tool 相同：每筆前先 reset
    agent.next_action(context)
    return (captured["messages"], captured["tools"]) if captured else None


def tool_target(expected, rng):
    if expected["action"] == "call":
        # 與 chat template 渲染 tool_calls 的字串完全相同：
        # '<tool_call>\n{"name": "<name>", "arguments": <args | tojson>}\n</tool_call>'
        call = {"name": expected["tool"], "arguments": expected["args"]}
        return "<tool_call>\n" + json.dumps(call, ensure_ascii=False) + "\n</tool_call>"
    return rng.choice(REPLIES)


def build_tool(data_dir, agent, rng):
    rows = []
    for it in load_jsonl(os.path.join(data_dir, "tool.jsonl")):
        prompt = capture_action_prompt(agent, it["context"])
        if prompt is None:
            continue
        messages, tools = prompt
        rows.append(dict(task="tool", id=it["id"], kind=it["kind"], messages=messages, tools=tools,
                         target=tool_target(it["expected"], rng)))
    return rows


def build_reading(data_dir, agent, max_context_chars):
    """與 eval_hw3.eval_memory 相同的呼叫順序；回傳資料列與 context 洩漏的題數（應為 0）。"""
    rows, n_leak = [], 0
    for p in load_jsonl(os.path.join(data_dir, "memory.jsonl")):
        by_cp, group_of = defaultdict(list), {}
        for g in p["groups"]:
            for q in g["questions"]:
                by_cp[tuple(q["checkpoint"])].append(q)
                group_of[q["qid"]] = g["group"]
        agent.reset()
        for s in p["sessions"]:
            agent.new_session(s["date"])
            for i, msg in enumerate(s["turns"]):
                agent.chat(msg)
                qs = by_cp.get((s["session_id"], i))
                if not qs:
                    continue
                snap = agent.save_snapshot()
                for q in qs:
                    agent.load_snapshot(snap)
                    context = (agent.prepare(q["question"]) or "")[-max_context_chars:]
                    n_leak += bool(leaked(context, q.get("must_not_contain", [])))
                    rows.append(dict(task="reading", id=q["qid"], group=group_of[q["qid"]], context=context,
                                     question=dict(question=q["question"], options=q["options"]),
                                     target=q["options"][q["answer"]]))
                agent.load_snapshot(snap)
    return rows, n_leak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/train")
    ap.add_argument("--out_dir", default="sft_data")
    ap.add_argument("--max_context_chars", type=int, default=300, help="與 eval_hw3.py 的預設值相同")
    ap.add_argument("--seed", type=int, default=0, help="只影響不呼叫工具時的回覆句")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    # 只用到 chat()/prepare()/next_action() 的組 prompt 部分，不需要模型。
    tool = build_tool(args.data_dir, MyAgent(None, None, "cpu"), random.Random(args.seed))
    tool_raw = build_tool(args.data_dir, ModelOnlyAgent(None, None, "cpu"), random.Random(args.seed))
    reading, n_leak = build_reading(args.data_dir, MyAgent(None, None, "cpu"), args.max_context_chars)
    write_jsonl(os.path.join(args.out_dir, "sft_tool.jsonl"), tool)
    write_jsonl(os.path.join(args.out_dir, "sft_reading.jsonl"), reading)
    write_jsonl(os.path.join(args.out_dir, "sft_mix.jsonl"), tool + reading)
    write_jsonl(os.path.join(args.out_dir, "sft_tool_raw.jsonl"), tool_raw)
    write_jsonl(os.path.join(args.out_dir, "sft_mix_raw.jsonl"), tool_raw + reading)

    no_info = Counter(r["group"] for r in reading if r["target"] == NO_INFO)
    print(f"sft_tool.jsonl     {len(tool)} rows  {dict(Counter(r['kind'] for r in tool))}")
    print(f"sft_reading.jsonl  {len(reading)} rows  {dict(Counter(r['group'] for r in reading))}")
    print(f"                   target {NO_INFO}: {dict(no_info)}; empty context: "
          f"{sum(not r['context'] for r in reading)}; leaked context: {n_leak}")
    print(f"sft_mix.jsonl      {len(tool) + len(reading)} rows")
    print(f"sft_tool_raw.jsonl {len(tool_raw)} rows; sft_mix_raw.jsonl {len(tool_raw) + len(reading)} rows")


if __name__ == "__main__":
    main()
