# 開會講稿重點（Survey + Proposal）

> 一頁版，照順序講。投影片：<https://claude.ai/artifact/RwUeAB7hKsJKoMGXFHB4rQ>（6 頁 proposal）。
> 詳細內容和引用在 `01_survey.md`，計畫在 `G1_PLAN.md`。

## 1. 開場：先講結論（30 秒）
- 我 survey 了 Game AI 和 Finance 兩個方向，最後推薦 **Game AI 的 G1「Code vs. Weights」**。
- 理由一句話：**老師說他對 game / finance 沒興趣（L9 p.4），所以題目不能只是「把 RL 套到遊戲上」。G1 的研究問題是「程式 policy vs. 神經網路 policy 的泛化」，遊戲只是 testbed**，而且最接近老師自己的研究（LLM-GS，ICLR 2025）。

## 2. Survey 結果：Game AI（2 分鐘）
- **大型里程碑都已經做完了**：AlphaZero、AlphaStar、OpenAI Five、Pluribus、DreamerV3（Nature 2025 挖鑽石）。共同點是需要龐大算力，我們不可能比。
- **2024–2026 新趨勢**：
  1. LLM 直接玩遊戲，但很弱。BALROG（ICLR’25）顯示 LLM 在 NetHack 幾乎沒有進展。
  2. **LLM 寫 policy 程式**：LLM-GS（ICLR’25，**孫老師實驗室**）、LLM-PSRO（IJCAI’25）、CSRO（DeepMind，AAMAS’26）。← 我們的切入點
  3. 用生成模型當遊戲引擎：GameNGen（ICLR’25）、Genie（ICML’24 Best Paper）
  4. 像人類的 AI、可調強度的 AI：吳迪融老師（guest lecturer）實驗室在 ICLR’25 有 2 篇、NeurIPS’25 有 1 篇
- **公認的問題是 opponent overfitting**：agent 只會打訓練時的對手，而且 self-play 的訓練曲線完全看不出來（Territory Paint Wars 2026；SMAC-Hard 2024）。HW3 我們也遇到同樣的現象。

## 3. Survey 結果：Finance（1 分鐘，講為什麼不選）
- 主流任務：portfolio、optimal execution、market making、hedging；最完整的綜述是 Hambly et al.（Math. Finance 2023）。
- **為什麼不選**：
  1. **Relevance 弱**：純 portfolio 問題中，自己的交易不影響價格，幾乎等於 contextual bandit。Reviewer 會問「為什麼要用 RL？」
  2. **Soundness 很難做好**：backtest overfitting、look-ahead bias、單一路徑的歷史資料。大部分「RL 賺錢」的論文都不可信。
  3. 老師明說沒興趣，而且 2025 年的新研究大多只發在 arXiv，很少主會議論文。
- 比較能做的 finance 題目是「在已知真實 regime 的合成市場裡驗證 meta-RL」，我列為備案，但不推薦。

## 4. Proposal：G1（照投影片講，約 5 分鐘）
- **Observation**：HW3 的 agent 對訓練用的 bot 勝率 90%（rusher）和 81%（sniper），換成新風格的對手就變差。
- **Question**：在相同的 observation 和相同的 interaction 預算下，LLM 寫的程式 policy 是否比 PPO 網路更能泛化到沒見過的對手？
- **Method**：
  - LLM 寫 Python policy → 打幾局 → 讀結果摘要 → 修改
  - 對照組是 PPO
  - 評估用的對手由組員盲寫、提前凍結，另外加上其他 seed 的 PPO 和專門訓練來打敗它的 exploiter
- **Hypotheses**：
  - H1：程式 policy 的 generalization gap（訓練勝率 − held-out 勝率）小 ≥10 個百分點
  - H2：把 API 名稱遮蔽，分辨優勢是來自「程式這種表示」還是「LLM 的先驗知識」
- **Novelty**：既有的 code-policy 研究都是單 agent 或回合制遊戲，重點在強度和可解釋性。**據我們所知，沒有人在即時遊戲、相同預算下比較 code 和 neural 的泛化差距。**
- **好處**：
  - 環境、bot、評估器都是 HW3 現成的，工程風險低
  - 算力需求小，最貴的是 LLM 呼叫
  - Negative result 也有價值

## 5. 要大家一起決定 / 要問 TA 的事
1. **延伸 HW3 的環境可以嗎？**（Tips p.13 寫「不要重用其他課程的作品」，HW3 是同一門課）不行的話改用 MicroRTS。
2. LLM 要用 API 還是本地模型？課程有沒有規定？
3. Negative result 可以當主要貢獻嗎？
4. 分工：誰負責 LLM 程式合成、誰負責 PPO、誰負責評估、誰負責**盲寫 held-out bots**（這個人不能看 prompt）
5. **11/18 23:59 前要把 Google Slides 連結交給 TA**，11/19 由誰上台講

## 被問到時的簡答
- **「這不就是把 LLM-PSRO 套到另一個遊戲？」** → 不是。它們是回合制，重點是強度和可解釋性；我們做的是相同預算下的受控泛化比較，加上 H2 的先驗 vs. 表示檢驗。
- **「LLM 可能看過類似的程式碼？」** → 這正是 H2 要測的，我們會把 API 名稱遮蔽。
- **「LLM 呼叫也要算力，怎麼算公平？」** → env-step 對齊（挑選程式時用掉的 rollout 也算進去），LLM 的 token 數和 GPU 時間另外報告。
- **「Astro Party 是自己的環境，可信嗎？」** → 會開源，必要時在 MicroRTS 上複製結果。
