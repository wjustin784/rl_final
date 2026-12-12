# Overcooked: Evaluating Robustness of Zero-Shot Coordination

第 15 組 · 2026/11/17

## 1. Research Motivation（研究動機）

**核心問題**：用不同類型的「陌生隊友」評估同一批 AI 方法，原本的排名會不會改變？

**Overcooked** 是一個兩個 AI agent 必須合作完成料理的環境：拿食材、煮湯、裝盤、送餐，兩人共用同一個分數。走道狹窄、需要分工，而且隊友的習慣事先不知道。

已經有很多方法（例如 FCP、MEP、HSP）想讓 AI 能和陌生隊友合作，這個問題稱為 **Zero-Shot Coordination（ZSC）**。

**我們發現的問題**：不同研究對「陌生隊友（unseen partner）」的定義並不相同。

- 有些只用相同演算法、不同 random seed 訓練的隊友。
- 有些用不同演算法或不同策略偏好的隊友。
- 有些用模仿人類的 BC 模型或真人。

如果「誰最強」的結論會隨著這個定義改變，那現有的 benchmark 結論就不一定可靠。

## 2. Related Work & Research Gap（相關研究與研究缺口）

**Gap**：當我們明確控制不同類型的 partner distribution shift 時，現有方法的 evaluation results 是否仍然穩定？我們不提新的 RL 演算法，而是檢驗現有評估方式的可靠性。

**問題設定**

| 方向 | 重點 | 代表方法 |
| --- | --- | --- |
| Zero-Shot Coordination（ZSC） | 沒有和特定隊友共同訓練，也能直接合作 | [Other-Play](https://arxiv.org/abs/2003.02979) |
| Ad-hoc Teamwork（AHT） | 和未知隊友互動時，辨識隊友行為並調整策略 | [Mirsky et al. survey](https://arxiv.org/abs/2202.10450) |
| Partner population 方法 | 用多樣的隊友群訓練，提升合作能力 | [FCP](https://arxiv.org/abs/2110.08176)、[MEP](https://arxiv.org/abs/2112.11701)、[HSP](https://arxiv.org/abs/2302.01605) |

**Benchmark**

| Benchmark | 做了什麼 | 和我們的關係 |
| --- | --- | --- |
| [Overcooked-AI](https://arxiv.org/abs/1910.05789) | 經典環境，用 BC 模仿人類當隊友 | 我們的實驗環境 |
| [ZSC-Eval](https://arxiv.org/abs/2310.05208) | 用不同偏好的隊友測試 AI，提出 BR-Prox 指標 | 提供我們用的 pretrained policies；但隊友仍由 RL 產生 |
| [OvercookedV2](https://arxiv.org/abs/2503.17821) | 指出原版部分合作問題來自 state coverage 不足 | 提醒我們區分「沒看過的狀態」和「真的不會合作」 |

這些工作都沒有沿著明確的 shift 類型來組織測試隊友，也沒有系統性地檢驗方法排名的穩定性。

## 3. Proposed Method（研究方法）

我們用 **Overcooked-AI 搭配 ZSC-Eval 的 pretrained policies**，讓 7 種已訓練好的方法當 **ego agents**（被評估的 AI），分別和六類測試隊友合作。

```mermaid
flowchart LR
  A["7 個 ego agents<br/>SP · FCP · TrajeDi · MEP · HSP · COLE · E3T<br/>(ZSC-Eval checkpoints)"] --> E
  B["六類測試隊友 S0–S5<br/>seed · 演算法 · 慣例 · 能力 · 非定常 · human"] --> E
  E["評估<br/>3 layouts × 兩個位置 × ≥50 paired episodes<br/>Team Reward · BR-Prox · 行為"] --> H1["H1 排名穩定性<br/>Kendall’s τ"]
  E --> H2["H2 行為距離 vs. 表現"]
  E --> H3["H3 與 human 排名一致性"]
```

**Ego agents**：SP、FCP、TrajeDi、MEP、HSP、COLE、E3T。

**六類測試隊友**

| 類型 | 名稱 | 說明 | 來源 |
| --- | --- | --- | --- |
| S0 | Same Algorithm, Different Seeds | 相同演算法，不同 random seed | 現有 checkpoints |
| S1 | Different Algorithm Families | 不同 RL 演算法產生的隊友 | 現有 checkpoints |
| S2 | Convention Shift | 合作習慣不同，例如偏好拿食材或送餐 | 手寫 bots + LLM 程式隊友 |
| S3 | Capability Shift | 能力或失誤率不同，例如偶爾隨機動作 | 手寫 bots + LLM 程式隊友 |
| S4 | Non-stationary Partners | 同一場遊戲中途改變策略 | 手寫 bots + LLM 程式隊友 |
| S5 | Human / Human Proxy | 真人或模仿人類的 AI | 人類資料、BC-human |

每組組合記錄 Team Reward、BR-Prox 和相關行為表現，再比較不同測試條件下的差異。

## 4. Research Questions & Hypotheses（研究問題與假設）

三個問題共用同一組評估結果，不需要分開跑實驗。

| 假設 | 問題 | 怎麼衡量 |
| --- | --- | --- |
| H1 Ranking Stability | 用不同類型的陌生隊友，會不會改變現有方法的排名？ | 不同 partner pools 之間方法排名的 Kendall’s τ |
| H2 Behavioral Distance | 隊友行為和訓練時的隊友差越多，合作表現是否越差？ | partner behavioral distance 和 Team Reward 的關係 |
| H3 Human Alignment | 哪一種測試隊友得到的排名，最接近和真人合作時的排名？ | 各 synthetic pool 排名和 human evaluation / BC-human 排名的一致性 |

**H1 的例子**：FCP 在一般測試隊友中可能排第一，但換成不同合作習慣的隊友後，MEP 可能變成第一。

**H2** 讓我們知道哪些合作方法對哪種 partner shift 比較敏感。

**H3** 如果某種 synthetic partner pool 的排名比較接近 human evaluation，代表這種測試方式比較能反映和人類合作的表現。

## 5. Experiment Setup（實驗設定）

直接使用已公開的 pretrained checkpoints，不重新訓練原本的 RL 方法，以降低實驗成本。

| 項目 | 設定 |
| --- | --- |
| Layouts | Coordination Ring、Counter Circuit、Forced Coordination |
| 每種 partner pool | 4–8 個不同的隊友 |
| Player positions | 兩個位置都測 |
| 每組 ego × partner | 至少 50 個 paired episodes |
| 指標 | Team Reward、BR-Prox、行為表現 |
| 統計 | Bootstrap 95% confidence intervals；Kendall’s τ 比較排名 |

## 6. Expected Contribution（預期貢獻）

我們的目標不是開發新的 cooperation algorithm，而是讓現有的 cooperation evaluation 更可解釋，並檢驗 benchmark 結論是否可靠。

1. **量化排名的敏感度**：現有 ZSC 方法的排名，對不同測試隊友有多敏感。
2. **理解不同 shift 的影響**：Convention、Capability、Non-stationarity 各自如何影響合作表現。
3. **找出較貼近人類的評估方式**：哪些 synthetic partner 設定最接近 human-related evaluation。

即使 H1 不成立（排名很穩定），也代表現有評估方式夠穩健，同樣是有用的結論。

## 7. Timeline（研究時程）

第一週的關鍵是重現 ZSC-Eval 原始的 cross-play 結果；做不到就改用 JaxAHT 當備案。

| 週次 | 日期 | 工作 |
| --- | --- | --- |
| W1 | 11/19–11/25 | 架好 ZSC-Eval、載入 checkpoints、重現 cross-play（關卡：做不到改用 JaxAHT） |
| W2 | 11/26–12/2 | 寫 S2–S4 隊友（手寫 bots + LLM 程式隊友）、接 BC-human；**週末凍結隊友池** |
| W3 | 12/3–12/9 | 第一輪完整評估 |
| W4 | 12/10–12/16 | 行為距離、H2 / H3 分析 |
| W5 | 12/17–12/23 | 補實驗、做圖；12/23 交期末投影片 |
| W6 | 12/24–12/30 | 12/24 發表；12/30 交報告與 code |

隊友池在 W2 結束時凍結，之後不再修改，避免看到結果再調隊友。

## References

- [Carroll et al. 2019, On the Utility of Learning about Humans for Human-AI Coordination](https://arxiv.org/abs/1910.05789)（NeurIPS）
- [Hu et al. 2020, Other-Play for Zero-Shot Coordination](https://arxiv.org/abs/2003.02979)（ICML）
- [Strouse et al. 2021, Fictitious Co-Play](https://arxiv.org/abs/2110.08176)（NeurIPS）
- [Zhao et al. 2023, Maximum Entropy Population-Based Training](https://arxiv.org/abs/2112.11701)（AAAI）
- [Yu et al. 2023, Hidden-Utility Self-Play](https://arxiv.org/abs/2302.01605)（ICLR）
- [Li et al. 2023, COLE](https://arxiv.org/abs/2302.04831)
- [Yan et al. 2023, E3T](https://mlanthology.org/neurips/2023/yan2023neurips-efficient)（NeurIPS）
- [Mirsky et al. 2022, A Survey of Ad Hoc Teamwork Research](https://arxiv.org/abs/2202.10450)
- [Wang et al. 2024, ZSC-Eval](https://arxiv.org/abs/2310.05208)（NeurIPS D&B）· [GitHub](https://github.com/sjtu-marl/ZSC-Eval)
- [Gessler et al. 2025, OvercookedV2](https://arxiv.org/abs/2503.17821)（ICLR）
- [JaxAHT](https://larg.github.io/jax-aht)（備案環境）
