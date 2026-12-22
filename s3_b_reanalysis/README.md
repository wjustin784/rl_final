# S3-B 既有資料重分析

> [S3 實驗索引](../experiments/s3/INDEX.md) · GitHub 精簡版省略分析圖、原始軌跡與模型。下列完整包重算及校驗步驟需另備本地資料。


先讀 [整合報告](research_report.md) 與 [假設判定](hypothesis_status.csv)。[資料盤點](data_inventory.md) 記錄來源、舊口徑與不足，[方法](metrics_definition.md) 說明事件、分母和統計，[後續工作](next_steps.md) 列出最低補充需求。六張圖與全部 CSV 放在 [results](results/)。

## 重現

在本機已備妥的工作區執行下列指令，已實際從原資料跑通。

```bash
cd $HOME/rl_final
bash s3_b_reanalysis/run.sh
```

需要 Bash、CPU、本地專案、實驗封存與現有 Python 環境。預設使用 `$HOME/miniconda3/envs/rl_assignment_3/bin/python`，可用 PYTHON 指定相容的 Python 3.10 可執行檔。run.sh 會將 repo 根目錄、`experiments/external/s3_deps` 及 `experiments/external/ZSC-Eval` 加入 PYTHONPATH，停用 CUDA，限制 BLAS 和 OpenMP 各一緒。不要以 -O 關閉 Python 的 assert。

實測 Python 3.10.22、NumPy 1.26.4、Pandas 2.2.3、SciPy 1.15.3、Matplotlib 3.10.9、Gym 0.22.0、Torch 2.14.1+cu130（CPU 執行）。其餘 harness 匯入依賴見 `experiments/s3/results/environment.txt`。Gym 會顯示既有維護警告。repo HEAD 為 `8769dea9ea71f0223bc1d16629982190428909f9`，ZSC-Eval 為 `f940869afc42b688332a385892d8dbb57a190f95`。原 REPRODUCE_RESEARCH.md 所載 policy pool revision 為 `a39b45a326c6fb9c4aee79550903a7de702c6974`。本次使用本地檔案並比對原 manifest。新抽樣固定 21645、5,000 次。重現原 B 動作依各局原 seed。

壓縮檔包含分析程式、文件、判定和所有衍生資料，不重新散布模型權重、外部套件、原始真人資料或原回放檔。解壓後放在原專案根目錄。換機完整重跑須另有 [輸入清單](results/input_sha256.csv) 中的本地封存和對應版本，因為原 S3 及 external 並未完整納入 Git。僅閱讀結果或從 CSV 重畫圖不需要這些原檔。只重畫圖時，在解壓後的上層目錄用含 NumPy、Pandas、SciPy、Matplotlib 的 Python 執行 `python s3_b_reanalysis/scripts/figures.py`。

## 程式順序

1. `scripts/extract.py` 從頭檢查資料、官方設定、規則、舊計數與 B 單步替換。產生 windows、interactions、context_windows、human_data_checks、r_checkpoint_metadata、b_tap_replay 及輸入 hash。
2. `scripts/analysis.py` 合併玩家和權重、重抽配對、計算分布、遮罩暴露與 B 操弄。window_metrics 有完整比率和原始軌跡索引。跨組摘要見 [human_r_b_comparison](results/human_r_b_comparison.csv)。
3. `scripts/diagnostics.py` 檢查重複權重、同配對方向、逐對排除、B 特定類型、視窗時序與任務分層。
4. `scripts/replay.py` 讀取原 79,560 筆短回放轉移，對照分支表並重算任務時間、團隊分數和配對區間。
5. `scripts/figures.py` 只讀輸出 CSV，驗證主要總數、缺值、分位數、效果與類別再製圖。正常結束會顯示 Six figures and source tables verified.

分析只更新本目錄 results 中同名衍生檔，不寫回既有實驗。研究決策和中文報告是針對現有快照的人工整合，資料改變時應重新解讀。SHA256SUMS 只對應交付版。驗證交付版與重新封裝的指令如下。

```bash
(cd s3_b_reanalysis && sha256sum -c SHA256SUMS)
zip -qr s3_b_reanalysis.zip s3_b_reanalysis -x '*/__pycache__/*'
unzip -tq s3_b_reanalysis.zip
```
