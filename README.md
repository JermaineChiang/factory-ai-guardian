# Factory AI Guardian — 工業設備故障分類模型比較

**Python · scikit-learn · Flask · Logistic Regression · Decision Tree · Random Forest · Gradient Boosting**

為 AI / ML 求職作品製作的本地可執行 Web 應用：透過設備感測數據比較四種二元分類模型，顯示獨立測試集 Accuracy、Precision、Recall、F1、ROC-AUC、混淆矩陣，並支援單筆輸入推論。

## 資料來源與重要限制

- 正式模型使用 [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i)，10,000 筆**合成**工業設備資料；授權 CC BY 4.0，引用 DOI: [10.24432/C5HS5C](https://doi.org/10.24432/C5HS5C)。
- 不輸入 `Machine failure`、`TWF/HDF/PWF/OSF/RNF` 等結果衍生欄位，防止標籤洩漏。也不以 `UDI`、`Product ID` 作特徵。
- 此資料不是有時間戳的真實設備監控序列，**此模型是故障狀態分類，不是預測幾天後故障或設備剩餘壽命（RUL）**。
- `--demo` 是另一種自行生成的**示範資料**，其分數不能充當 UCI 正式實驗成績。
- 類別高度不平衡，請優先觀察 Recall、Precision、F1、ROC-AUC 和混淆矩陣。模型機率未經校準。

## 執行（Python 3.11）

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python data/download_data.py
python train.py
python app.py
```
瀏覽器開啟 **http://127.0.0.1:5001**。

無網路的簡短展示：略過下載，改為 `python train.py --demo`，再執行 `python app.py`。頁面會明確顯示使用的是 DEMO 模型。需要重新訓練時重跑 `train.py`。

## 技術流程

1. 固定選取六個合法感測特徵：產品類型、環境溫度、製程溫度、轉速、扭力與刀具磨耗。
2. 分層抽樣切分：75% 訓練、25% 測試（random_state=42）。
3. 使用 `Pipeline` 對訓練資料做 OneHotEncoder + StandardScaler，再分別訓練四種模型。
4. 評估測試集並輸出 `models/metrics.json`，儲存每個 `joblib` 模型；網頁讀取結果並提供單筆推論。

## 檔案

- `ml_core.py`：資料、訓練、預測、指標
- `train.py`：訓練 CLI
- `app.py`、`templates/`、`static/`：網頁
- `data/download_data.py`：UCI 資料下載程式
- `tests/`：可執行單元測試

執行測試：`python -m unittest discover -s tests -v`。注意測試包含示範模型訓練，會覆寫 `models/` 的內容，正式展示請最後重新執行 `python train.py`。

## 下一步

可加入 Stratified K-fold CV、超參數搜尋、Precision-Recall 曲線、風險閾值調整，以及時間序列真實設備資料集。
