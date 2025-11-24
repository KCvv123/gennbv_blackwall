# GenNBV 伺服器部署指南

這份指南將教您如何將專案推送到伺服器並使用 Docker 進行部署。

## 1. 準備工作 (伺服器端)

在您的伺服器上，您需要安裝以下軟體：
*   **Docker**: 用於運行容器。
*   **NVIDIA Container Toolkit**: 讓 Docker 可以使用 GPU。

## 2. 您需要推送什麼？ (What to push)

**重點：您需要推送「您的專案代碼」，但不需要推送「Isaac Lab 函式庫」。**

### ✅ 需要推送 (您的專案檔案)
您必須將 `GenNBV` 資料夾內的這些檔案傳到伺服器：
*   `gennbv_lab/` (我們剛寫好的新代碼)
*   `resources/` (無人機模型與資產)
*   `Dockerfile` (部署設定檔)
*   `requirements.txt` (Python 依賴)
*   `gennbv/` (舊代碼，如果還需要參考)

### ❌ 不需要推送 (巨大的依賴庫)
*   `IsaacLab/` (這個資料夾很大，且 Docker 裡面已經內建了，所以**不要**傳)
*   `logs/` (本機的訓練紀錄不需要傳)
*   `.git/` (版本控制檔通常不需要)

---

### 方式 A: 使用 Git (推薦)
如果您有使用 Git，請確保您的 `.gitignore` 忽略了 `IsaacLab/`。
然後在伺服器上 clone 您的專案：
```bash
git clone <your-repo-url>
cd GenNBV
```

### 方式 B: 使用 SCP (直接複製)
如果您沒有用 Git，可以使用 `scp` 將資料夾複製到伺服器 (請排除 IsaacLab 資料夾)：
```bash
# 在您的本機執行 (假設您在 GenNBV 的上一層目錄)
# --exclude 參數很重要，避免傳輸巨大的 IsaacLab 資料夾
rsync -av --exclude='IsaacLab' --exclude='.git' --exclude='logs' GenNBV/ user@your-server-ip:~/GenNBV/
```

## 3. 部署環境 (Build & Run)

在伺服器上進入 `GenNBV` 目錄後，執行以下步驟：

### 步驟 0: 建立 Isaac Lab 基礎映像檔 (必要)
由於官方映像檔需要權限，且為了避免上傳巨大的 IsaacLab 原始碼，我們直接在 Server 上下載官方版本來建立基礎映像檔。

1.  **在 Server 上** 下載 Isaac Lab：
    ```bash
    cd ~/GenNBV
    # 下載官方 Isaac Lab (這不會影響您的專案，因為它在 .gitignore 裡)
    git clone https://github.com/isaac-sim/IsaacLab.git
    ```

2.  進入 IsaacLab 目錄並建立基礎映像檔：
    ```bash
    cd IsaacLab
    # 使用官方提供的腳本建立 base image (這會花一點時間下載 Isaac Sim)
    python docker/container.py start
    ```
    *   **重要：** 當它問 `Would you like to enable it? (y/N)` (是否開啟 X11 轉發) 時，請選 **`N`** (否)。因為我們是在 Server 上純文字介面操作，不需要圖形介面。
    *   注意：這個指令會建立並啟動容器。
    *   當您看到進入容器的 Shell (類似 `root@...:/workspace/isaaclab#`) 後，請輸入 `exit` 退出。
    *   這時候 `isaac-lab-base:latest` 這個映像檔就已經建立好了！

3.  回到 GenNBV 目錄：
    ```bash
    cd ~/GenNBV
    ```

### 步驟 1: 構建專案映像檔
這會根據 `Dockerfile` 建立一個包含您所有代碼和依賴的環境。
```bash
docker build -t gennbv-lab .
```
*(注意：這會自動下載 Isaac Lab 的基礎映像檔，可能需要一點時間)*

### 步驟 2: 運行訓練
使用以下指令啟動容器並開始訓練：
```bash
docker run --gpus all -it --rm \
    -e ACCEPT_EULA=Y \
    -v $(pwd):/workspace/GenNBV \
    gennbv-lab \
    /workspace/isaaclab/_isaac_sim/python.sh gennbv_lab/train.py --num_envs 4096 --headless
```

**參數說明：**
*   `--gpus all`: 讓容器使用所有 GPU。
*   `-v $(pwd):/workspace/GenNBV`: 將伺服器當前目錄掛載到容器內。這樣訓練產生的 log 或模型權重會直接保存在伺服器硬碟上，不會隨容器消失。
*   `--headless`: 在沒有螢幕的伺服器模式下運行。

    ```

### 步驟 3: 清除憑證 (安全起見)
如果您是與他人共用此 Linux 帳號，建議在 build 完之後登出，以免他人使用您的 Token：
```bash
docker logout ghcr.io
```

## 常見問題

**Q: 為什麼不需要推 IsaacLab 資料夾？**
A: 因為我們的 `Dockerfile` 使用了 `FROM ghcr.io/isaac-sim/isaac-lab:latest`。這表示我們是基於官方已經安裝好 Isaac Lab 的映像檔來疊加您的代碼。這樣可以讓您的專案更輕量，傳輸更快。

**Q: 如果我修改了代碼怎麼辦？**
A: 
1. 如果您使用了 `-v` 掛載 (如上所示)，修改伺服器上的代碼後，**不需要**重新 build，直接重新 run 即可。
2. 如果您增加了新的 python 套件依賴 (修改了 requirements.txt)，則需要重新執行 `docker build -t gennbv-lab .`。
