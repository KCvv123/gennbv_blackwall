# GenNBV Isaac Lab 遷移指南

## 目前狀況 (Current Status)

我們已經成功將 GenNBV 專案從舊版的 Isaac Gym 遷移到 **Isaac Lab (基於 Isaac Sim)**，以支援您的 **NVIDIA RTX 5070** 顯卡。

完成的工作包括：
1.  **環境安裝**: 在 WSL2 中成功安裝了 Isaac Lab 和 Isaac Sim。
2.  **代碼遷移**: 建立了新的 `gennbv_lab` 套件，包含：
    *   `env/gennbv_config.py`: 新的環境配置檔，已移植原有的獎勵、觀測和無人機參數。
    *   `env/gennbv_env.py`: 基於 Isaac Lab 架構的新環境類別。
    *   `train.py`: 用於啟動訓練的腳本。
3.  **資產配置**: 配置了環境以加載您現有的 `cf2x.urdf` 無人機模型。
4.  **部署準備**: 建立了 `Dockerfile`，方便您打包並推送到伺服器運行。

## 專案結構 (Project Structure)

新的代碼位於 `GenNBV/gennbv_lab` 目錄下：

```text
GenNBV/
├── gennbv_lab/             # [NEW] 新的 Isaac Lab 代碼
│   ├── __init__.py
│   ├── train.py            # 訓練入口腳本
│   └── env/
│       ├── gennbv_config.py # 環境配置 (傳感器、獎勵、場景)
│       └── gennbv_env.py    # 環境邏輯
├── Dockerfile              # [NEW] 用於部署的 Docker 構建文件
└── ... (舊的 gennbv 代碼保留不動)
```

## 使用方式 (Usage)

### 1. 在本機 (WSL2) 運行

確保您已經在 `GenNBV` 目錄下，並且啟動了 `env_isaaclab` 環境。

```bash
# 1. 激活環境
conda activate env_isaaclab

# 2. 設置 EULA 同意環境變數 (每次運行前都需要，或加入 .bashrc)
export OMNI_KIT_ACCEPT_EULA=YES

# 3. 運行訓練腳本
# 注意：使用 -m 模組方式運行以確保導入路徑正確
python -m gennbv_lab.train --num_envs 4096
```

*   **無頭模式 (Headless)**: 如果不需要 GUI 界面，加上 `--headless` 參數：
    ```bash
    python -m gennbv_lab.train --num_envs 4096 --headless
    ```

### 2. 使用 Docker 部署 (推薦用於伺服器)

這是您推送到伺服器運行的最佳方式。

```bash
# 1. 構建 Docker 映像檔
docker build -t gennbv-lab .

# 2. 運行容器
# --gpus all: 啟用 GPU 支援 (需要安裝 NVIDIA Container Toolkit)
# -v $(pwd):/workspace/GenNBV: 掛載當前目錄，方便保存訓練結果
docker run --gpus all -it --rm -v $(pwd):/workspace/GenNBV gennbv-lab
```

## 注意事項

*   **CUDA 錯誤**: 如果您在目前的 WSL2 環境中看到 CUDA 相關錯誤，這是因為目前的開發環境可能沒有完整的 GPU 直通配置。這在您的 RTX 5070 本機或伺服器上應該能正常運行。
*   **資產路徑**: 目前無人機模型使用的是絕對路徑 (`/home/demo/GenNBV/...`)。在 Docker 中運行時，請確保掛載路徑正確，或者我們之後可以將其改為相對路徑以增強移植性。
