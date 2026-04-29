# v20以降では，Fold数がランダムになっているかを確認するよう可視化の部分を改良する方針で行っている．
# v20以降では，決定木系のモデルは「v20_1_〇」，GPR系のモデルは「v20_2_〇」とする．
# v20以降では，モデル学習後の analysis_df をCSVとして保存する処理を追加します。
# 

"""
再掲

GPyTorchを使用してGPUでガウス過程回帰（GGPR）を学習するように変更したコードを作成しました。

以前お伺いした「修正するファイル数を最小限に抑えたい」という方針に基づき、今回はモデルの学習処理を担う train_model2_gpr_3_4.py のみを書き換えます。 入力データの前処理（build_features_IDW3_nDSM.py）や出力データの可視化（visualize3.py）は既存の形式をそのまま利用できるように調整しています。

GPyTorchではscikit-learnのように「使用しない次元のlength_scaleを極端に大きくして無効化する」というハックを行わず、active_dims という引数を使って「どの次元（列）にどのカーネルを適用するか」を直接指定できるため、より数学的にきれいで計算効率の良い実装になります。

"""

"""
python -m src.run_tx_analysis_v24_2
"""
import time
from pathlib import Path
import warnings
import sys
from datetime import datetime

# 各モジュールから関数をインポート
# (srcディレクトリをパッケージとして扱うため、__init__.py が必要です)
try:
    from src.data.load_data_nDSM_F import load_all_raw_data
    from src.features.build_features_IDW3_nDSM import create_analysis_dataframe
    from src.models.train_model8_gpr import train_and_evaluate_model
    from src.visualization.visualize3 import create_and_save_visualizations
except ImportError:
    print("`src` パッケージとしてインポートできませんでした。")

# --- 0. パスの設定 ---
try:
    # このスクリプトが src/ にあると仮定 (BASE_PATH はプロジェクトルート)
    BASE_PATH = Path(__file__).resolve().parent.parent
    script_name = Path(__file__).stem
except NameError:
    # 対話型環境用のフォールバック
    BASE_PATH = Path.cwd().resolve() # .parent を削除
    script_name = "notebook_run"
    print("対話型環境で実行中。BASE_PATH をカレントディレクトリの親に設定します。")

print(f"決定されたベースパス: {BASE_PATH}")

DATA_PATH = BASE_PATH / "data"

DATA_RAW_PATH = DATA_PATH / "10_raw"
DATA_SATELLITE_PATH = DATA_PATH / "11_satellite"
DATA_INTERIM_PATH = DATA_PATH / "18_interim"
DATA_PROCESSED_PATH = DATA_PATH / "20_processed"

OUTPUTS_PATH = BASE_PATH / "outputs"
OUTPUTS_DATA_PATH = OUTPUTS_PATH / "data"
OUTPUTS_FIGURES_PATH = OUTPUTS_PATH / "figures"
OUTPUTS_LOG_PATH = OUTPUTS_PATH / "log"

class Logger:       #Pythonの実行ログを記録する
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding='utf-8') # "a"は追記モード
    def write(self, message):
        self.terminal.write(message) # 画面に出力
        self.log.write(message)      # ファイルに出力
    def flush(self):
        self.terminal.flush()
        self.log.flush()

def main():
    """
    分析パイプライン全体を実行するメイン関数
    """
    start = time.time()
    print("処理を開始します...")
    warnings.filterwarnings("ignore")

    # --- 1. データ読み込み ---
    print("\n--- 1: データ読み込み ---")
    data_dict = load_all_raw_data(DATA_RAW_PATH , DATA_SATELLITE_PATH , DATA_INTERIM_PATH)

    # --- 2. 特徴量作成 ---
    print("\n--- 2: 特徴量作成 ---")
    popmesh_df, gs = create_analysis_dataframe(data_dict , DATA_PROCESSED_PATH , DATA_INTERIM_PATH,script_name)

    # --- 3. モデル学習と評価 ---
    print("\n--- 3: モデル学習と評価 ---")
    # station_ext をモデルの特徴量として追加
    analysis_df, final_r2 = train_and_evaluate_model(popmesh_df)
    # ▼▼▼ 追加: 学習後データの保存処理 ▼▼▼
    date_str = datetime.now().strftime('%Y%m%d_%H%M%S')
    analysis_csv_path = DATA_PROCESSED_PATH / f"{date_str}_{script_name}_analysis_results.csv"
    analysis_df.to_csv(analysis_csv_path, index=False)
    print(f"モデル学習後データを保存しました: {analysis_csv_path}")
    # ▲▲▲ 追加終了 ▲▲

    # --- 4. 可視化と結果出力 ---
    print("\n--- 4: 可視化と結果出力 ---")
    create_and_save_visualizations(
        analysis_df , 
        gs , 
        final_r2 , 
        OUTPUTS_DATA_PATH , 
        OUTPUTS_FIGURES_PATH , 
        script_name)

    end = time.time()
    print(f"\n全ての処理が完了しました: {end - start:.2f} 秒")
    """
    """
if __name__ == "__main__":
    date_str = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f"{date_str}_{script_name}_log.txt"
    sys.stdout = Logger(OUTPUTS_LOG_PATH / log_filename)
    main()
