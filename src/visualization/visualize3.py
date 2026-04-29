# python -m src.visualization.visualize

import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from datetime import datetime

# Matplotlibの日本語フォント設定
plt.rcParams['font.family'] = 'Noto Sans CJK JP'

def create_and_save_visualizations(
    analysis_df_pred, 
    gs, 
    final_r2, 
    outputs_data_path, 
    outputs_figures_path, 
    script_name
):
    """
    分析結果のデータフレームを受け取り、
    GeoPackageとPNGマップを保存する。
    """
    
    analysis_df = analysis_df_pred.copy()
    y_column = "PTN_2020" # 目的変数の名前

    # 差分を計算
    analysis_df["diff_POP"] = analysis_df[y_column] - analysis_df["pred_POP"]

    # 'MESH_ID' と 'mesh_id' が両方存在すると、GeoPackage保存時に
    # フィールド名衝突エラーが起きるため、マージに利用した 'mesh_id' を削除します。
    if 'mesh_id' in analysis_df.columns:
        analysis_df = analysis_df.drop(columns=['mesh_id'])


    # 結果をGeoPackageファイルに出力
    output_gpkg_path = outputs_data_path / "tx_population_cv_results.gpkg"
    analysis_df.to_file(output_gpkg_path, driver='GPKG', encoding='utf-8')
    print(f"GeoPackageファイルを出力しました: {output_gpkg_path}")

    # --- マップ描画 ---
    print("可視化のためにEPSG:4326 (緯度経度) に変換します...")
    analysis_df_4326 = analysis_df.to_crs(epsg=4326)
    gs_4326 = gs.to_crs(epsg=4326)

    # レイアウトを 2x3 に変更
    fig, ((ax0, ax1, ax2), (ax3, ax4, ax5)) = plt.subplots(2, 3, figsize=(28, 16), dpi=300)
    plt.suptitle(f"{script_name}　　平均R2: {final_r2:.3f}", fontsize=24)

    # 背景描画
    axes = [ax0, ax1, ax2, ax3, ax4, ax5]
    for ax in axes:
        gs_4326.plot(ax=ax, edgecolor='black', facecolor='none', linewidth=0.7)
        ax.set_xlim(139.75, 140.20)
        ax.set_ylim(35.76, 36.13)
        ax.set_xlabel("経度", fontsize=14)
    for ax in [ax0, ax3]:
        ax.set_ylabel("緯度", fontsize=14)

    # カラーバーの範囲設定
    vmin = min(analysis_df_4326[y_column].min(), analysis_df_4326["pred_POP"].min())
    vmax = max(analysis_df_4326[y_column].max(), analysis_df_4326["pred_POP"].max())
    diff_vmax = analysis_df_4326["diff_POP"].abs().max()
    diff_vmin = -diff_vmax

    # 1. 実測値
    analysis_df_4326.plot(column=y_column, cmap="viridis", ax=ax0, legend=False, vmin=vmin, vmax=vmax)
    ax0.set_title("人口分布の実測値 (2020)", fontsize=18)
    sm0 = cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap="viridis")
    fig.colorbar(sm0, ax=ax0, orientation="vertical", fraction=0.046, pad=0.02).set_label("人口", fontsize=12)

    # 2. 予測値 (OOF)
    analysis_df_4326.plot(column="pred_POP", cmap="viridis", ax=ax1, legend=False, vmin=vmin, vmax=vmax)
    ax1.set_title("人口分布の予測値 (交差検証)", fontsize=18)
    sm1 = cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap="viridis")
    fig.colorbar(sm1, ax=ax1, orientation="vertical", fraction=0.046, pad=0.02).set_label("予測人口", fontsize=12)

    # ▼▼▼ 追加: 3. 予測の不確実性 (ax2) ▼▼▼
    # ガウス過程における予測標準偏差 s(x)
    std_col = "pred_std"
    analysis_df_4326.plot(column=std_col, cmap="magma", ax=ax2, legend=False)
    ax2.set_title("予測の不確実性(標準偏差)", fontsize=18)
    sm_std = cm.ScalarMappable(norm=Normalize(
        vmin=analysis_df_4326[std_col].min(), 
        vmax=analysis_df_4326[std_col].max()
    ), cmap="magma")
    fig.colorbar(sm_std, ax=ax2, orientation="vertical", fraction=0.046, pad=0.02).set_label("標準偏差", fontsize=12)

    # 4. 差分 (ax3) - ※元のax2から移動
    analysis_df_4326.plot(column="diff_POP", cmap="RdBu_r", ax=ax3, legend=False, vmin=diff_vmin, vmax=diff_vmax)
    ax3.set_title("人口の差 (実測値 - 予測値)", fontsize=18)
    sm2 = cm.ScalarMappable(norm=Normalize(vmin=diff_vmin, vmax=diff_vmax), cmap="RdBu_r")
    fig.colorbar(sm2, ax=ax3, orientation="vertical", fraction=0.046, pad=0.02).set_label("人口の差", fontsize=12)

    # 5. Foldの分布 (ax4) - ※元のax3から移動
    analysis_df_4326.plot(column="fold", cmap="rainbow", ax=ax4, legend=True, 
                          legend_kwds={'label': "Fold ID", 'orientation': "vertical", 'fraction': 0.046, 'pad': 0.02})
    ax4.set_title("Foldの地理的分布", fontsize=18)

    # 6. 空白または統計情報 (ax5)
    ax5.axis('off') 
    stats_text = (
        f"Model: GGPR\n"
        f"Total Samples: {len(analysis_df)}\n"
        f"Final R2: {final_r2:.4f}\n"
        f"Max Uncertainty: {analysis_df[std_col].max():.2f}"
    )
    ax5.text(0.1, 0.5, stats_text, fontsize=16, transform=ax5.transAxes, verticalalignment='center')

    # 図の保存
    date_str = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_png_path = outputs_figures_path / f"{date_str}_{script_name}_予測値と実測値の比較.png"
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_png_path, bbox_inches='tight')
    print(f"比較マップを出力しました: {output_png_path}")