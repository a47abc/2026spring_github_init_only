# src/features/build_features.py
from pathlib import Path
import matplotlib.pyplot as plt
from shapely.geometry import MultiPolygon, Polygon
from shapely.plotting import plot_polygon
import pandas as pd
import geopandas as gpd
from shapely.ops import unary_union
from datetime import datetime

import numpy as np # ▼変更: IDWのためにnumpyをインポート
from sklearn.neighbors import KNeighborsRegressor # ▼変更: IDWのためにsklearnをインポート

"""
7.前のコミットにもどした．別のシナリオになった？
8.

IDW2.pyは，駅からの距離について，y = exp(-0.001*x)という，指数減衰を使用した．

"""





def safe_overlay(df1, df2, how="intersection", chunk_size=200):
    """
    オーバーレイ処理をチャンクに分割して実行する
    """
    inter_list = []
    for i in range(0, len(df2), chunk_size):
        sub_df2 = df2.iloc[i:i+chunk_size]
        try:
            inter_sub = gpd.overlay(df1, sub_df2, how=how)
            inter_list.append(inter_sub)
        except Exception as e:
            print(f"Warning: chunk {i} failed - {e}")
    
    if not inter_list:
        print("Error: オーバーレイ処理がすべて失敗しました。")
        return gpd.GeoDataFrame(columns=df1.columns.tolist() + df2.columns.tolist())

    return gpd.GeoDataFrame(pd.concat(inter_list, ignore_index=True), crs=df1.crs)

def create_analysis_dataframe(data_dict: dict, data_processed_path: Path, data_interim_path: Path , script_name):
    """
    読み込んだデータから分析用データフレームを作成する
    """
    
    # データを辞書から展開
    gs_pre = data_dict["gs_pre"]
    lu_pre = data_dict["lu_pre"]
    pop_pre = data_dict["pop_pre"]
    lp_pre = data_dict["lp_pre"]
    station = data_dict["station"]
    nl_pre = data_dict["nl_pre"]
    ndbi_pre = data_dict["ndbi_pre"]
    ndsm_pre = data_dict["ndsm_pre"]

    # --- 2-0. 分析対象の市区町村を抽出 ---
    target_cities = [
        'つくば市', 'つくばみらい市', '守谷市', '取手市', '常総市',
        '流山市', '柏市', '松戸市', '野田市',
        '八潮市', '三郷市', '草加市', '吉川市',
        '足立区', '葛飾区',
    ]
    gs = gs_pre[gs_pre['N03_004'].isin(target_cities)].copy()


    """

    # --- 2-1. TX駅勢圏エリアの作成 ---
    target_ext = ['首都圏新都市鉄道']
    station_ext1 = station[station['N02_004'].isin(target_ext)].copy()
    
    ext005 = ['秋葉原', '新御徒町', '浅草', '南千住', '北千住', '青井', '六町']
    station_ext = station_ext1[~station_ext1['N02_005'].isin(ext005)].copy()
    station_ext['geometry'] = station_ext.geometry.centroid
    print(f"分析対象となるつくばエクスプレス線の駅数: {len(station_ext)}駅")

    station_ext_buf = station_ext.geometry.buffer(3000)
    station_area_geom = unary_union(station_ext_buf)
    # station_area = gpd.GeoDataFrame(geometry=[station_area_geom], crs=data_dict["target_crs"]) # デバッグ用

    # 駅勢圏エリアの可視化
    fig, ax = plt.subplots() # 描画用に Figure／Axes を作成
    plot_polygon(station_area_geom, ax=ax, facecolor="lightblue", edgecolor="black", add_points=False)  # add_points=True で頂点も描画可能
    ax.set_aspect("equal")
    plt.show()
    fig.savefig(data_interim_path / "駅勢圏エリアの可視化.png", dpi=300, bbox_inches="tight") # PNG 形式で保存
    print("駅勢圏エリアを作成しました。 18_interimの中に画像出力したので確認してください．")    
    """

    # --- 2-1. TX駅勢圏エリアの作成 ---
    target_ext = ['首都圏新都市鉄道']
    station_ext1 = station[station['N02_004'].isin(target_ext)].copy()
    
    ext005 = ['秋葉原', '新御徒町', '浅草', '南千住', '北千住', '青井', '六町']
    station_ext = station_ext1[~station_ext1['N02_005'].isin(ext005)].copy()
    station_ext['geometry'] = station_ext.geometry.centroid
    print(f"分析対象となるつくばエクスプレス線の駅数: {len(station_ext)}駅")

    station_ext_buf = station_ext.geometry.buffer(3000)
    station_area_geom = unary_union(station_ext_buf)
    
    # ▼▼▼ 変更・追加部分 ▼▼▼
    
    # 1. 保存用にGeoDataFrameを作成する (QGIS等で扱うため)
    # shapelyのgeometryをリストにしてGeoDataFrame化し、CRS(座標系)を引き継ぐ
    station_area_gdf = gpd.GeoDataFrame(
        geometry=[station_area_geom],
        crs=station_ext.crs
    )

    # 2. .gpkgファイルとして保存 (QGISへのドラッグ&ドロップ用)
    # ファイル名に日時を含めるか、固定にするかは運用次第ですが、ここでは固定ファイル名で上書き保存する例にします
    station_area_gpkg_path = data_interim_path / "station_area_buffer.gpkg"
    try:
        station_area_gdf.to_file(station_area_gpkg_path, driver="GPKG")
        print(f"駅勢圏エリアをGPKG形式で保存しました: {station_area_gpkg_path}")
    except Exception as e:
        print(f"GPKG保存エラー: {e}")

    # 3. .pngファイルとして可視化画像を保存
    fig, ax = plt.subplots(figsize=(10, 10)) # サイズ指定を追加して見やすくする
    
    # 駅勢圏の描画
    station_area_gdf.plot(ax=ax, facecolor="lightblue", edgecolor="black", alpha=0.5)
    
    # 駅の位置も重ねてプロット（位置関係確認用）
    station_ext.plot(ax=ax, color="red", markersize=20, label="Stations")

    ax.set_title("Target Area: TX Line Buffer (3000m)")
    ax.set_aspect("equal")
    plt.legend()
    
    # 保存処理
    png_path = data_interim_path / "駅勢圏エリアの可視化.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    # plt.show() # バッチ処理などで邪魔になる場合はコメントアウト推奨
    plt.close(fig) # メモリ解放のためcloseする
    
    print(f"駅勢圏エリアの可視化画像を保存しました: {png_path}")
    
    # ▲▲▲ 変更終了 ▲▲▲



    # --- 2-2. 特徴量の作成（土地利用割合と地価） ---
    lu = lu_pre
    pop = pop_pre

    lu_clipped = gpd.clip(lu, station_area_geom)
    # ▼▼▼ 追加: lu_clipped を gpkg として保存 ▼▼▼
    lu_clipped_gpkg_path = data_interim_path / "lu_clipped.gpkg"
    try:
        lu_clipped.to_file(lu_clipped_gpkg_path, driver="GPKG")
        print(f"クリップ後の土地利用データをGPKG形式で保存しました: {lu_clipped_gpkg_path}")
    except Exception as e:
        print(f"lu_clipped GPKG保存エラー: {e}")
    # ▲▲▲ 追加終了 ▲▲▲

    pop_clipped = gpd.clip(pop, station_area_geom)
    # ▼▼▼ 追加: pop_clipped を gpkg として保存 ▼▼▼
    pop_clipped_gpkg_path = data_interim_path / "pop_clipped.gpkg"
    try:
        pop_clipped.to_file(pop_clipped_gpkg_path, driver="GPKG")
        print(f"クリップ後の土地利用データをGPKG形式で保存しました: {pop_clipped_gpkg_path}")
    except Exception as e:
        print(f"pop_clipped GPKG保存エラー: {e}")
    # ▲▲▲ 追加終了 ▲▲▲

    print("駅勢圏でデータをクリップしました。")




    # 土地利用割合
    print("土地利用割合を集計中...")
    inter = safe_overlay(lu_clipped, pop_clipped, how="intersection", chunk_size=300)
    inter["area"] = inter.geometry.area
    df_area_pre = inter.groupby(["MESH_ID", "L03b_u_002"])["area"].sum().unstack(fill_value=0)
    df_area = df_area_pre.div(df_area_pre.sum(axis=1), axis=0).fillna(0)
    popmesh_df = pop_clipped[["MESH_ID", "PTN_2020", "geometry"]].merge(
        df_area.reset_index(), on="MESH_ID", how="left").fillna(0)




# ▼▼▼ 変更点 1: 地価データをIDWで割り当て ▼▼▼
    # 地価データ (IDWによる補間)
    print("地価データを割り当て中 (IDW)...")

    # ★追加: 数値型への変換を確実に行う（文字列などが混入しているとIDWでエラーになるため）
    lp_pre['L01_006'] = pd.to_numeric(lp_pre['L01_006'], errors='coerce')

    # 必要な列のみ選択し、値がNaNの観測点は除外
    lp = lp_pre.loc[:, ['L01_006', 'geometry']].dropna(subset=['L01_006']) 

    # ▼▼▼ 追加: lp を gpkg として保存 ▼▼▼
    lp_gpkg_path = data_interim_path / "lp.gpkg"
    try:
        lp.to_file(lp_gpkg_path, driver="GPKG")
        print(f"整形後の地価データをGPKG形式で保存しました: {lp_gpkg_path}")
    except Exception as e:
        print(f"lp GPKG保存エラー: {e}")
    # ▲▲▲ 追加終了 ▲▲▲

    if not lp.empty:
        # 1. IDWモデルの準備 (近傍5点、重みは 1/distance^2)
        #    weights='distance' は 1/distance で重み付け
        #    p=2 を指定すると 1/distance^2 (一般的な逆距離2乗法)
        idw_regressor = KNeighborsRegressor(n_neighbors=5, weights='distance', p=2)
        
        # 2. モデルの学習 (地価データポイントの位置と値)
        lp_coords = np.array([geom.coords[0] for geom in lp.geometry])
        lp_values = lp['L01_006'].values
        idw_regressor.fit(lp_coords, lp_values)
        
        # 3. 補間対象の座標を取得 (人口メッシュの重心)
        pop_centroids = popmesh_df.geometry.centroid
        pop_coords = np.array([geom.coords[0] for geom in pop_centroids])
        
        # 4. IDWによる推定値を計算
        popmesh_df['L01_006'] = idw_regressor.predict(pop_coords)
        
        # 念のためIDW推定後にNaNが残った場合、平均値で補完
        lp_missing_count = popmesh_df['L01_006'].isnull().sum()
        if lp_missing_count > 0:
            mean_price = popmesh_df['L01_006'].mean() # 推定値の平均
            popmesh_df['L01_006'].fillna(mean_price, inplace=True)
            print(f"IDW推定後の欠損値({lp_missing_count}件)を平均値で補完しました。")
            
    else:
        popmesh_df['L01_006'] = 0
        print("地価データが空のため、'L01_006' 列を0で埋めました。")
    # ▲▲▲ 変更点 1 終了 ▲▲▲




    # ▼▼▼ 変更点 2: 夜間光データをIDWで割り当て ▼▼▼
    # 夜間光データ (IDWによる補間)
    print("夜間光データを割り当て中 (IDW)...")

    # ★追加: 数値型への変換を確実に行う
    nl_pre['radiance'] = pd.to_numeric(nl_pre['radiance'], errors='coerce')

    # 必要な列のみ選択し、値がNaNの観測点は除外
    nl = nl_pre.loc[:, ['radiance', 'geometry']].dropna(subset=['radiance']) 

    # ▼▼▼ 追加: nl を gpkg として保存 ▼▼▼
    nl_gpkg_path = data_interim_path / "nl.gpkg"
    try:
        nl.to_file(nl_gpkg_path, driver="GPKG")
        print(f"整形後の夜間光データをGPKG形式で保存しました: {nl_gpkg_path}")
    except Exception as e:
        print(f"nl GPKG保存エラー: {e}")
    # ▲▲▲ 追加終了 ▲▲▲

    if not nl.empty:
        # 1. IDWモデルの準備
        idw_regressor_nl = KNeighborsRegressor(n_neighbors=5, weights='distance', p=2)
        
        # 2. モデルの学習 (夜間光データポイントの位置と値)
        nl_coords = np.array([geom.coords[0] for geom in nl.geometry])
        nl_values = nl['radiance'].values
        idw_regressor_nl.fit(nl_coords, nl_values)
        
        # 3. 補間対象の座標を取得 (人口メッシュの重心 - 地価で計算済みのものを流用)
        if 'pop_coords' not in locals(): # 地価がスキップされた場合
             pop_centroids = popmesh_df.geometry.centroid
             pop_coords = np.array([geom.coords[0] for geom in pop_centroids])
             
        # 4. IDWによる推定値を計算
        popmesh_df['radiance'] = idw_regressor_nl.predict(pop_coords)

        # 念のためIDW推定後にNaNが残った場合、平均値で補完
        nl_missing_count = popmesh_df['radiance'].isnull().sum()
        if nl_missing_count > 0:
            mean_radiance = popmesh_df['radiance'].mean() # 推定値の平均
            popmesh_df['radiance'].fillna(mean_radiance, inplace=True)
            print(f"夜間光IDW推定後の欠損値({nl_missing_count}件)を平均値で補完しました。")

    else:
        popmesh_df['radiance'] = 0
        print("夜間光データが空のため、'radiance' 列を0で埋めました。")
    # ▲▲▲ 変更点 2 終了 ▲▲▲







    # NDBI
    #1.まずは駅勢圏の範囲でNDBIを切り抜く
    ndbi_clipped = gpd.clip(ndbi_pre, station_area_geom)

    # ▼▼▼ 追加: ndbi_clipped を gpkg として保存 ▼▼▼
    ndbi_clipped_gpkg_path = data_interim_path / "ndbi_clipped.gpkg"
    try:
        ndbi_clipped.to_file(ndbi_clipped_gpkg_path, driver="GPKG")
        print(f"整形後のndbiデータをGPKG形式で保存しました: {ndbi_clipped_gpkg_path}")
    except Exception as e:
        print(f"ndbi_clipped GPKG保存エラー: {e}")
    # ▲▲▲ 追加終了 ▲▲▲

    #2.各人口メッシュに含まれる NDBI 点の平均を計算して popmesh_df に追加
    # 2) mesh の一意 ID を作る（既にあるなら上書きしないでその列を使ってください）
    popmesh_df = popmesh_df.copy()
    if 'mesh_id' not in popmesh_df.columns:
        popmesh_df['mesh_id'] = range(len(popmesh_df))
    # 3) ndbi 列名を自動検出（'ndbi' がなければ数値列の最初のものを採る）
    if 'ndbi' in ndbi_clipped.columns:
        value_col = 'ndbi'
    else:
        numeric_cols = ndbi_clipped.select_dtypes(include='number').columns.tolist()
        if not numeric_cols:
            raise ValueError("ndbi_clipped に数値列が見つかりません。NDBI 値の列名を確認してください。")
        # 優先: 列名に 'ndbi' を含むもの
        candidates = [c for c in numeric_cols if 'ndbi' in c.lower()]
        value_col = candidates[0] if candidates else numeric_cols[0]
    # 4) 空間結合（点 -> ポリゴン）して mesh_id を点側に付与
    #    predicate='intersects' は境界上の点も含める（境界を除外したければ 'within' に変更）
    try:
        joined = gpd.sjoin(ndbi_clipped[[value_col, 'geometry']], popmesh_df[['mesh_id', 'geometry']],
                        how='left', predicate='intersects')
    except TypeError:
        # 古い geopandas では op パラメータ（非推奨）を使う必要がある場合がある
        joined = gpd.sjoin(ndbi_clipped[[value_col, 'geometry']], popmesh_df[['mesh_id', 'geometry']],
                        how='left', op='intersects')
    # joined のインデックスは点インデックス。mesh_id に基づいて平均を計算
    mean_ndbi = joined.groupby('mesh_id')[value_col].mean().reset_index().rename(columns={value_col: 'ndbi_mean'})
    # 5) 元の popmesh_df にマージして新しい列を追加
    popmesh_df = popmesh_df.merge(mean_ndbi, on='mesh_id', how='left')
    # 6) オプション: 点が無いメッシュを 0 で埋めるなら
    # popmesh_df['ndbi_mean'] = popmesh_df['ndbi_mean'].fillna(0)






    # nDSM
    #1.まずは駅勢圏の範囲でnDSMを切り抜く
    ndsm_clipped = gpd.clip(ndsm_pre, station_area_geom)

    # ▼▼▼ 追加: ndsm_clipped を gpkg として保存 ▼▼▼
    ndsm_clipped_gpkg_path = data_interim_path / "ndsm_clipped.gpkg"
    try:
        ndsm_clipped.to_file(ndsm_clipped_gpkg_path, driver="GPKG")
        print(f"整形後のndsmデータをGPKG形式で保存しました: {ndsm_clipped_gpkg_path}")
    except Exception as e:
        print(f"ndsm_clipped GPKG保存エラー: {e}")
    # ▲▲▲ 追加終了 ▲▲▲

    #2.各人口メッシュに含まれる nDSM 点の平均を計算して popmesh_df に追加
    # 2) mesh の一意 ID を作る（既にあるなら上書きしないでその列を使ってください）
    popmesh_df = popmesh_df.copy()
    if 'mesh_id' not in popmesh_df.columns:
        popmesh_df['mesh_id'] = range(len(popmesh_df))
    # 3) nDSM 列名を自動検出（'nDSM' がなければ数値列の最初のものを採る）
    if 'nDSM' in ndsm_clipped.columns:
        value_col = 'nDSM'
    else:
        numeric_cols = ndsm_clipped.select_dtypes(include='number').columns.tolist()
        if not numeric_cols:
            raise ValueError("ndsm_clipped に数値列が見つかりません。nDSM 値の列名を確認してください。")
        # 優先: 列名に 'nDSM' を含むもの
        candidates = [c for c in numeric_cols if 'nDSM' in c.lower()]
        value_col = candidates[0] if candidates else numeric_cols[0]
    # 4) 空間結合（点 -> ポリゴン）して mesh_id を点側に付与
    #    predicate='intersects' は境界上の点も含める（境界を除外したければ 'within' に変更）
    try:
        joined = gpd.sjoin(ndsm_clipped[[value_col, 'geometry']], popmesh_df[['mesh_id', 'geometry']],
                        how='left', predicate='intersects')
    except TypeError:
        # 古い geopandas では op パラメータ（非推奨）を使う必要がある場合がある
        joined = gpd.sjoin(ndsm_clipped[[value_col, 'geometry']], popmesh_df[['mesh_id', 'geometry']],
                        how='left', op='intersects')
    # joined のインデックスは点インデックス。mesh_id に基づいて平均を計算
    #mean_ndsm = joined.groupby('mesh_id')[value_col].mean().reset_index().rename(columns={value_col: 'nDSM_mean'})
    # 5) 元の popmesh_df にマージして新しい列を追加
    #popmesh_df = popmesh_df.merge(mean_ndsm, on='mesh_id', how='left')

    ##★★★　合計値を追加　★★★
    # joined のインデックスは点インデックス。mesh_id に基づいて value_col の合計を計算
    sum_ndsm = joined.groupby('mesh_id')[value_col].sum().reset_index().rename(columns={value_col: 'nDSM_sum'})
    # 元の popmesh_df にマージして、新しい列に合計値を追加
    popmesh_df = popmesh_df.merge(sum_ndsm, on='mesh_id', how='left')



    # ▼▼▼ 変更点 3: 最寄り駅までの距離の計算方法を変更 ▼▼▼
    # --- 2-3. 最寄り駅までの距離を計算 ---
    print("最寄り駅までの距離を計算中...")
    all_stations_geom = station.geometry.unary_union
    # 距離を計算
    distances = popmesh_df.geometry.centroid.distance(all_stations_geom)
    # カーネル関数
    popmesh_df['dist_to_station'] = np.exp( distances**2 / ( -2 * 1000**2 ) )
    print("「dist_to_station」列を (exp(-0.001*x)) として追加しました。")
    # ▲▲▲ 変更点 3 終了 ▲▲▲


    print(f"\n分析対象のデータ数: {len(popmesh_df)}")
    print(f"総人口: {popmesh_df['PTN_2020'].sum()}")

    # 処理済みデータを保存
    # 現在日時を取得,yymmdd 形式にフォーマット,yymmdd 形式にフォーマット
    date_str = datetime.now().strftime('%Y%m%d_%H%M%S')
    print(date_str)
    popmesh_csv_path = data_processed_path / f"{date_str}_{script_name}_popmesh_df.csv"
    popmesh_df.to_csv(popmesh_csv_path)
    print(f"処理済みデータを保存: {popmesh_csv_path}")

    # 行政区域データに関しても保存．こっちは毎回同じだから，現在日時とかは要らないね
    gs_csv_path = data_processed_path / "gs.csv"
    gs.to_csv(gs_csv_path)
    print(f"処理済みデータを保存: {gs_csv_path}")

    return popmesh_df, gs