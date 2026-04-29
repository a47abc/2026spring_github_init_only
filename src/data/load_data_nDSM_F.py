# load_data_nDSMで，地価公示データを2021版にした.py の更新案
import numpy as np
import pandas as pd
import geopandas as gpd
from pathlib import Path
from typing import Union, Optional

import rasterio
from rasterio.mask import mask
from rasterio.warp import transform_geom
from shapely.geometry import box, mapping

from shapely.geometry import Point







def raster_tif_to_point_gdf(
    tif_path: Union[str, Path],
    bbox_wgs84,              # shapely.geometry.Polygon in EPSG:4326
    dst_crs: Union[str, int] = 32654,
    radiance_min: Optional[float] = None,
    max_points: Optional[int] = None
) -> gpd.GeoDataFrame:
    """
    GeoTIFF を読み、bbox で切り出して各ピクセル中心を POINT として返す。
    戻りカラムは厳密に ['radiance', 'geometry']。最終的に dst_crs に再投影する。

    パラメータ:
      - radiance_min: 指定するとその値未満の輝度を除外（例: 0 より大きいセルだけ）し、出力を軽くできます。
      - max_points: 指定するとランダムサンプリングで上限に収めます（メモリ対策）。
    """
    tif_path = Path(tif_path)
    with rasterio.open(tif_path) as src:
        src_crs = src.crs.to_string() if src.crs else "EPSG:4326"
        # mask() はラスター CRS のジオメトリを期待する -> WGS84 bbox をラスター CRS に変換
        geom_for_mask = transform_geom("EPSG:4326", src_crs, mapping(bbox_wgs84))
        out_image, out_transform = mask(src, [geom_for_mask], crop=True)
        band = out_image[0]
        nodata = src.nodata
        # 有効ピクセルのマスク
        if nodata is None:
            valid_mask = ~np.isnan(band)
        else:
            valid_mask = (~np.isnan(band)) & (band != nodata)
        rows, cols = np.where(valid_mask)
        values = band[rows, cols]
        # ピクセル中心座標（ラスター CRS）
        xs, ys = rasterio.transform.xy(out_transform, rows, cols, offset="center")
        # POINT 作成（ラスター CRS）
        points = [Point(x, y) for x, y in zip(xs, ys)]
    # GeoDataFrame 作成して CRS をラスター CRS に設定
    gdf = gpd.GeoDataFrame({"radiance": values, "geometry": points})
    gdf.set_crs(src_crs, inplace=True)
    # 必要に応じてフィルタ（輝度閾値）
    if radiance_min is not None:
        gdf = gdf[gdf["radiance"] > radiance_min]
    # 再投影（出力CRS）
    gdf = gdf.to_crs(epsg=int(dst_crs) if isinstance(dst_crs, int) else dst_crs)
    # 必要に応じてランダムサンプリングで上限をかける
    if max_points is not None and len(gdf) > max_points:
        gdf = gdf.sample(n=max_points, random_state=0).reset_index(drop=True)
    # 列順を厳密に指定して返す
    gdf = gdf[["radiance", "geometry"]]
    return gdf









def load_all_raw_data(data_raw_path: Path, data_satellite_path: Path, data_interim_path: Path) -> dict:
    """
    （既存の処理を残しつつ）夜間光データを読み込み、各ピクセルをポリゴン化して
    EPSG:32654 の GeoDataFrame ('nightlight') を返すように拡張した例。

    関数 load_all_raw_dataについて：
     - 引数 data_raw_path はデータの「raw ディレクトリ」を指す Path オブジェクト。 
     - 引数 data_satellite_path はデータの「satellite ディレクトリ」を指す Path オブジェクト
     - 引数 data_interim_path は データを読み込んでDataFrameやGeoDataFrameの形にしたものを
     csv形式で保存する際に,その保存先を指す Path オブジェクト。 
     デフォルトではdata/18_interimを想定．
     - 戻り値は dict（複数のデータを辞書で返すため）。
    """




    # --- 基本の行政データ読み込み（元の実装をそのまま流用） ---
    crs_ref_path = data_raw_path / "administrative_boundary/2023/chiba/N03-23_12_230101.shp"
    try:
        target_crs = gpd.read_file(crs_ref_path, encoding="cp932").to_crs(epsg=32654).crs
        print(f"基準CRSを {target_crs} に設定します")
    except Exception as e:
        print(f"基準CRSファイルの読み込みに失敗したので,フォールバックCRS (EPSG:32654) を使用します。: {e}")
        target_crs = "EPSG:32654"




    # 1.1: 行政区域データ
    target_prefectures = ["chiba", "tokyo", "ibaraki", "saitama"]
    all_admin_files = data_raw_path.glob("administrative_boundary/2023/**/*.shp")
    admin_files = [f for f in all_admin_files if f.parent.name in target_prefectures]
    admin_gdfs = [gpd.read_file(f, encoding="cp932").to_crs(target_crs) for f in admin_files]
    gs_pre = gpd.GeoDataFrame(pd.concat(admin_gdfs, ignore_index=True), crs=target_crs)
    print(f"行政区域: {len(admin_gdfs)} ファイルを結合しました")
    gs_pre.to_csv(data_interim_path / "gs_pre.csv")




    # 1.2: 都市地域土地利用データ
    target_lu = ["5239", "5240", "5338", "5339", "5340", "5439", "5440"]
    all_lu_files = data_raw_path.glob("land_use_urban_mesh100/2021/**/*.shp")
    lu_files = [f for f in all_lu_files if f.parent.name in target_lu]
    lu_gdfs = [gpd.read_file(f, encoding="cp932").to_crs(target_crs) for f in lu_files]
    lu_pre = gpd.GeoDataFrame(pd.concat(lu_gdfs, ignore_index=True), crs=target_crs)
    print(f"土地利用: {len(lu_gdfs)} ファイルを結合しました")
    lu_pre.to_csv(data_interim_path / "lu_pre.csv")    




    # 1.3: 人口データ
    all_pop_files = data_raw_path.glob("pop_mesh250/2024/**/*.shp")
    pop_files = [f for f in all_pop_files if f.parent.name in target_prefectures]
    pop_gdfs = [gpd.read_file(f, encoding="cp932").to_crs(target_crs) for f in pop_files]
    pop_pre = gpd.GeoDataFrame(pd.concat(pop_gdfs, ignore_index=True), crs=target_crs)
    print(f"人口メッシュ: {len(pop_gdfs)} ファイルを結合しました")
    pop_pre.to_csv(data_interim_path / "pop_pre.csv")




    # 1.4: 地価公示データ
    all_land_prices = data_raw_path.glob("land_price/2021/**/*.shp")
    land_prices = [f for f in all_land_prices if f.parent.name in target_prefectures]
    lp_gdfs = [gpd.read_file(f, encoding="cp932").to_crs(target_crs) for f in land_prices]
    lp_pre = gpd.GeoDataFrame(pd.concat(lp_gdfs, ignore_index=True), crs=target_crs)
    print(f"地価公示: {len(lp_gdfs)} ファイルを結合しました")
    lp_pre.to_csv(data_interim_path / "lp_pre.csv")




    # 1.5: 駅データ
    railways_path = list(data_raw_path.glob("railway/2022/Shift-JIS/N02-22_Station.shp"))
    if railways_path:
        station = gpd.read_file(railways_path[0], encoding="CP932").to_crs(target_crs)
        print("駅データを読み込みました")
    else:
        print("駅データファイルが見つかりません")
        station = gpd.GeoDataFrame() # 空のGDF
    station.to_csv(data_interim_path / "station.csv")




    # 1.6: 夜間光データ
    # night_light フォルダ内の最初の .tif を探す（存在しなければスキップ）
    night_tiles = list(data_satellite_path.glob(
        "night_light/**/SVDNB_npp_20201001-20201031_75N060E_vcmcfg_v10_c202011050900.avg_rade9h.tif"))  
    
    tif_path = night_tiles[0]
    print("使用する夜間光ファイル:", tif_path)
    """これをやると計算量多すぎて死にます
    # gs_pre の範囲を WGS84 にして bbox を作る
    #gs_pre_wgs84 = gs_pre.to_crs(epsg=4326)
    #minx, miny, maxx, maxy = gs_pre_wgs84.total_bounds
    #bbox_wgs84 = box(minx, miny, maxx, maxy)
    """
    #min_lon=139.75, max_lon=140.20, min_lat=35.76, max_lat=36.1 というデフォルトの値よりも少し広めにとった
    bbox_wgs84 = box(139.69, 35.63, 140.20, 36.16)
    # POINT ベースで読み込む（必要なら radiance_min や max_points に値を与えて絞る）
    nl_pre = raster_tif_to_point_gdf(
        tif_path,
        bbox_wgs84,
        dst_crs=32654,
        radiance_min=0.0,   # 例: 0 より大きいセルだけにする (必要なら None に)
        max_points=None   )  # 例: 100000 にすると上限をかけられる
    print(f"nl_pre 作成: {len(nl_pre)} 行 (CRS: {nl_pre.crs})")
    # 保存 CSV に保存すると geometry は WKT 文字列で出ます（用途によって）
    nl_pre.to_csv(data_interim_path / "nl_pre.csv")





    # 1.7: NDBI
    # --- 1. ndbiのファイルを作る ---
    ndbi_path = data_satellite_path / "NDBI/20201113/NDBI_20m.tif"

    # ① 切り取る範囲（緯度経度：EPSG:4326）
    lon_min , lon_max , lat_min , lat_max = 139.7 , 140.2 , 35.63 , 36.16
    print(f"処理範囲: 経度{lon_min}-{lon_max}, 緯度{lat_min}-{lat_max}")

    # --- 2. ラスタの切り取り (Clipping) ---
    wgs84_bbox = box(lon_min, lat_min, lon_max, lat_max)
    bbox_gdf = gpd.GeoDataFrame([1], geometry=[wgs84_bbox], crs="EPSG:4326")

    with rasterio.open(ndbi_path) as src:
        raster_crs = src.crs
        print(f"入力ラスタのCRS: {raster_crs}")
        clip_geom = bbox_gdf.to_crs(raster_crs)
        out_image, out_transform = rasterio.mask.mask(src, clip_geom.geometry, crop=True )
        nodata_val = src.nodata
        print(f"ラスタを切り取りました。NODATA値: {nodata_val}")

    # --- 3. ピクセルを座標点 (Point) に変換と前処理 ---
    data = out_image[0]
    height, width = data.shape
    total_pixels = height * width
    print(f"切り取ったピクセル数: {height} x {width} = {total_pixels}")
    
    # ピクセルのインデックス生成
    cols, rows = np.meshgrid(np.arange(width), np.arange(height))
    
    # 座標変換
    xs, ys = rasterio.transform.xy(out_transform, rows.flatten(), cols.flatten(), offset='center')
    values = data.flatten()

    # 【重要】リストをNumPy配列に変換（メモリ効率化と高速フィルタリングのため）
    xs = np.array(xs)
    ys = np.array(ys)
    
    print("無効データ(NODATA/NaN)を事前に除外しています...")
    # マスク作成: NODATA値ではなく、かつ NaN でもないもの
    mask_valid = (values != nodata_val) & (~np.isnan(values))

    # 有効なデータのみ抽出（これによりデータ量を大幅に削減）
    xs_clean = xs[mask_valid]
    ys_clean = ys[mask_valid]
    values_clean = values[mask_valid]

    # 必要であればここで外れ値除去（-1～1の範囲外など）もNumPy上で行うと高速です
    mask_range = (values_clean >= -1) & (values_clean <= 1)
    xs_clean = xs_clean[mask_range]
    ys_clean = ys_clean[mask_range]
    values_clean = values_clean[mask_range]

    valid_count = len(values_clean)
    print(f"有効データ数: {valid_count} (削減率: {100 - (valid_count/total_pixels*100):.1f}%)")

    # --- 4. チャンク処理によるGeoDataFrame作成とCSV出力 ---
    print("チャンク分割処理を開始します(NDBI)...")

    csv_output_path = data_interim_path / "ndbi_pre.csv"
    if csv_output_path.exists():
        csv_output_path.unlink()

    chunk_size = 500000
    chunks = [] 

    for i in range(0, valid_count, chunk_size):
        end = i + chunk_size
        
        chunk_xs = xs_clean[i:end]
        chunk_ys = ys_clean[i:end]
        chunk_vals = values_clean[i:end]
        
        df_chunk = pd.DataFrame({'NDBI': chunk_vals, 'x': chunk_xs, 'y': chunk_ys})
        geometry_chunk = gpd.points_from_xy(df_chunk['x'], df_chunk['y'])
        
        gdf_chunk = gpd.GeoDataFrame(df_chunk, geometry=geometry_chunk, crs=raster_crs)
        gdf_chunk = gdf_chunk.drop(columns=['x', 'y'])
        
        # CSVへ書き出し
        header = True if i == 0 else False
        mode = 'w' if i == 0 else 'a'
        gdf_chunk.to_csv(csv_output_path, mode=mode, header=header, index=False)
        
        chunks.append(gdf_chunk)
        print(f"処理中: {min(end, valid_count)} / {valid_count} 完了")

    # --- 5. 結果の結合 ---
    print("全チャンクを結合して GeoDataFrame 'ndbi_pre' を作成中...")
    if chunks:
        ndbi_pre = pd.concat(chunks, ignore_index=True)
    else:
        ndbi_pre = gpd.GeoDataFrame(columns=['NDBI', 'geometry'], crs=raster_crs)

    print(f"GeoDataFrame 'ndbi_pre' が作成されました。総ポイント数: {len(ndbi_pre)}")







    # 1.8 nDSM データ
    nDSM_path = data_satellite_path / "nDSM/nDSM5.tif"
    # ① 切り取る範囲（緯度経度：EPSG:4326）
    lon_min , lon_max , lat_min , lat_max = 139.7 , 140.2 , 35.63 , 36.16
    print(f"処理範囲: 経度{lon_min}-{lon_max}, 緯度{lat_min}-{lat_max}")

    # --- 2. ラスタの切り取り (Clipping) ---
    wgs84_bbox = box(lon_min, lat_min, lon_max, lat_max)
    bbox_gdf = gpd.GeoDataFrame([1], geometry=[wgs84_bbox], crs="EPSG:4326")

    with rasterio.open(nDSM_path) as src:
        raster_crs = src.crs
        print(f"入力ラスタのCRS: {raster_crs}")
        clip_geom = bbox_gdf.to_crs(raster_crs)
        out_image, out_transform = rasterio.mask.mask(src, clip_geom.geometry, crop=True )
        nodata_val = src.nodata
        print(f"ラスタを切り取りました。NODATA値: {nodata_val}")

    # --- 3. ピクセルを座標点 (Point) に変換と前処理 ---
    data = out_image[0]
    height, width = data.shape
    total_pixels = height * width
    print(f"切り取ったピクセル数: {height} x {width} = {total_pixels}")

    # ピクセルのインデックス生成
    cols, rows = np.meshgrid(np.arange(width), np.arange(height))

    # 座標変換 (ここまではメモリ消費はそこまで大きくありません)
    xs, ys = rasterio.transform.xy(out_transform, rows.flatten(), cols.flatten(), offset='center')
    values = data.flatten()

    # 【重要】リストをNumPy配列に変換（ブールインデックス参照のため）
    xs = np.array(xs)
    ys = np.array(ys)

    print("無効データ(NODATA/NaN)を事前に除外しています...")

    # マスク作成: NODATA値ではなく、かつ NaN でもないもの
    mask_valid = (values != nodata_val) & (~np.isnan(values))

    # 有効なデータのみ抽出（これによりデータ量を削減します）
    xs_clean = xs[mask_valid]
    ys_clean = ys[mask_valid]
    values_clean = values[mask_valid]

    valid_count = len(values_clean)
    print(f"有効データ数: {valid_count} (削減率: {100 - (valid_count/total_pixels*100):.1f}%)")

    # --- 4. チャンク処理によるGeoDataFrame作成とCSV出力 ---
    print("チャンク分割処理を開始します...")

    csv_output_path = data_interim_path / "ndsm_pre.csv"

    # 既存のCSVがある場合は削除（追記モードを使うため、古いデータが混ざらないように）
    if csv_output_path.exists():
        csv_output_path.unlink()

    # チャンクサイズの設定（例: 50万件ずつ処理）
    chunk_size = 500000 
    chunks = [] # 最後に結合するために一時的にリストに保持

    # データをチャンクごとにループ処理
    for i in range(0, valid_count, chunk_size):
        # スライス（範囲）を決定
        end = i + chunk_size
        
        # データを切り出し
        chunk_xs = xs_clean[i:end]
        chunk_ys = ys_clean[i:end]
        chunk_vals = values_clean[i:end]
        
        # DataFrame作成
        df_chunk = pd.DataFrame({'nDSM': chunk_vals, 'x': chunk_xs, 'y': chunk_ys})
        
        # Geometry作成
        geometry_chunk = gpd.points_from_xy(df_chunk['x'], df_chunk['y'])
        
        # GeoDataFrame作成
        gdf_chunk = gpd.GeoDataFrame(df_chunk, geometry=geometry_chunk, crs=raster_crs)
        gdf_chunk = gdf_chunk.drop(columns=['x', 'y'])
        
        # CSVに追記出力
        # 最初のチャンクだけヘッダーを付ける
        header = True if i == 0 else False
        mode = 'w' if i == 0 else 'a'
        
        # geometry列が含まれるとWKT形式になります
        gdf_chunk.to_csv(csv_output_path, mode=mode, header=header, index=False)
        
        # メモリ上のリストに追加（最後に結合するため）
        chunks.append(gdf_chunk)
        
        print(f"処理中: {min(end, valid_count)} / {valid_count} 完了")


    # --- 5. 結果の結合 ---
    print("全チャンクを結合して GeoDataFrame 'ndsm_pre' を作成中...")



    # すべてのチャンクを結合
    if chunks:
        ndsm_pre = pd.concat(chunks, ignore_index=True)
    else:
        # データが空の場合の空GeoDataFrame
        ndsm_pre = gpd.GeoDataFrame(columns=['nDSM', 'geometry'], crs=raster_crs)
    
	# ▼▼▼ 【追加・修正】 ここで基準CRS (target_crs) に再投影します ▼▼▼
    if ndsm_pre.crs != target_crs:
        print(f"nDSM_pre の座標系を変換します: {ndsm_pre.crs} -> {target_crs}")
        ndsm_pre = ndsm_pre.to_crs(target_crs)
    # ▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲▲

    print(f"GeoDataFrame 'ndsm_pre' が作成されました。")
    print(f"総ポイント数: {len(ndsm_pre)}")
    print(f"CSV保存先: {csv_output_path}")







    # --- 最終戻り値に nightlight を含める ---
    return {
        "gs_pre": gs_pre,
        "lu_pre": lu_pre,
        "pop_pre": pop_pre,
        "lp_pre": lp_pre,
        "station": station,
        "nl_pre": nl_pre,
        "ndsm_pre": ndsm_pre,
        "ndbi_pre": ndbi_pre,
        "ndsm_pre": ndsm_pre,
        "target_crs": target_crs
    }
