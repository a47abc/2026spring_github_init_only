# ユーザー様ご提案の新しいベースイメージを採用
FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime
#実行PCのcuda versionを超えないことが重要→nvidia-smiで確認
#今回はcuda versionが12.2なので12.1のものを使う

# 地理空間ライブラリと日本語フォントに必要なOSパッケージのインストール
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    gdal-bin \
    libgdal-dev \
    libproj-dev \
    proj-data \
    proj-bin \
    libgeos-dev \
    libspatialindex-dev \
    build-essential \
    fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

# GDALのヘッダ位置を環境変数に設定（pip install時のビルドエラー回避）
ENV CPLUS_INCLUDE_PATH=/usr/include/gdal
ENV C_INCLUDE_PATH=/usr/include/gdal

# 作業ディレクトリの設定
WORKDIR /workspace

# requirements.txtをコンテナ内にコピーして一括インストール
COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --upgrade pip \
 && pip install --no-cache-dir -r /tmp/requirements.txt