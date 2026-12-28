import os
import urllib.request
import zipfile
import logging

# 設定基礎日誌
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("UpscalerUtils")

def download_and_extract_zip(url: str, extract_dir: str, target_exe: str) -> bool:
    if os.path.exists(target_exe):
        return True

    zip_path = os.path.join(extract_dir, "downloaded.zip")
    logger.info(f"未找到執行檔，開始從 {url} 下載至 {extract_dir} ...")
    
    try:
        os.makedirs(extract_dir, exist_ok=True)
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        if os.path.exists(zip_path):
            os.remove(zip_path)
        return os.path.exists(target_exe)
    except Exception as e:
        logger.error(f"下載或解壓縮失敗: {e}")
        return False
