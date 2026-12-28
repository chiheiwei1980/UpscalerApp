import PyInstaller.__main__
import sys
import os

print("準備開始打包 PyInstaller (One-Folder 模式)...")

PyInstaller.__main__.run([
    'main.py',
    '--name=UpscalerApp',
    '--onedir',             # 輸出成一個資料夾，而非單一大檔案
    '--noconfirm',          # 覆蓋之前的 dist 輸出
    '--manifest=app.manifest', # 注入 asInvoker 清單，防止防毒封殺
    '--noupx',              # 停用 UPX 加殼，避免企業防毒 (Trend Micro) 誤判
    
    # 隱藏命令提示字元視窗 (如果在背景執行時出錯會看不到，
    # 但對終端使用者體驗較好。先暫時不加上 --windowed 以便我們後續能看到啟動 log，
    # 確認無誤後，正式版可以考慮加回 --windowed 或 --noconsole)
    
    # Gradio 與 FastAPI 等依賴需要強制收集靜態資源
    '--collect-all=gradio',
    '--collect-all=gradio_client',
    '--collect-all=uvicorn',
    '--collect-all=fastapi',
    '--collect-all=pydantic',
    '--collect-all=starlette',
    '--collect-all=anyio',
    '--collect-all=httpx',
    '--collect-all=safehttpx',
    '--collect-all=groovy',
    '--collect-all=ffmpy',
    
    # AI 與影像處理套件的隱藏依賴
    '--collect-all=basicsr',
    '--collect-all=facexlib',
    '--collect-all=torchvision',
    '--collect-all=pillow_heif',
    '--collect-all=PIL',
    
    # 複製專案內部的模型資料夾到打包的內部目錄（已包含 codeformer、facexlib、realesrgan）
    '--add-data=models;models',
    
    '--clean'
])
print("打包編譯完成！")
