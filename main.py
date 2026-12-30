import os
# 必須在所有 import 之前設定：
# 1. 關閉 PyTorch JIT 編譯，解決 PyInstaller 打包後找不到 .py 原始碼的錯誤
# 2. 徹底關閉 Gradio 與 HuggingFace 離線遙測 / 版本檢查外連
os.environ["PYTORCH_JIT"] = "0"
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import logging
import socket
import gradio as gr
from core.model import Upscaler, RESOLUTION_CHOICES

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("UpscalerApp")


def get_lan_ip() -> str:
    """使用內建 socket 偵測本機預設網路介面的區網 IP（不發送實際封包）。"""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return "127.0.0.1"


def find_available_port(preferred_port: int = 7860, max_tries: int = 100) -> int:
    """優先使用指定連接埠，若被佔用或系統保留則自動向後尋找可用連接埠。"""
    for port in range(preferred_port, preferred_port + max_tries):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("0.0.0.0", port))
            if port != preferred_port:
                logger.warning(
                    f"連接埠 {preferred_port} 目前無法使用（可能被佔用或被 Windows 系統保留），"
                    f"已自動切換至可用連接埠 {port}。"
                )
            return port
        except OSError:
            continue
    raise RuntimeError(
        f"無法在 {preferred_port}–{preferred_port + max_tries - 1} 範圍內找到可用連接埠。"
    )

# 初始化 Upscaler 實例
upscaler = Upscaler()


def process_image(
    img_path,
    prev_raw_path,
    prev_preview_path,
    model_name,
    tile_size,
    tta,
    enable_face_restoration,
    face_fidelity,
    realism_ratio,
    sharpness,
    contrast,
    color,
    output_resolution,
):
    if not img_path:
        return None, prev_raw_path, prev_preview_path, "尚未上傳圖片！"
    try:
        # Stage 1：AI 放大推論（產生原始 4x 基準圖）
        new_raw_path = upscaler.run_ai_upscale(
            input_path=img_path,
            model_name=model_name,
            scale=4,
            tile_size=int(tile_size),
            tta=tta,
            enable_face_restoration=enable_face_restoration,
            face_fidelity=float(face_fidelity),
            realism_ratio=int(realism_ratio),
        )
        # 清理上一張舊的 4x 基準暫存檔
        if prev_raw_path and prev_raw_path != new_raw_path:
            upscaler.cleanup_temp_file(prev_raw_path)

        # Stage 2：套用目前後處理滑桿與輸出解析度
        new_preview_path = upscaler.apply_postprocess(
            raw_path=new_raw_path,
            sharpness=float(sharpness),
            contrast=float(contrast),
            color=float(color),
            output_resolution=output_resolution,
        )
        # 清理上一張舊的預覽暫存檔
        if prev_preview_path and prev_preview_path != new_preview_path:
            upscaler.cleanup_temp_file(prev_preview_path)

        return (
            new_preview_path,
            new_raw_path,
            new_preview_path,
            f"✅ 處理成功！輸出解析度：{output_resolution}（可直接拖動後處理滑桿或切換解析度即時預覽）",
        )
    except Exception as e:
        logger.error(f"放大圖片時發生錯誤: {e}")
        return None, prev_raw_path, prev_preview_path, f"❌ 錯誤: {str(e)}"


def update_postprocess(
    raw_path,
    prev_preview_path,
    sharpness,
    contrast,
    color,
    output_resolution,
):
    if not raw_path or not os.path.isfile(raw_path):
        return (
            gr.update(),
            prev_preview_path,
            "尚未有 AI 處理結果，請先點擊「開始單張處理」。",
        )
    try:
        new_preview_path = upscaler.apply_postprocess(
            raw_path=raw_path,
            sharpness=float(sharpness),
            contrast=float(contrast),
            color=float(color),
            output_resolution=output_resolution,
        )
        if prev_preview_path and prev_preview_path != new_preview_path:
            upscaler.cleanup_temp_file(prev_preview_path)

        return (
            new_preview_path,
            new_preview_path,
            f"⚡ 已即時套用後處理（輸出解析度：{output_resolution}）",
        )
    except Exception as e:
        logger.error(f"即時後處理時發生錯誤: {e}")
        return gr.update(), prev_preview_path, f"❌ 後處理錯誤: {str(e)}"


def process_batch_images(
    img_paths,
    model_name,
    tile_size,
    tta,
    enable_face_restoration,
    face_fidelity,
    realism_ratio,
    sharpness,
    contrast,
    color,
    output_resolution,
    progress=gr.Progress(),
):
    if not img_paths:
        return None, None, "尚未上傳圖片！"

    out_paths = []
    total = len(img_paths)
    for i, img_path in enumerate(progress.tqdm(img_paths, desc="批次處理進度")):
        try:
            logger.info(f"正在批次處理第 {i+1}/{total} 張圖片: {img_path}")
            out_path = upscaler.upscale(
                input_path=img_path,
                model_name=model_name,
                scale=4,
                tile_size=int(tile_size),
                tta=tta,
                enable_face_restoration=enable_face_restoration,
                face_fidelity=float(face_fidelity),
                sharpness=float(sharpness),
                contrast=float(contrast),
                color=float(color),
                realism_ratio=int(realism_ratio),
                output_resolution=output_resolution,
            )
            out_paths.append(out_path)
        except Exception as e:
            logger.error(f"圖片 {img_path} 處理失敗: {e}")
            continue

    if not out_paths:
        return None, None, "❌ 所有圖片處理失敗！請檢查圖片格式或系統日誌。"

    return (
        out_paths,
        out_paths,
        f"✅ 批次處理完成！共成功處理 {len(out_paths)}/{total} 張（輸出解析度：{output_resolution}）。",
    )


# 自定義 CSS 讓 Tabs 標籤按鈕寬度平均分配 (各佔 50%)，且文字置中放大加粗
custom_css = """
button[role="tab"] {
    flex: 1 1 50% !important;
    width: 50% !important;
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
    text-align: center !important;
    font-size: 16px !important;
    font-weight: bold !important;
}
div.tab-nav {
    display: flex !important;
    width: 100% !important;
}
"""

# 建立 Gradio Web UI（關閉內建遙測與版本檢查）
with gr.Blocks(title="AI 圖片解析度提升系統", analytics_enabled=False) as app:
    # 兩階段管線暫存狀態：AI 原始 4x 基準圖 & 最新預覽輸出檔
    ai_raw_state = gr.State(None)
    preview_out_state = gr.State(None)

    gr.Markdown("# 🚀 AI 圖片真實細節強化系統 (Real-ESRGAN x4 + CodeFormer)")
    gr.Markdown(
        "上傳圖片並執行 AI 放大後，可隨時調整下方後處理滑桿與輸出解析度（原始 4x / 2K / 4K），系統將即時更新預覽而**無須重跑 AI**。"
    )

    with gr.Row():
        with gr.Column(scale=1):
            with gr.Tabs():
                with gr.TabItem("單張處理"):
                    input_image = gr.Image(label="上傳原圖", type="filepath")
                    with gr.Row():
                        submit_btn = gr.Button("開始單張處理", variant="primary")
                        cancel_single_btn = gr.Button("⛔ 中止", variant="stop")
                with gr.TabItem("批次處理"):
                    input_files = gr.File(
                        label="上傳多張圖片", file_count="multiple", type="filepath"
                    )
                    with gr.Row():
                        batch_submit_btn = gr.Button("開始批次處理", variant="primary")
                        cancel_batch_btn = gr.Button("⛔ 中止", variant="stop")

            gr.Markdown("### ⚙️ AI 放大與人臉修復設定（Stage 1）")
            model_name = gr.Dropdown(
                label="AI 模型選擇",
                choices=[
                    "realesrgan-x4plus",
                    "realesrgan-x4plus-anime",
                    "realesr-animevideov3",
                ],
                value="realesrgan-x4plus",
                info="x4plus 適合真實相片，anime 適合插畫與二次元圖，animevideov3 適合動漫。",
            )
            tile_size = gr.Slider(
                label="切割區塊大小 (Tile Size)",
                minimum=0,
                maximum=1024,
                step=32,
                value=0,
                info="0 為自動。若顯存不足或當機，可設定為 256 或 400。",
            )
            tta = gr.Checkbox(
                label="啟用 TTA 模式 (Test-Time Augmentation)",
                value=False,
                info="犧牲速度換取畫質，但可能產生過度平滑現象。",
            )
            realism_ratio = gr.Slider(
                label="真實感保留度 (%) - 避免水彩畫效應",
                minimum=0,
                maximum=100,
                step=5,
                value=30,
                info="數值越高：保留越多原圖自然顆粒；數值越低：AI 介入越強。建議 25%~45%。",
            )
            enable_face_restoration = gr.Checkbox(
                label="啟用 AI 人臉修復 (CodeFormer)",
                value=True,
                info="使用標準 CodeFormer 流程修復模糊人臉五官細節。",
            )
            face_fidelity = gr.Slider(
                label="人臉保真度 (Fidelity)",
                minimum=0.0,
                maximum=1.0,
                step=0.05,
                value=0.6,
                info="數字愈大愈接近原圖長相（較自然），數字愈小則交由 AI 腦補（較清晰但可能不像本人）。",
            )

            gr.Markdown("### ⚡ 即時後處理與輸出設定（Stage 2，不重跑 AI）")
            output_resolution = gr.Radio(
                label="輸出解析度",
                choices=RESOLUTION_CHOICES,
                value="2K (長邊 2560)",
                info="可隨時切換原始 4x / 2K / 4K，單張模式下會立即重新縮放輸出。",
            )
            sharpness = gr.Slider(
                label="銳化程度",
                minimum=0.0,
                maximum=3.0,
                step=0.1,
                value=1.0,
                info="1.0 為原狀。大於 1.0 增加銳利度。（放開滑桿後即時套用）",
            )
            contrast = gr.Slider(
                label="對比度",
                minimum=0.5,
                maximum=2.0,
                step=0.1,
                value=1.0,
                info="1.0 為原狀。（放開滑桿後即時套用）",
            )
            color = gr.Slider(
                label="色彩飽和度",
                minimum=0.0,
                maximum=2.0,
                step=0.1,
                value=1.0,
                info="1.0 為原狀。大於 1.0 畫面更鮮豔。（放開滑桿後即時套用）",
            )

        with gr.Column(scale=1):
            with gr.Tabs():
                with gr.TabItem("單張預覽"):
                    output_upscaled = gr.Image(
                        label="處理後結果", type="filepath", interactive=False
                    )
                with gr.TabItem("批次下載"):
                    output_gallery = gr.Gallery(
                        label="批次結果預覽",
                        show_label=True,
                        columns=[3],
                        rows=[1],
                        object_fit="contain",
                        height="auto",
                    )
                    output_files = gr.File(
                        label="自動下載列表 (處理完成會自動觸發)",
                        file_count="multiple",
                        interactive=False,
                    )

            status_text = gr.Textbox(
                label="系統狀態", value="等待處理...", interactive=False
            )

    # Stage 1 + 初始 Stage 2：綁定單張處理事件與中止
    single_event = submit_btn.click(
        fn=process_image,
        inputs=[
            input_image,
            ai_raw_state,
            preview_out_state,
            model_name,
            tile_size,
            tta,
            enable_face_restoration,
            face_fidelity,
            realism_ratio,
            sharpness,
            contrast,
            color,
            output_resolution,
        ],
        outputs=[output_upscaled, ai_raw_state, preview_out_state, status_text],
    )
    cancel_single_btn.click(
        fn=lambda: "⚠️ 單張處理已由使用者強制中止！",
        inputs=None,
        outputs=status_text,
        cancels=[single_event],
    )

    # Stage 2 即時預覽事件（滑桿使用 release 避免拖動時頻繁讀寫）
    postprocess_inputs = [
        ai_raw_state,
        preview_out_state,
        sharpness,
        contrast,
        color,
        output_resolution,
    ]
    postprocess_outputs = [output_upscaled, preview_out_state, status_text]

    sharpness.release(
        fn=update_postprocess, inputs=postprocess_inputs, outputs=postprocess_outputs
    )
    contrast.release(
        fn=update_postprocess, inputs=postprocess_inputs, outputs=postprocess_outputs
    )
    color.release(
        fn=update_postprocess, inputs=postprocess_inputs, outputs=postprocess_outputs
    )
    output_resolution.change(
        fn=update_postprocess, inputs=postprocess_inputs, outputs=postprocess_outputs
    )

    # 綁定批次處理事件與中止
    batch_event = batch_submit_btn.click(
        fn=process_batch_images,
        inputs=[
            input_files,
            model_name,
            tile_size,
            tta,
            enable_face_restoration,
            face_fidelity,
            realism_ratio,
            sharpness,
            contrast,
            color,
            output_resolution,
        ],
        outputs=[output_gallery, output_files, status_text],
    )
    cancel_batch_btn.click(
        fn=lambda: "⚠️ 批次處理已由使用者強制中止！",
        inputs=None,
        outputs=status_text,
        cancels=[batch_event],
    )

if __name__ == "__main__":
    logger.info("啟動 Web UI 伺服器...")
    # 預先載入/下載模型
    upscaler.load_model()
    # 優先使用 7860，若不可用則自動備援至可用連接埠
    server_port = find_available_port(7860)
    # 偵測並顯示區網連線網址
    lan_ip = get_lan_ip()
    logger.info("=" * 56)
    logger.info(f"電腦本機網址：http://127.0.0.1:{server_port}")
    logger.info(f"手機／平板連線網址（需連同一個 Wi-Fi）：http://{lan_ip}:{server_port}")
    logger.info("=" * 56)
    # 啟動 Gradio（開放區網連線）
    try:
        app.launch(server_name="0.0.0.0", server_port=server_port, share=False, css=custom_css)
    except TypeError:
        app.launch(server_name="0.0.0.0", server_port=server_port, share=False)
