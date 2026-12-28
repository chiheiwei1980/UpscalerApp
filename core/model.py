import os
import logging
import subprocess
import tempfile
import uuid
import cv2
import numpy as np
import torch
import pillow_heif
from PIL import Image, ImageEnhance
from core.utils import download_and_extract_zip

# 註冊 HEIF/HEIC 支援
pillow_heif.register_heif_opener()

logger = logging.getLogger("UpscalerModel")

# ── 輸出解析度選項 ──────────────────────────────────────────
RESOLUTION_CHOICES = [
    "原始 4x",
    "2K (長邊 2560)",
    "4K (長邊 3840)",
]
RESOLUTION_TARGETS = {
    "2K (長邊 2560)": 2560,
    "4K (長邊 3840)": 3840,
}

# ── CodeFormer 模型權重下載 URL ──────────────────────────────
CODEFORMER_WEIGHTS_URL = (
    "https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth"
)
# facexlib 人臉偵測、解析模型 URL
DETECTION_MODEL_URL = (
    "https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth"
)
PARSING_MODEL_URL = (
    "https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth"
)


def _ensure_download(url: str, dest_path: str) -> str:
    """確保模型權重存在；若不存在則下載至指定位置。"""
    if os.path.isfile(dest_path):
        return dest_path
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    logger.info(f"正在下載模型權重: {url} → {dest_path}")
    import urllib.request
    urllib.request.urlretrieve(url, dest_path)
    logger.info("下載完成。")
    return dest_path


def _imread_unicode(path: str) -> np.ndarray | None:
    """相容 Windows 中文路徑的 OpenCV 影像讀取。"""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception as e:
        logger.error(f"讀取影像失敗 ({path}): {e}")
        return None


def _imwrite_unicode(path: str, img_bgr: np.ndarray) -> bool:
    """相容 Windows 中文路徑的 OpenCV 影像寫入（PNG）。"""
    try:
        ok, buf = cv2.imencode(".png", img_bgr)
        if not ok:
            logger.error(f"PNG 編碼失敗: {path}")
            return False
        buf.tofile(path)
        return True
    except Exception as e:
        logger.error(f"寫入影像失敗 ({path}): {e}")
        return False


class Upscaler:
    def __init__(self):
        # Real-ESRGAN 外部執行檔路徑
        self.base_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "models", "realesrgan"
        )
        self.exe_path = os.path.join(self.base_dir, "realesrgan-ncnn-vulkan.exe")
        self.download_url = (
            "https://github.com/xinntao/Real-ESRGAN/releases/download/"
            "v0.2.5.0/realesrgan-ncnn-vulkan-20220424-windows.zip"
        )
        self.is_loaded = False

        # ── CodeFormer 相關狀態 ──
        self._codeformer_net = None
        self._face_helper = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── 安全清理暫存檔 ────────────────────────────────────
    @staticmethod
    def cleanup_temp_file(path: str | None) -> None:
        """安全刪除位於系統暫存目錄下的舊暫存檔，避免誤刪使用者原圖。"""
        if not path:
            return
        try:
            temp_root = os.path.normcase(os.path.realpath(tempfile.gettempdir()))
            target_path = os.path.normcase(os.path.realpath(path))
            if not target_path.startswith(temp_root + os.sep):
                logger.warning(f"略過刪除：路徑不在系統暫存目錄內 ({path})")
                return
            if os.path.isfile(path):
                os.remove(path)
                logger.info(f"已清理暫存檔: {path}")
        except OSError as e:
            logger.warning(f"清理暫存檔失敗 ({path}): {e}")

    # ── Real-ESRGAN 載入 ─────────────────────────────────
    def load_model(self):
        if self.is_loaded:
            return True
        success = download_and_extract_zip(
            self.download_url, self.base_dir, self.exe_path
        )
        if not success:
            logger.error("無法載入 Real-ESRGAN 執行檔。")
            return False
        logger.info(f"Real-ESRGAN 初始化完成: {self.exe_path}")
        self.is_loaded = True
        return True

    # ── CodeFormer 初始化 ────────────────────────────────
    def _init_codeformer(self):
        """延遲載入 CodeFormer 網路與 FaceRestoreHelper（只會載入一次）。"""
        if self._codeformer_net is not None:
            return

        logger.info("初始化 CodeFormer 人臉修復模型...")

        # --- 1. 確保權重檔存在 ---
        weights_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "models", "codeformer"
        )
        cf_weight_path = _ensure_download(
            CODEFORMER_WEIGHTS_URL, os.path.join(weights_dir, "codeformer.pth")
        )

        # facexlib 用到的偵測 / 解析權重（已統一集中至 models/facexlib）
        facexlib_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "models", "facexlib"
        )
        _ensure_download(
            DETECTION_MODEL_URL,
            os.path.join(facexlib_dir, "detection_Resnet50_Final.pth"),
        )
        _ensure_download(
            PARSING_MODEL_URL,
            os.path.join(facexlib_dir, "parsing_parsenet.pth"),
        )

        # --- 2. 建立 CodeFormer 網路 ---
        from basicsr.utils.registry import ARCH_REGISTRY

        # 載入 CodeFormer 架構以觸發自動註冊（凍結環境不會自動掃描）
        try:
            ARCH_REGISTRY.get("CodeFormer")
        except KeyError:
            from core.codeformer.codeformer_arch import CodeFormer as CodeFormerArch  # noqa: F401

        net = ARCH_REGISTRY.get("CodeFormer")(
            dim_embd=512, codebook_size=1024, n_head=8,
            n_layers=9, connect_list=["32", "64", "128", "256"],
        ).to(self._device)
        checkpoint = torch.load(cf_weight_path, map_location=self._device)
        net.load_state_dict(
            checkpoint.get("params_ema", checkpoint.get("params", checkpoint))
        )
        net.eval()
        self._codeformer_net = net

        # --- 3. 建立 FaceRestoreHelper ---
        from facexlib.utils.face_restoration_helper import FaceRestoreHelper

        self._face_helper = FaceRestoreHelper(
            upscale_factor=1,         # Real-ESRGAN 已放大
            face_size=512,            # CodeFormer 固定 512
            crop_ratio=(1, 1),
            det_model="retinaface_resnet50",
            save_ext="png",
            use_parse=True,
            device=self._device,
            model_rootpath=facexlib_dir,
        )
        logger.info(f"CodeFormer 初始化完成 (裝置: {self._device})")

    # ── CodeFormer 標準人臉修復 ──────────────────────────
    def _restore_faces_codeformer(self, img_bgr: np.ndarray, fidelity: float = 0.6) -> np.ndarray:
        """
        使用標準 CodeFormer 推論流程修復圖中偵測到的人臉，
        並以 facexlib 原生 paste_faces_to_input_image（單次 Face Parsing）貼回原圖。
        """
        self._init_codeformer()

        helper = self._face_helper
        helper.clean_all()
        helper.read_image(img_bgr)
        num_faces = helper.get_face_landmarks_5(
            only_center_face=False, resize=640, eye_dist_threshold=5
        )
        logger.info(f"偵測到 {num_faces} 張人臉")
        if num_faces == 0:
            return img_bgr

        helper.align_warp_face()

        for idx, cropped_face in enumerate(helper.cropped_faces):
            logger.info(f"正在修復第 {idx + 1}/{num_faces} 張人臉 (fidelity={fidelity:.2f})...")

            # BGR → RGB，[0, 1] → [-1, 1]（CodeFormer 標準輸入格式）
            face_t = (
                torch.from_numpy(cropped_face.astype(np.float32) / 255.0)
                .permute(2, 0, 1)
            )
            face_t = face_t[[2, 1, 0], :, :]
            face_t = (face_t - 0.5) / 0.5
            face_t = face_t.unsqueeze(0).to(self._device)

            with torch.no_grad():
                output = self._codeformer_net(face_t, w=fidelity, adain=True)[0]

            # [-1, 1] RGB → [0, 255] BGR
            restored = (output.squeeze(0).permute(1, 2, 0).cpu().numpy() + 1.0) / 2.0
            restored = np.clip(restored * 255.0, 0, 255).astype(np.uint8)[:, :, ::-1]
            helper.add_restored_face(restored)

        # 使用 facexlib 原生遮罩融合貼回原圖
        helper.get_inverse_affine(None)
        result = helper.paste_faces_to_input_image(upsample_img=img_bgr)
        return result

    # ── Stage 1：AI 放大推論（輸出原始 4x PNG）──────────
    def run_ai_upscale(
        self,
        input_path: str,
        model_name: str = "realesrgan-x4plus",
        scale: int = 4,
        tile_size: int = 0,
        tta: bool = False,
        enable_face_restoration: bool = False,
        face_fidelity: float = 0.6,
        realism_ratio: int = 30,
    ) -> str:
        """
        執行 Stage 1：格式轉換 → Real-ESRGAN x4 → 真實感融合 → CodeFormer 人臉修復，
        回傳未經後處理與縮放的原始 4x PNG 暫存檔路徑。
        """
        if not self.is_loaded:
            if not self.load_model():
                raise RuntimeError("Failed to load Real-ESRGAN.")

        logger.info(f"[Stage 1] 開始執行 Real-ESRGAN 推論... 來源: {input_path}")

        uid = uuid.uuid4().hex
        converted_input_path = None
        actual_input_path = input_path
        raw_out = os.path.join(tempfile.gettempdir(), f"realesrgan_raw_{uid}.png")

        try:
            # === 格式預處理：自動轉換 HEIC / JFIF 等不支援格式為 PNG ===
            ext = os.path.splitext(input_path)[1].lower()
            supported_exts = [".jpg", ".jpeg", ".png", ".webp"]
            if ext not in supported_exts:
                logger.info(f"偵測到 Real-ESRGAN 原生不支援的格式 ({ext})，正在進行自動轉換...")
                converted_input_path = os.path.join(
                    tempfile.gettempdir(), f"realesrgan_input_{uid}.png"
                )
                try:
                    with Image.open(input_path) as img:
                        if img.mode not in ("RGB", "RGBA"):
                            img = img.convert(
                                "RGBA" if "transparency" in img.info else "RGB"
                            )
                        img.save(converted_input_path, format="PNG")
                    actual_input_path = converted_input_path
                    logger.info(f"已將影像轉換為相容格式: {converted_input_path}")
                except Exception as e:
                    logger.error(f"轉換影像格式失敗: {e}")
                    raise RuntimeError(f"無法讀取或轉換檔案格式 ({ext}): {e}")

            # 組合 Real-ESRGAN 指令
            cmd = [
                self.exe_path,
                "-i", actual_input_path,
                "-o", raw_out,
                "-n", model_name,
                "-s", str(scale),
            ]
            if tile_size > 0:
                cmd.extend(["-t", str(tile_size)])
            if tta:
                cmd.append("-x")

            subprocess.run(cmd, capture_output=True, text=True, check=True)
            logger.info("[Stage 1] Real-ESRGAN 推論完成。")

            # === 真實感影像融合 (Realism Blending) ===
            if realism_ratio > 0:
                logger.info(f"[Stage 1] 執行真實感融合 (保留 {realism_ratio}%)")
                ai_bgr = _imread_unicode(raw_out)
                orig_bgr = _imread_unicode(actual_input_path)
                if ai_bgr is None or orig_bgr is None:
                    raise RuntimeError("真實感融合階段無法讀取影像。")

                h, w = ai_bgr.shape[:2]
                orig_upscaled = cv2.resize(orig_bgr, (w, h), interpolation=cv2.INTER_CUBIC)
                beta = realism_ratio / 100.0
                alpha = 1.0 - beta
                blended_bgr = cv2.addWeighted(ai_bgr, alpha, orig_upscaled, beta, 0)
                if not _imwrite_unicode(raw_out, blended_bgr):
                    raise RuntimeError("寫入真實感融合結果失敗。")

            # ── 人臉修復 (CodeFormer 標準流程) ──
            if enable_face_restoration:
                logger.info(f"[Stage 1] 執行 CodeFormer 人臉修復 (fidelity={face_fidelity:.2f})...")
                img_cv = _imread_unicode(raw_out)
                if img_cv is not None:
                    restored_img = self._restore_faces_codeformer(
                        img_cv, fidelity=face_fidelity
                    )
                    if restored_img is not None:
                        if not _imwrite_unicode(raw_out, restored_img):
                            raise RuntimeError("寫入 CodeFormer 人臉修復結果失敗。")

            logger.info(f"[Stage 1] 完成，原始 4x 基準圖: {raw_out}")
            return raw_out

        except subprocess.CalledProcessError as e:
            self.cleanup_temp_file(raw_out)
            logger.error(f"Real-ESRGAN 執行失敗: {e.stderr}")
            raise RuntimeError(f"模型推論失敗: {e.stderr}")
        except Exception as e:
            self.cleanup_temp_file(raw_out)
            logger.error(f"[Stage 1] 系統錯誤: {e}")
            raise
        finally:
            if converted_input_path:
                self.cleanup_temp_file(converted_input_path)

    # ── Stage 2：即時後處理與輸出縮放 ───────────────────
    def apply_postprocess(
        self,
        raw_path: str,
        sharpness: float = 1.0,
        contrast: float = 1.0,
        color: float = 1.0,
        output_resolution: str = "2K (長邊 2560)",
    ) -> str:
        """
        執行 Stage 2：讀取 Stage 1 產生的 4x 基準圖，套用銳化/對比/飽和度與解析度縮放，
        回傳最終輸出 PNG 路徑（不重跑 AI）。
        """
        if not raw_path or not os.path.isfile(raw_path):
            raise FileNotFoundError(f"找不到 AI 基準圖檔: {raw_path}")

        uid = uuid.uuid4().hex
        final_out = os.path.join(tempfile.gettempdir(), f"realesrgan_final_{uid}.png")
        logger.info(
            f"[Stage 2] 套用後處理 (sharpness={sharpness}, contrast={contrast}, "
            f"color={color}, resolution={output_resolution})"
        )

        with Image.open(raw_path) as img:
            # 確保 Pillow ImageEnhance 能處理（保留透明通道）
            if img.mode not in ("RGB", "RGBA"):
                img = img.convert("RGBA" if "transparency" in img.info else "RGB")
            else:
                img = img.copy()

            if sharpness != 1.0:
                img = ImageEnhance.Sharpness(img).enhance(sharpness)
            if contrast != 1.0:
                img = ImageEnhance.Contrast(img).enhance(contrast)
            if color != 1.0:
                img = ImageEnhance.Color(img).enhance(color)

            target_long_edge = RESOLUTION_TARGETS.get(output_resolution)
            if target_long_edge is not None:
                width, height = img.size
                long_edge = max(width, height)
                if long_edge != target_long_edge:
                    ratio = target_long_edge / float(long_edge)
                    new_width = max(1, int(round(width * ratio)))
                    new_height = max(1, int(round(height * ratio)))
                    img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)

            img.save(final_out, format="PNG")

        logger.info(f"[Stage 2] 後處理完成: {final_out}")
        return final_out

    # ── 完整管線（供批次處理呼叫）───────────────────────
    def upscale(
        self,
        input_path: str,
        model_name: str = "realesrgan-x4plus",
        scale: int = 4,
        tile_size: int = 0,
        tta: bool = False,
        enable_face_restoration: bool = False,
        face_fidelity: float = 0.6,
        sharpness: float = 1.0,
        contrast: float = 1.0,
        color: float = 1.0,
        realism_ratio: int = 30,
        output_resolution: str = "2K (長邊 2560)",
    ) -> str:
        """
        串接 Stage 1 與 Stage 2，完成後自動清理中間的 4x 基準暫存檔。
        """
        raw_path = None
        try:
            raw_path = self.run_ai_upscale(
                input_path=input_path,
                model_name=model_name,
                scale=scale,
                tile_size=tile_size,
                tta=tta,
                enable_face_restoration=enable_face_restoration,
                face_fidelity=face_fidelity,
                realism_ratio=realism_ratio,
            )
            return self.apply_postprocess(
                raw_path=raw_path,
                sharpness=sharpness,
                contrast=contrast,
                color=color,
                output_resolution=output_resolution,
            )
        finally:
            if raw_path:
                self.cleanup_temp_file(raw_path)
