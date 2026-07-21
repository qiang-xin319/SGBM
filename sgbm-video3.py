import cv2
import numpy as np
import bm3d
import os
# ========== 双目参数配置 ==========
left_cam = {
    "matrix": np.array([[524.7554, 0.0519, 645.4873],
                        [0, 525.5439, 369.2896],
                        [0., 0., 1.]], dtype=np.float32),
    "distortion": np.array([[-0.1122, 0.1456, 0.0007215, -0.0000329, -0.0810]], dtype=np.float32)
}

right_cam = {
    "matrix": np.array([[522.7673, 0.1781, 645.8975],
                        [0, 523.4836, 352.8808],
                        [0., 0., 1.]], dtype=np.float32),
    "distortion": np.array([[-0.1014, 0.1099, 0.0003939, -0.0001482, -0.0523]], dtype=np.float32)
}

R = np.array([[1.0000, 0.0028, -0.0053],
              [-0.0028, 1.0000, -0.0017],
              [0.0053, 0.0017, 1.0000]], dtype=np.float32)
T = np.array([-120.8869, -0.2829, 0.2560], dtype=np.float32)
img_size = (1280, 720)

# ========== 立体校正 ==========
R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
    left_cam["matrix"], left_cam["distortion"],
    right_cam["matrix"], right_cam["distortion"],
    img_size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.9
)

# 生成校正映射表（改进映射类型为32位浮点）
left_map1, left_map2 = cv2.initUndistortRectifyMap(
    left_cam["matrix"], left_cam["distortion"], R1, P1, img_size, cv2.CV_32FC1
)
right_map1, right_map2 = cv2.initUndistortRectifyMap(
    right_cam["matrix"], right_cam["distortion"], R2, P2, img_size, cv2.CV_32FC1
)


# ========== BM3D去噪模块 ==========
def bm3d_denoise(disp, sigma=0.8):
    """ BM3D全阶段去噪 """
    disp = np.nan_to_num(disp, nan=0.0)  # 处理无效值
    disp_norm = cv2.normalize(disp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return bm3d.bm3d(disp_norm, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.ALL_STAGES).astype(np.float32)


# ========== 主处理流程 ==========
def main():
    video_path = r"F:\ZED2i-ranging\Stereo-Detection-main\SGBM(Python)\myvideo.avi"
    if not os.path.exists(video_path):
        print(f"❌ 视频文件不存在：{os.path.abspath(video_path)}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("❌ 视频文件打开失败")
        return

    # ===== SGBM参数优化 =====
    stereo = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=16 * 16,
        blockSize=7,
        P1=8 * 3 * 7 ** 2,
        P2=32 * 3 * 7 ** 2,
        disp12MaxDiff=2,
        uniquenessRatio=15,
        speckleWindowSize=400,
        mode=cv2.STEREO_SGBM_MODE_HH4
    )

    # ===== WLS滤波器配置 =====
    right_matcher = cv2.ximgproc.createRightMatcher(stereo)
    wls_filter = cv2.ximgproc.createDisparityWLSFilter(stereo)
    wls_filter.setLambda(10000.0)
    wls_filter.setSigmaColor(1.5)

    # ===== 预处理增强 =====
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # ===== 图像预处理 =====
        left_raw = cv2.cvtColor(frame[0:720, 0:1280], cv2.COLOR_BGR2GRAY)
        right_raw = cv2.cvtColor(frame[0:720, 1280:2560], cv2.COLOR_BGR2GRAY)

        # 立体校正（改进插值方法）
        left_rect = cv2.remap(left_raw, left_map1, left_map2, cv2.INTER_LANCZOS4)
        right_rect = cv2.remap(right_raw, right_map1, right_map2, cv2.INTER_LANCZOS4)

        # 增强预处理（新增CLAHE和双边滤波）
        left_rect = clahe.apply(left_rect)
        right_rect = clahe.apply(right_rect)
        left_rect = cv2.bilateralFilter(left_rect, 9, 75, 75)
        right_rect = cv2.bilateralFilter(right_rect, 9, 75, 75)

        # ===== 计算视差 =====
        disp_left = stereo.compute(left_rect, right_rect).astype(np.float32) / 16
        disp_right = right_matcher.compute(right_rect, left_rect).astype(np.float32) / 16

        # ===== WLS滤波 =====
        disp_filtered = wls_filter.filter(disp_left, left_rect, None, disp_right)
        disp_filtered = np.abs(disp_filtered)

        # ===== BM3D去噪 =====
        disp_bm3d = bm3d_denoise(disp_filtered)

        # ===== 后处理优化 =====
        # 中值滤波
        disp_median = cv2.medianBlur(disp_bm3d, 3)

        # 形态学闭运算
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        disp_filled = cv2.morphologyEx(disp_median, cv2.MORPH_CLOSE, kernel, iterations=2)

        # ===== 可视化处理 =====
        mask = (disp_filled > 5).astype(np.uint8)  # 过滤无效视差
        disp_normalized = cv2.normalize(disp_filled, None, 0, 255, cv2.NORM_MINMAX, mask=mask)
        disp_color = cv2.applyColorMap(disp_normalized.astype(np.uint8), cv2.COLORMAP_JET)

        # 显示颜色图例
        color_bar = np.linspace(0, 255, 256).reshape(256, 1).astype(np.uint8)
        cv2.imshow("Color Legend", cv2.applyColorMap(color_bar, cv2.COLORMAP_JET))

        cv2.imshow("Depth Map", disp_color)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()