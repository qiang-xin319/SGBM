import cv2
import numpy as np
import bm3d  # 需安装：pip install bm3d

# ---------- 双目相机参数配置（与原始代码相同）----------
left_camera_matrix = np.array([[524.7554, 0.0519, 645.4873],
                               [0, 525.5439, 369.2896],
                               [0., 0., 1.]])
right_camera_matrix = np.array([[522.7673, 0.1781, 645.8975],
                                [0, 523.4836, 352.8808],
                                [0., 0., 1.]])
left_distortion = np.array([[-0.1122, 0.1456, 0.0007215, -0.0000329, -0.0810]])
right_distortion = np.array([[-0.1014, 0.1099, 0.0003939, -0.0001482, -0.0523]])
R = np.array([[1.0000, 0.0028, -0.0053],
              [-0.0028, 1.0000, -0.0017],
              [0.0053, 0.0017, 1.0000]])
T = np.array([-120.8869, -0.2829, 0.2560])
size = (1280, 720)
R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(left_camera_matrix, left_distortion,
                                            right_camera_matrix, right_distortion,
                                            size, R, T)
left_map1, left_map2 = cv2.initUndistortRectifyMap(left_camera_matrix, left_distortion, R1, P1, size, cv2.CV_16SC2)
right_map1, right_map2 = cv2.initUndistortRectifyMap(right_camera_matrix, right_distortion, R2, P2, size, cv2.CV_16SC2)


# ---------- BM3D滤波配置 ----------
def bm3d_denoise(disp, sigma=0.8):
    """ 视差图BM3D去噪 """
    disp_norm = cv2.normalize(disp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    denoised = bm3d.bm3d(disp_norm, sigma_psd=sigma, stage_arg=bm3d.BM3DStages.HARD_THRESHOLDING)
    return denoised.astype(np.float32)


# ---------- 主处理流程 ----------
capture = cv2.VideoCapture("./myvideo.avi")
stereo = cv2.StereoSGBM_create(
    minDisparity=1, numDisparities=192, blockSize=5,
    P1=8 * 3 * 5 ** 2, P2=32 * 3 * 5 ** 2, disp12MaxDiff=-1,
    uniquenessRatio=10, speckleWindowSize=100, speckleRange=100,
    mode=cv2.STEREO_SGBM_MODE_HH
)

while capture.isOpened():
    ret, frame = capture.read()
    if not ret: break

    # 图像预处理
    left_frame = cv2.cvtColor(frame[0:720, 0:1280], cv2.COLOR_BGR2GRAY)
    right_frame = cv2.cvtColor(frame[0:720, 1280:2560], cv2.COLOR_BGR2GRAY)
    left_rect = cv2.remap(left_frame, left_map1, left_map2, cv2.INTER_LINEAR)
    right_rect = cv2.remap(right_frame, right_map1, right_map2, cv2.INTER_LINEAR)

    # 计算视差
    disp = stereo.compute(left_rect, right_rect).astype(np.float32) / 16

    # BM3D滤波（核心改进）
    disp_filtered = bm3d_denoise(disp, sigma=0.8)

    # 生成彩色视差图
    disp_color = cv2.applyColorMap(cv2.normalize(disp_filtered, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLORMAP_JET)

    # 三维重建与显示
    threeD = cv2.reprojectImageTo3D(disp_filtered, Q)

    # 显示滤波后的彩色视差图
    cv2.imshow("BM3D Filtered Color Disparity", disp_color)

    if cv2.waitKey(1) & 0xFF == ord('q'): break

capture.release()
cv2.destroyAllWindows()
