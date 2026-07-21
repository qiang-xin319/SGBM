import cv2
import numpy as np
import time
import math

# ------------------------- 双目相机参数 -------------------------------
left_camera_matrix = np.array([[524.7554, 0.0519, 645.4873],
                               [0, 525.5439, 369.2896],
                               [0., 0., 1.]])
right_camera_matrix = np.array([[522.7673, 0.1781, 645.8975],
                                [0, 523.4836, 352.8808],
                                [0., 0., 1.]])
left_distortion = np.array([-0.1122, 0.1456, 0.0007215, -0.0000329, -0.0810])
right_distortion = np.array([-0.1014, 0.1099, 0.0003939, -0.0001482, -0.0523])

R = np.array([[1.0000, 0.0028, -0.0053],
              [-0.0028, 1.0000, -0.0017],
              [0.0053, 0.0017, 1.0000]])
T = np.array([-120.8869, -0.2829, 0.2560])

image_size = (1280, 720)

# 立体校正
R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(left_camera_matrix, left_distortion,
                                                  right_camera_matrix, right_distortion,
                                                  image_size, R, T)

left_map1, left_map2 = cv2.initUndistortRectifyMap(left_camera_matrix, left_distortion, R1, P1, image_size, cv2.CV_16SC2)
right_map1, right_map2 = cv2.initUndistortRectifyMap(right_camera_matrix, right_distortion, R2, P2, image_size, cv2.CV_16SC2)

# 鼠标回调函数
def on_mouse_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        threeD = param
        if np.isfinite(threeD[y, x][2]):
            X, Y, Z = threeD[y, x] / 1000.0
            print(f"\n像素坐标: ({x}, {y})")
            print(f"空间坐标: X={X:.3f} m, Y={Y:.3f} m, Z={Z:.3f} m")
            dist = np.sqrt(X**2 + Y**2 + Z**2)
            print(f"距离: {dist:.3f} m")
        else:
            print(f"\n像素坐标: ({x}, {y}) 无有效深度信息")

# 视频读取
cap = cv2.VideoCapture("myvideo.avi")
cv2.namedWindow("depth", cv2.WINDOW_NORMAL)

# 创建 StereoSGBM 和 WLS 过滤器
window_size = 5
min_disp = 0
num_disp = 192
stereo = cv2.StereoSGBM_create(
    minDisparity=min_disp,
    numDisparities=num_disp,
    blockSize=window_size,
    P1=8 * 3 * window_size ** 2,
    P2=32 * 3 * window_size ** 2,
    disp12MaxDiff=1,
    uniquenessRatio=10,
    speckleWindowSize=50,
    speckleRange=1,
    preFilterCap=63,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

wls_filter = cv2.ximgproc.createDisparityWLSFilter(matcher_left=stereo)
right_matcher = cv2.ximgproc.createRightMatcher(stereo)
wls_filter.setLambda(8000)
wls_filter.setSigmaColor(1.5)

fps = 0.0
while cap.isOpened():
    start_time = time.time()
    ret, frame = cap.read()
    if not ret:
        break

    left_raw = frame[:, :1280]
    right_raw = frame[:, 1280:2560]

    grayL = cv2.cvtColor(left_raw, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(right_raw, cv2.COLOR_BGR2GRAY)

    # 图像增强（可选）
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    grayL = clahe.apply(grayL)
    grayR = clahe.apply(grayR)

    # 校正图像
    rectL = cv2.remap(grayL, left_map1, left_map2, cv2.INTER_LINEAR)
    rectR = cv2.remap(grayR, right_map1, right_map2, cv2.INTER_LINEAR)

    # SGBM 计算视差图
    disp_left = stereo.compute(rectL, rectR).astype(np.int16)
    disp_right = right_matcher.compute(rectR, rectL).astype(np.int16)

    # WLS 滤波器
    filtered_disp = wls_filter.filter(disp_left, rectL, None, disp_right)

    # 归一化视差图并转为颜色图
    disp_vis = cv2.normalize(filtered_disp, None, 0, 255, cv2.NORM_MINMAX)
    disp_vis = np.uint8(disp_vis)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_JET)

    # 三维重建
    disparity_float = filtered_disp.astype(np.float32) / 16.0
    points_3D = cv2.reprojectImageTo3D(disparity_float, Q)
    points_3D *= 16  # 若 Q 未乘缩放因子，保留此步

    cv2.setMouseCallback("depth", on_mouse_click, points_3D)

    # 帧率统计
    fps = (fps + 1. / (time.time() - start_time)) / 2

    cv2.imshow("left", rectL)
    cv2.imshow("depth", disp_color)
    cv2.putText(frame, f"FPS: {fps:.2f}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
