"""Day 24 · Nhánh AV · Phần bạn tự viết (TODO 1–8 và BONUS).

Mỗi TODO nằm giữa hai dòng ``# BEGIN TODO n`` / ``# END TODO n``. Chỉ sửa phần thân giữa hai dòng
đó; chữ ký hàm, docstring và tên hàm giữ nguyên vì ``scaffold.py``, ``experiments.py`` và bộ test gọi
đúng các tên này.

Quy ước dùng chung:

* trạng thái mục tiêu ``x4 = [x, y, vx, vy]`` trong hệ toạ độ thế giới (mô hình vận tốc không đổi, CV);
* tư thế xe ego ``ego = (ex, ey, eyaw, evx, evy)`` (vị trí, hướng, vận tốc trong hệ thế giới);
* radar đo ``[r, bearing, range_rate]``, camera đo ``[r, bearing]``; bearing đo so với hướng xe ego,
  dương ngược chiều kim đồng hồ, luôn gói về ``[-pi, pi)``;
* dự đoán quỹ đạo cho 12 thời điểm 0.5, 1.0, …, 6.0 s (``HORIZONS``).

Chỉ dùng NumPy (và các hàm tiện ích có sẵn trong ``avsim``).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from avsim.assign import hungarian_numpy
from avsim.metrics import chi2_ppf

__all__ = [
    "HORIZONS", "wrap_angle",
    "cv_transition", "process_noise",
    "h_polar", "H_polar", "joseph_update",
    "nis_statistic", "nis_consistency", "innovation_whiteness",
    "gate_and_associate",
    "estimate_time_offset",
    "predict_cv", "estimate_turn_rate", "predict_ctrv",
    "predict_multimodal", "brier_min_fde",
    "diagnose",
    "ci_fuse", "oosm_reprocess", "cusum",
]

HORIZONS = np.arange(1, 13) * 0.5  # 0.5 … 6.0 s


def wrap_angle(a):
    """Gói góc (rad) về ``[-pi, pi)``; nhận số hoặc mảng."""
    return (np.asarray(a, float) + math.pi) % (2 * math.pi) - math.pi


# =============================================================================== TODO 1
def cv_transition(dt: float) -> np.ndarray:
    """Ma trận chuyển trạng thái F (4×4) của mô hình vận tốc không đổi sau bước ``dt`` giây.

    ``x_{k+1} = F x_k`` với ``x = [x, y, vx, vy]``.
    """
    # BEGIN TODO 1
    F = np.eye(4)
    F[0, 2] = F[1, 3] = float(dt)
    return F
    # END TODO 1


def process_noise(dt: float, sigma_a: float) -> np.ndarray:
    """Nhiễu quá trình Q (4×4) của mô hình gia tốc trắng rời rạc.

    Gia tốc là nhiễu trắng độ lệch chuẩn ``sigma_a`` (m/s²) trên mỗi trục, giữ không đổi trong bước
    ``dt``. Với ``q = sigma_a²``: khối vị trí ``q dt⁴/4``, khối chéo vị trí–vận tốc ``q dt³/2``,
    khối vận tốc ``q dt²``; hai trục x, y độc lập. Q phải đối xứng và nửa xác định dương.
    """
    # BEGIN TODO 1
    G = np.vstack([0.5 * dt ** 2 * np.eye(2), dt * np.eye(2)])
    return sigma_a ** 2 * (G @ G.T)
    # END TODO 1


# =============================================================================== TODO 2
def h_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Phép đo dự đoán của radar (``m = 3``) hoặc camera (``m = 2``) cho trạng thái ``x4``.

    Returns:
        ``[r, bearing, range_rate][:m]`` với ``r`` khoảng cách ego–mục tiêu, ``bearing`` góc nhìn so với
        hướng xe ego (đã gói về ``[-pi, pi)``), ``range_rate`` vận tốc tương đối chiếu lên đường ngắm.
    """
    # BEGIN TODO 2
    dx, dy = float(x4[0] - ego[0]), float(x4[1] - ego[1])
    r = math.hypot(dx, dy)
    bearing = float(wrap_angle(math.atan2(dy, dx) - ego[2]))
    rr = (dx * (x4[2] - ego[3]) + dy * (x4[3] - ego[4])) / max(r, 1e-9)
    return np.array([r, bearing, rr], float)[:m]
    # END TODO 2


def H_polar(x4, ego, m: int = 3) -> np.ndarray:
    """Jacobian ``∂h/∂x`` (m×4) của :func:`h_polar` tại ``x4`` (đạo hàm giải tích, không sai phân)."""
    # BEGIN TODO 2
    d = np.asarray(x4[:2], float) - np.asarray(ego[:2], float)
    v = np.asarray(x4[2:4], float) - np.asarray(ego[3:5], float)
    r = max(float(np.linalg.norm(d)), 1e-9)
    H = np.zeros((3, 4))
    H[0, :2] = d / r
    H[1, :2] = [-d[1] / r ** 2, d[0] / r ** 2]
    H[2, :2] = v / r - d * float(d @ v) / r ** 3
    H[2, 2:] = d / r
    return H[:m]
    # END TODO 2


def joseph_update(x, P, z, z_hat, H, R, angle_index=1):
    """Một bước cập nhật EKF dạng Joseph.

    Args:
        x: Trạng thái trước cập nhật ``(n,)``.
        P: Hiệp phương sai trước cập nhật ``(n, n)``.
        z: Phép đo ``(m,)``.
        z_hat: Phép đo dự đoán ``h(x)`` ``(m,)``.
        H: Jacobian ``(m, n)``.
        R: Hiệp phương sai nhiễu đo ``(m, m)``.
        angle_index: Chỉ số thành phần góc trong phép đo cần gói về ``[-pi, pi)`` (``None`` nếu không có).

    Returns:
        ``(x_new, P_new, nu, S)``: trạng thái và hiệp phương sai sau cập nhật, innovation ``nu = z − z_hat``
        (đã gói góc) và hiệp phương sai innovation ``S = H P Hᵀ + R``. ``P_new`` phải đối xứng.
    """
    # BEGIN TODO 2
    x, P, H, R = (np.asarray(a, float) for a in (x, P, H, R))
    nu = np.asarray(z, float) - np.asarray(z_hat, float)
    if angle_index is not None:
        nu[angle_index] = wrap_angle(nu[angle_index])
    PHt = P @ H.T
    S = H @ PHt + R
    K = np.linalg.solve(S, PHt.T).T
    A = np.eye(len(x)) - K @ H
    P_new = A @ P @ A.T + K @ R @ K.T
    return x + K @ nu, (P_new + P_new.T) / 2, nu, S
    # END TODO 2


# =============================================================================== TODO 3
def nis_statistic(nu, S) -> float:
    """Normalised innovation squared ``nuᵀ S⁻¹ nu`` (giải hệ, không nghịch đảo ma trận)."""
    # BEGIN TODO 3
    nu = np.asarray(nu, float)
    return float(nu @ np.linalg.solve(np.asarray(S, float), nu))
    # END TODO 3


def nis_consistency(nis, dof: int, alpha: float = 0.05) -> dict:
    """Kiểm tra một chuỗi NIS có phù hợp phân phối χ²(``dof``) không.

    Returns:
        dict ``mean`` (trung bình NIS), ``mean_per_dof`` (= mean/dof, kỳ vọng ≈ 1), ``lo``/``hi`` (biên
        hai phía mức ``alpha`` cho MỘT giá trị NIS, ví dụ dof = 2: [0.051, 7.378]), ``frac_inside`` (tỉ lệ
        giá trị nằm trong ``[lo, hi]``, kỳ vọng ≈ 1 − alpha) và ``n``. Bỏ qua giá trị NaN.
    """
    # BEGIN TODO 3
    values = np.asarray(nis, float).ravel()
    values = values[np.isfinite(values)]
    lo, hi = chi2_ppf(alpha / 2, dof), chi2_ppf(1 - alpha / 2, dof)
    mean = float(np.mean(values)) if len(values) else float("nan")
    return {"mean": mean, "mean_per_dof": mean / dof, "lo": lo, "hi": hi,
            "frac_inside": float(np.mean((values >= lo) & (values <= hi))) if len(values) else float("nan"),
            "n": len(values)}
    # END TODO 3


def innovation_whiteness(nu, max_lag: int = 20) -> dict:
    """Kiểm tra innovation (chuẩn hoá, một chiều, theo thứ tự thời gian của MỘT track) có trắng không.

    Tự tương quan mẫu chuẩn hoá ``rho[k] = Σ e_t e_{t+k} / Σ e_t²`` (sau khi trừ trung bình) cho
    ``k = 1..max_lag``; với chuỗi trắng dài ``N``, mỗi ``rho[k]`` nằm trong ``±1.96/√N`` với xác suất ≈ 95 %.

    Returns:
        dict ``rho (max_lag,)``, ``bound``, ``n_outside`` (số lag vượt biên), ``white`` (``False`` khi
        ``n_outside >= 4`` trên 20 lag; tổng quát: ``n_outside >= ceil(0.2 · max_lag)``).
    """
    # BEGIN TODO 3
    e = np.asarray(nu, float).ravel()
    e = e[np.isfinite(e)]
    n = len(e)
    e = e - e.mean() if n else e
    denom = float(e @ e)
    rho = np.zeros(max_lag)
    if denom > 0:
        for k in range(1, min(max_lag, n - 1) + 1):
            rho[k - 1] = float(e[:-k] @ e[k:]) / denom
    bound = 1.96 / math.sqrt(n) if n else float("inf")
    outside = int(np.count_nonzero(np.abs(rho) > bound))
    return {"rho": rho, "bound": bound, "n_outside": outside,
            "white": outside < max(1, math.ceil(0.2 * max_lag))}
    # END TODO 3


# =============================================================================== TODO 4
def gate_and_associate(cost, gate: float):
    """Gating χ² rồi ghép tối ưu (Hungarian) giữa track và phép đo.

    Args:
        cost: ``(n_tracks, n_meas)`` khoảng cách Mahalanobis bình phương (có thể chứa ``inf``).
        gate: Ngưỡng chấp nhận, ví dụ ``chi2_ppf(0.99, m)`` (9.21 với m = 2, 11.34 với m = 3).

    Returns:
        ``(pairs, unmatched_tracks, unmatched_meas)``: ``pairs`` là list ``(i_track, j_meas)``, chỉ gồm cặp
        có ``cost <= gate``; một cặp bị loại vì gate thì cả hai phía đều thành "chưa ghép". Ma trận có thể
        không vuông hoặc rỗng. Dùng ``avsim.assign.hungarian_numpy`` (không cần SciPy).
    """
    # BEGIN TODO 4
    cost = np.asarray(cost, float)
    nt, nm = cost.shape
    if not nt or not nm:
        return [], list(range(nt)), list(range(nm))
    valid = np.isfinite(cost) & (cost <= gate)
    # A forbidden edge must cost more than every admissible edge combined:
    # first maximise the number of matches, then minimise their total cost.
    largest = max(1.0, float(np.max(np.abs(cost[valid]))) if valid.any() else 1.0)
    penalty = (min(nt, nm) + 1) * (2 * largest + 1)
    ri, cj = hungarian_numpy(np.where(valid, cost, penalty))
    pairs = [(int(i), int(j)) for i, j in zip(ri, cj) if valid[i, j]]
    used_t, used_m = {i for i, _ in pairs}, {j for _, j in pairs}
    return pairs, [i for i in range(nt) if i not in used_t], [j for j in range(nm) if j not in used_m]
    # END TODO 4


# =============================================================================== TODO 5
def estimate_time_offset(run, taus=None) -> dict:
    """Ước lượng độ trễ thêm ``tau`` (s) của một cảm biến bằng cách quét NIS.

    Args:
        run: Hàm ``run(tau) -> array`` trả về các giá trị NIS/dof của cảm biến cần kiểm tra (được giám sát
            thụ động, không kéo track) sau khi đã trừ ``tau`` khỏi time stamp của nó. ``scaffold.nis_scan_runner``
            tạo sẵn hàm này từ dữ liệu.
        taus: Các giá trị thử (s); mặc định 0, 0.05, …, 0.6.

    Returns:
        dict ``tau`` (ước lượng), ``taus`` và ``score`` (thống kê đã dùng cho từng ``tau``).

    Ý tưởng: dữ liệu cũ nhưng mang time stamp hiện tại làm mục tiêu trông như ở vị trí cũ, nên NIS lớn;
    trừ đúng ``tau`` thì innovation nhỏ nhất. Chọn ``tau`` cực tiểu hoá thống kê, rồi tinh chỉnh bằng
    parabol qua ba điểm quanh cực tiểu.
    """
    # BEGIN TODO 5
    taus = np.arange(13, dtype=float) * 0.05 if taus is None else np.asarray(taus, float)
    if taus.ndim != 1 or not len(taus) or np.any(np.diff(taus) <= 0):
        raise ValueError("taus must be a nonempty, strictly increasing grid")
    score = []
    for tau in taus:
        values = np.asarray(run(float(tau)), float)
        values = values[np.isfinite(values)]
        score.append(float(np.mean(values)) if values.size else float("inf"))
    score = np.asarray(score)
    if not np.isfinite(score).any():
        raise ValueError("No finite NIS values in the offset scan")
    i = int(np.argmin(score))
    tau = float(taus[i])
    if 0 < i < len(taus) - 1 and np.isfinite(score[i - 1:i + 2]).all():
        # Centre x before fitting to avoid cancellation on nonzero grids.
        a, b, _ = np.polyfit(taus[i - 1:i + 2] - tau, score[i - 1:i + 2], 2)
        if a > 0:
            tau = float(np.clip(tau - b / (2 * a), taus[i - 1], taus[i + 1]))
    return {"tau": tau, "taus": taus, "score": score}
    # END TODO 5


# =============================================================================== TODO 6
def predict_cv(x4, times=HORIZONS) -> np.ndarray:
    """Dự đoán vận tốc không đổi: vị trí ``(H, 2)`` tại các thời điểm ``times``."""
    # BEGIN TODO 6
    x4 = np.asarray(x4, float)
    return x4[:2] + np.asarray(times, float)[:, None] * x4[2:4]
    # END TODO 6


def estimate_turn_rate(vel_hist, dt: float, window: float = 1.0) -> float:
    """Tốc độ quay ω (rad/s) từ lịch sử vận tốc ``(n, 2)`` cách nhau ``dt`` giây.

    Lấy thay đổi hướng (đã gói góc) giữa mẫu cuối và mẫu cách đó ``window`` giây, chia cho thời gian.
    Trả 0 khi lịch sử quá ngắn hoặc một trong hai tốc độ < 1 m/s (hướng không xác định).
    """
    # BEGIN TODO 6
    vel = np.asarray(vel_hist, float)
    if dt <= 0 or window <= 0:
        return 0.0
    steps = max(1, int(round(window / dt)))
    if len(vel) <= steps or min(np.linalg.norm(vel[-1]), np.linalg.norm(vel[-1 - steps])) < 1.0:
        return 0.0
    yaw1 = math.atan2(vel[-1, 1], vel[-1, 0])
    yaw0 = math.atan2(vel[-1 - steps, 1], vel[-1 - steps, 0])
    return float(wrap_angle(yaw1 - yaw0)) / (steps * dt)
    # END TODO 6


def predict_ctrv(x4, omega: float, tau: float = 3.0, times=HORIZONS) -> np.ndarray:
    """Dự đoán tốc độ quay và vận tốc không đổi (CTRV), ω giảm dần với hằng số thời gian ``tau``.

    Hướng ``yaw(t) = yaw0 + ω·tau·(1 − e^{−t/tau})`` (``tau = inf`` là CTRV sách giáo khoa), tốc độ giữ
    nguyên; tích phân số bước 0.05 s (điểm giữa). Với ω = 0 kết quả trùng :func:`predict_cv`.

    Returns:
        ``(H, 2)`` vị trí.
    """
    # BEGIN TODO 6
    times = np.asarray(times, float)
    if np.any(times < 0) or tau <= 0:
        raise ValueError("Prediction times must be nonnegative and tau positive")
    if abs(omega) < 1e-12:
        return predict_cv(x4, times)
    speed = math.hypot(x4[2], x4[3])
    yaw0 = math.atan2(x4[3], x4[2])
    xy, t0 = np.asarray(x4[:2], float).copy(), 0.0
    out = np.empty((len(times), 2))
    for j in np.argsort(times, kind="stable"):
        target = float(times[j])
        n = max(1, int(math.ceil((target - t0) / 0.05)))
        h = (target - t0) / n
        mid = t0 + (np.arange(n) + 0.5) * h
        turn = omega * mid if math.isinf(tau) else -omega * tau * np.expm1(-mid / tau)
        angle = yaw0 + turn
        xy += speed * h * np.array([np.cos(angle).sum(), np.sin(angle).sum()])
        out[j] = xy
        t0 = target
    return out
    # END TODO 6


# =============================================================================== TODO 7
def predict_multimodal(x4, road, times=HORIZONS, t_change: float = 3.5, prior=(0.8, 0.1, 0.1),
                       v_lat: float = 0.6, sigma_vd: float = 0.4):
    """Ba mode bám làn: giữ làn, đổi sang làn trái, đổi sang làn phải.

    Chiếu ``x4`` lên đường (``road.project`` → ``s, d, ryaw``), tách vận tốc dọc ``vs`` và ngang ``vd``.
    Mỗi mode đi dọc đường với ``s + vs·t`` và dịch ngang theo đa thức bậc 5 (smoothstep
    ``u³(10 − 15u + 6u²)``, ``u = min(t/T, 1)``) từ ``d`` hiện tại tới tâm làn đích:

    * mode 0 giữ làn: tâm làn hiện tại, ``T = 2`` s;
    * mode 1 đổi trái (làn chỉ số lớn hơn, ``d`` dương hơn), ``T = t_change``;
    * mode 2 đổi phải, ``T = t_change``.

    Xác suất: ``prior`` nhân với hợp lý Gauss của ``vd`` (trung bình 0, ``+v_lat``, ``−v_lat``; độ lệch
    ``sigma_vd``), rồi chuẩn hoá. Làn không tồn tại có xác suất 0 (mode đó trùng mode giữ làn).

    Returns:
        ``(modes (3, H, 2), prob (3,))`` với ``prob.sum() == 1``.
    """
    # BEGIN TODO 7
    times = np.asarray(times, float)
    s, d, ryaw = road.project(x4[0], x4[1])
    c, sn = math.cos(ryaw), math.sin(ryaw)
    vs, vd = c * x4[2] + sn * x4[3], -sn * x4[2] + c * x4[3]
    lane = int(road.lane_index(d))
    targets = [lane, lane + 1, lane - 1]
    modes = np.empty((3, len(times), 2))
    logp = np.log(np.maximum(np.asarray(prior, float), np.finfo(float).tiny))
    logp -= 0.5 * ((vd - np.array([0.0, v_lat, -v_lat])) / sigma_vd) ** 2
    logp[np.asarray(prior) <= 0] = -np.inf
    for mode, dest in enumerate(targets):
        if not 0 <= dest < road.lanes:
            modes[mode] = modes[0]
            logp[mode] = -np.inf
            continue
        u = np.clip(times / (2.0 if mode == 0 else t_change), 0.0, 1.0)
        lateral = d + (float(road.lane_d(dest)) - d) * u ** 3 * (10 - 15 * u + 6 * u ** 2)
        xx, yy, _ = road.to_xy(s + vs * times, lateral)
        modes[mode] = np.column_stack([xx, yy])
    if not np.isfinite(logp).any():
        raise ValueError("At least one valid lane must have a positive prior")
    prob = np.exp(logp - np.max(logp))
    return modes, prob / prob.sum()
    # END TODO 7


def brier_min_fde(modes, prob, gt) -> dict:
    """minFDE và brier-minFDE của một dự đoán đa mode.

    Args:
        modes: ``(M, H, 2)``.
        prob: ``(M,)`` xác suất các mode.
        gt: ``(H, 2)`` quỹ đạo thật.

    Returns:
        dict ``min_fde`` (sai số điểm cuối nhỏ nhất qua các mode), ``best`` (chỉ số mode đó) và
        ``brier_min_fde = min_fde + (1 − p_best)²``. Đổi xác suất thì brier đổi, minFDE không đổi.
    """
    # BEGIN TODO 7
    fde = np.linalg.norm(np.asarray(modes, float)[:, -1] - np.asarray(gt, float)[-1], axis=1)
    best = int(np.argmin(fde))
    value = float(fde[best])
    return {"min_fde": value, "best": best,
            "brier_min_fde": value + (1.0 - float(np.asarray(prob)[best])) ** 2}
    # END TODO 7


# =============================================================================== TODO 8
def diagnose(meas: dict, rows: dict) -> dict:
    """Tìm cảm biến lỗi, loại lỗi và thời điểm bắt đầu.

    Args:
        meas: Luồng đo (``t``, ``sensor`` …) từ ``Scenario.measurements()``.
        rows: Innovation "bỏ-một-cảm-biến" (leave-one-out) theo mã cảm biến 0/1/2, do
            ``scaffold.loo_innovations`` tạo: mỗi phần tử là dict ``t (n,)`` (đã sắp xếp), ``nu (n, m)``
            innovation thô, ``sd (n, m)`` độ lệch chuẩn dự đoán, ``g (n, m)`` đạo hàm theo thời gian của
            phép đo dự đoán (dữ liệu cũ ``tau`` giây ≈ ``z_hat + tau·g``), ``z_hat (n, m)``.

    Returns:
        dict ``sensor`` (``'lidar' | 'radar' | 'camera'``), ``type`` (``'bias' | 'latency' | 'dropout'``),
        ``onset`` (s), ``score`` (> 1 là có lỗi), ``code`` (0/1/2), ``estimate`` (bias: dict ``bias (3,)``
        + ``scale``; latency: ``tau`` giây; dropout: ``None``) và ``candidates`` (mọi giả thuyết vượt ngưỡng,
        điểm giảm dần).

    Gợi ý thuật toán:

    1. dropout: khoảng trống > 1 s giữa hai time stamp liên tiếp của một cảm biến;
    2. với từng cảm biến, chuẩn hoá ``nn = nu/sd`` và ``gn = g/sd``; với mỗi onset ứng viên ``i`` (dùng
       tổng tích luỹ ngược) tính thống kê GLR "bias" ``|Σ nn|²/n`` và "latency" ``(Σ gn·nn)²/Σ|gn|²``
       (chỉ khi ``tau = Σ gn·nn / Σ|gn|²`` nằm trong (0.1, 1) s); chia cho ngưỡng báo động giả để được
       ``score``; lấy giả thuyết điểm cao nhất.
    """
    # BEGIN TODO 8
    names = ("lidar", "radar", "camera")
    candidates, gaps = [], []
    for code, name in enumerate(names):
        stamps = np.unique(np.asarray(meas["t"])[np.asarray(meas["sensor"]) == code])
        if len(stamps) > 1:
            gap = np.diff(stamps)
            j = int(np.argmax(gap))
            if gap[j] > 1.0:
                # Missing scans cannot be repaired by a measurement bias/offset.
                gaps.append({"sensor": name, "type": "dropout", "onset": float(stamps[j]),
                             "score": float(gap[j]), "code": code, "estimate": None})
        row = rows.get(code)
        if row is None or len(row["t"]) < 40:
            continue
        tt = np.asarray(row["t"], float)
        nu, sd, g, zh = (np.asarray(row[k], float) for k in ("nu", "sd", "g", "z_hat"))
        keep = np.isfinite(tt) & np.all(np.isfinite(nu) & np.isfinite(sd) & (sd > 0) & np.isfinite(g), axis=1)
        tt, nu, sd, g, zh = (a[keep] for a in (tt, nu, sd, g, zh))
        order = np.argsort(tt, kind="stable")
        tt, nu, sd, g, zh = (a[order] for a in (tt, nu, sd, g, zh))
        n, m = nu.shape
        if n < 40:
            continue
        nn, gn = nu / sd, g / sd
        count = np.arange(n, 0, -1)
        sums = np.cumsum(nn[::-1], axis=0)[::-1]
        cross = np.cumsum(np.sum(gn * nn, axis=1)[::-1])[::-1]
        energy = np.cumsum(np.sum(gn * gn, axis=1)[::-1])[::-1]
        valid = (count >= 30) & (tt >= tt[0] + 1.0) & (tt <= tt[-1] - 1.0)
        bias_score = np.sum(sums ** 2, axis=1) / count / chi2_ppf(1 - 1e-5, m)
        tau = cross / np.maximum(energy, 1e-12)
        latency_score = cross ** 2 / np.maximum(energy, 1e-12) / chi2_ppf(1 - 1e-5, 1)
        for kind, scores, eligible in (("bias", bias_score, valid),
                                        ("latency", latency_score, valid & (tau > 0.1) & (tau < 1.0))):
            scores = np.where(eligible, scores, -np.inf)
            j = int(np.argmax(scores))
            if scores[j] <= 1:
                continue
            if kind == "latency":
                estimate = float(tau[j])
            else:
                weight = 1 / sd[j:] ** 2
                b = np.zeros(3)
                b[:m] = np.sum(weight * nu[j:], axis=0) / np.sum(weight, axis=0)
                scale = 1.0
                if code == 2:
                    # Camera range bias is multiplicative; bearing stays additive.
                    r = zh[j:, 0]
                    w = weight[:, 0]
                    scale += float(np.sum(w * r * nu[j:, 0]) / max(np.sum(w * r * r), 1e-12))
                    scale = max(scale, 0.1)
                    b[0] = 0.0
                estimate = {"bias": b, "scale": scale}
            candidates.append({"sensor": name, "type": kind, "onset": float(tt[j]),
                               "score": float(scores[j]), "code": code, "estimate": estimate})
    # A multi-second hole is direct evidence, stronger than indirect residuals.
    if gaps:
        gaps.sort(key=lambda c: -c["score"])
        return {**gaps[0], "candidates": gaps}
    candidates.sort(key=lambda c: -c["score"])
    if candidates:
        return {**candidates[0], "candidates": candidates}
    return {"sensor": None, "type": None, "onset": None, "score": 0.0,
            "code": None, "estimate": None, "candidates": []}
    # END TODO 8


# =============================================================================== BONUS
def ci_fuse(xa, Pa, xb, Pb, n_grid: int = 101):
    """Covariance intersection (B1): hợp nhất hai ước lượng có tương quan chưa biết.

    ``P⁻¹ = ω Pa⁻¹ + (1 − ω) Pb⁻¹``, ``x = P (ω Pa⁻¹ xa + (1 − ω) Pb⁻¹ xb)``, chọn ``ω ∈ [0, 1]`` cực tiểu
    ``trace(P)`` (lưới ``n_grid`` điểm).

    Returns:
        ``(x, P, omega)``.
    """
    # BEGIN BONUS
    xa, xb = np.asarray(xa, float), np.asarray(xb, float)
    eye = np.eye(len(xa))
    Ia, Ib = np.linalg.solve(Pa, eye), np.linalg.solve(Pb, eye)
    best = None
    for omega in np.linspace(0.0, 1.0, n_grid):
        P = np.linalg.solve(omega * Ia + (1 - omega) * Ib, eye)
        objective = float(np.trace(P))
        if best is None or objective < best[0]:
            x = P @ (omega * (Ia @ xa) + (1 - omega) * (Ib @ xb))
            best = (objective, x, (P + P.T) / 2, float(omega))
    if best is None:
        raise ValueError("n_grid must be positive")
    return best[1:]
    # END BONUS


def oosm_reprocess(history: list, scan: tuple):
    """Xử lý phép đo đến muộn (B2) bằng cách sắp xếp lại và chạy lại.

    Args:
        history: List các mục ``(t, sensor, z, ego, snapshot)`` đã xử lý, tăng dần theo ``t``;
            ``snapshot`` là bản sao tracker NGAY TRƯỚC khi xử lý mục đó.
        scan: ``(t, sensor, z, ego)`` của phép đo đến muộn (``t`` nhỏ hơn thời điểm hiện tại của tracker).

    Returns:
        ``(tracker, new_history)``: tracker sau khi đã chạy lại từ snapshot trước ``t`` với ``scan`` chèn
        đúng thứ tự, và lịch sử mới (snapshot được tạo lại cho các mục đã chạy lại). Dùng
        ``copy.deepcopy`` để sao tracker; mỗi mục chạy bằng ``tracker.predict(t)`` rồi
        ``tracker.update(sensor, t, z, ego)``.
    """
    # BEGIN BONUS
    if not history or scan[0] < history[0][0] or scan[0] >= history[-1][0]:
        raise ValueError("Late scan must be inside the retained history")
    start = next(i for i, entry in enumerate(history) if entry[0] > scan[0])
    tracker = copy.deepcopy(history[start][4])
    new_history = copy.deepcopy(history[:start])
    replay = [tuple(scan)] + [tuple(entry[:4]) for entry in history[start:]]
    for t, sensor, z, ego in replay:
        new_history.append((t, sensor, copy.deepcopy(z), copy.deepcopy(ego), copy.deepcopy(tracker)))
        tracker.predict(t)
        tracker.update(sensor, t, z, ego)
    return tracker, new_history
    # END BONUS


def cusum(s, nu: float = 1.5, h: float = 4.5):
    """CUSUM một phía (B3): ``g_k = max(0, g_{k-1} + s_k − nu)``, báo động khi ``g_k > h``.

    Args:
        s: Chuỗi thống kê (ví dụ NIS/dof theo thời gian).
        nu: Độ trôi cho phép (lớn hơn trung bình lúc bình thường, ≈ 1).
        h: Ngưỡng báo động (≈ 4–5).

    Returns:
        ``(g (n,), alarm_index)``; ``alarm_index`` là ``None`` nếu không báo động.
    """
    # BEGIN BONUS
    values = np.asarray(s, float).ravel()
    out = np.zeros(len(values))
    level, alarm = 0.0, None
    for k, value in enumerate(values):
        level = max(0.0, level + value - nu)
        out[k] = level
        if alarm is None and level > h:
            alarm = k
    return out, alarm
    # END BONUS
