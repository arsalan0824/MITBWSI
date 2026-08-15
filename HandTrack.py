import time
import numpy as np
import cv2

W, H = 640, 480
L = np.array([90.0, 70.0, 40.0])
PALM_R = 60
BASES = np.deg2rad([-30.0, -90.0, -150.0])
COUPLE = 0.67
SKIN = (150, 180, 220)
SERVO_MIN_US, SERVO_MAX_US = 500, 2500
CROP = 300
RES = 20


def base_point(center, base):
    return np.array(center, float) + PALM_R * 0.6 * np.array([np.cos(base), np.sin(base)])


def fk_points(q, base, center):
    p0 = base_point(center, base)
    a1 = base + np.deg2rad(q[0])
    a2 = a1 + np.deg2rad(q[1])
    a3 = a2 + COUPLE * np.deg2rad(q[1])
    p1 = p0 + L[0] * np.array([np.cos(a1), np.sin(a1)])
    p2 = p1 + L[1] * np.array([np.cos(a2), np.sin(a2)])
    p3 = p2 + L[2] * np.array([np.cos(a3), np.sin(a3)])
    return p0, p1, p2, p3


def render_hand(q, center=(320, 300)):
    img = np.zeros((H, W, 3), np.uint8)
    cv2.circle(img, center, PALM_R, SKIN, -1)
    for base, qf in zip(BASES, q):
        pts = fk_points(qf, base, center)
        for i, th in zip(range(3), (15, 14, 12)):
            cv2.line(img, tuple(pts[i].astype(int)), tuple(pts[i + 1].astype(int)), SKIN, th)
    return img


def augment(img, rng):
    h, w = img.shape[:2]
    out = img.astype(np.float32) * rng.uniform(0.35, 1.4) + rng.uniform(-25, 25)
    out = out * np.linspace(rng.uniform(0.6, 1.0), rng.uniform(0.9, 1.3), w, dtype=np.float32)[None, :, None]
    out = out + rng.normal(0, rng.uniform(2, 10), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-8, 8), 1.0)
    M[:, 2] += rng.uniform(-30, 30, 2)
    return cv2.warpAffine(out, M, (w, h)), M


def segment(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (7, 7), 0)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)


def largest_contour(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(contours, key=cv2.contourArea) if contours else None


def palm_center(mask):
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, r, _, loc = cv2.minMaxLoc(dist)
    return np.array(loc, float), r


def fingertips(contour, center, rotation_deg):
    pts = contour[:, 0, :].astype(float)
    rel = pts - center
    ang = np.arctan2(rel[:, 1], rel[:, 0])
    dist = np.linalg.norm(rel, axis=1)
    tips = []
    for base in BASES:
        diff = np.angle(np.exp(1j * (ang - (base - np.deg2rad(rotation_deg)))))
        mask = (diff > np.deg2rad(-12)) & (diff < np.deg2rad(50))
        if not mask.any():
            tips.append(None)
            continue
        tip = pts[np.argmax(np.where(mask, dist, -1))]
        tips.append(tip - 6.0 * (tip - center) / (np.linalg.norm(tip - center) + 1e-9))
    return tips


def fk(q, base, base_pt):
    return fk_points(q, base, base_pt - PALM_R * 0.6 * np.array([np.cos(base), np.sin(base)]))[3]


def jacobian(q, base, base_pt):
    eps = 1e-4
    J = np.zeros((2, 2))
    f0 = fk(q, base, base_pt)
    for j in range(2):
        dq = np.array(q, float)
        dq[j] += eps
        J[:, j] = (fk(dq, base, base_pt) - f0) / eps
    return J


def inverse_kinematics(target, base, base_pt, q0, lam=1e-2, iters=200):
    q = np.array(q0, float)
    lo, hi = np.array([-10.0, 0.0]), np.array([40.0, 80.0])
    for _ in range(iters):
        e = target - fk(q, base, base_pt)
        if np.linalg.norm(e) < 1e-2:
            break
        J = jacobian(q, base, base_pt)
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + lam * np.eye(2), e), lo, hi)
    return q


def angle_to_pwm(angle_deg):
    a = np.clip(angle_deg, 0, 180)
    return int(SERVO_MIN_US + (SERVO_MAX_US - SERVO_MIN_US) * a / 180.0)


def track(img, rotation_deg=0.0):
    mask = segment(img)
    cnt = largest_contour(mask)
    if cnt is None:
        return None
    center, _ = palm_center(mask)
    tips = fingertips(cnt, center, rotation_deg)
    q = []
    for t, b in zip(tips, BASES):
        if t is None:
            q.append([np.nan, np.nan])
            continue
        q.append(inverse_kinematics(t, b, base_point(center, b), [15.0, 30.0]))
    q = np.array(q)
    pwm = [[None if np.isnan(v) else angle_to_pwm(v * 2.0) for v in row] for row in q]
    return q, pwm, center, mask


def crop_features(mask, center):
    cx, cy = int(center[0]), int(center[1])
    pad = cv2.copyMakeBorder(mask, CROP, CROP, CROP, CROP, cv2.BORDER_CONSTANT, value=0)
    patch = pad[cy + CROP - CROP // 2: cy + CROP + CROP // 2, cx + CROP - CROP // 2: cx + CROP + CROP // 2]
    small = cv2.resize(patch, (RES, RES), interpolation=cv2.INTER_AREA)
    return (small.astype(np.float32) / 255.0).ravel()


def make_dataset(n, rng):
    X, Y = [], []
    for _ in range(n):
        truth = np.column_stack([rng.uniform(0, 20, 3), rng.uniform(10, 50, 3)])
        img, _ = augment(render_hand(truth), rng)
        mask = segment(img)
        center, _ = palm_center(mask)
        X.append(crop_features(mask, center))
        Y.append(truth.ravel() / 60.0)
    return np.array(X), np.array(Y)


class VIB:
    def __init__(self, d_in, d_z, d_h, d_out, beta, seed=0):
        r = np.random.default_rng(seed)
        self.beta = beta
        self.d_z = d_z
        self.p = {
            "Wm": r.normal(0, 0.05, (d_in, d_z)), "bm": np.zeros(d_z),
            "Wl": r.normal(0, 0.01, (d_in, d_z)), "bl": np.full(d_z, -2.0),
            "W1": r.normal(0, 0.3, (d_z, d_h)), "b1": np.zeros(d_h),
            "W2": r.normal(0, 0.3, (d_h, d_out)), "b2": np.zeros(d_out),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def forward(self, X, rng=None, sample=True):
        p = self.p
        mu = X @ p["Wm"] + p["bm"]
        logvar = np.clip(X @ p["Wl"] + p["bl"], -8, 4)
        eps = rng.standard_normal(mu.shape) if (sample and rng is not None) else np.zeros_like(mu)
        z = mu + np.exp(0.5 * logvar) * eps
        h = np.tanh(z @ p["W1"] + p["b1"])
        y = h @ p["W2"] + p["b2"]
        return y, (X, mu, logvar, eps, z, h)

    def loss_and_grads(self, X, Y, rng):
        p = self.p
        n = X.shape[0]
        y, (X, mu, logvar, eps, z, h) = self.forward(X, rng)
        err = y - Y
        mse = np.mean(np.sum(err ** 2, axis=1))
        kl = np.mean(0.5 * np.sum(np.exp(logvar) + mu ** 2 - 1 - logvar, axis=1))
        loss = mse + self.beta * kl
        dy = 2 * err / n
        g = {"W2": h.T @ dy, "b2": dy.sum(0)}
        dh = dy @ p["W2"].T
        dpre = dh * (1 - h ** 2)
        g["W1"] = z.T @ dpre
        g["b1"] = dpre.sum(0)
        dz = dpre @ p["W1"].T
        dmu = dz + self.beta * mu / n
        dlogvar = dz * eps * 0.5 * np.exp(0.5 * logvar) + self.beta * 0.5 * (np.exp(logvar) - 1) / n
        g["Wm"] = X.T @ dmu
        g["bm"] = dmu.sum(0)
        g["Wl"] = X.T @ dlogvar
        g["bl"] = dlogvar.sum(0)
        return loss, mse, kl, g

    def step(self, g, lr=3e-3):
        self.t += 1
        for k in self.p:
            self.m[k] = 0.9 * self.m[k] + 0.1 * g[k]
            self.v[k] = 0.999 * self.v[k] + 0.001 * g[k] ** 2
            mh = self.m[k] / (1 - 0.9 ** self.t)
            vh = self.v[k] / (1 - 0.999 ** self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)

    def fit(self, X, Y, epochs=150, batch=64, seed=0):
        rng = np.random.default_rng(seed)
        for _ in range(epochs):
            idx = rng.permutation(len(X))
            for s in range(0, len(X), batch):
                b = idx[s:s + batch]
                _, _, _, g = self.loss_and_grads(X[b], Y[b], rng)
                self.step(g)

    def evaluate(self, X, Y):
        y, (_, mu, logvar, _, _, _) = self.forward(X, sample=False)
        mae = np.mean(np.abs(y - Y)) * 60.0
        kl = np.mean(0.5 * np.sum(np.exp(logvar) + mu ** 2 - 1 - logvar, axis=1))
        return mae, kl


def main():
    rng = np.random.default_rng(0)
    errs, lats = [], []
    for _ in range(40):
        truth = np.column_stack([rng.uniform(0, 20, 3), rng.uniform(10, 50, 3)])
        img, M = augment(render_hand(truth), rng)
        rot = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
        t0 = time.perf_counter()
        r = track(img, -rot)
        lats.append((time.perf_counter() - t0) * 1000)
        errs.append(np.nanmean(np.abs(r[0] - truth)))
    print("geometric tracker under augmentation: %.2f deg mean abs error, %.2f ms/frame" % (np.mean(errs), np.mean(lats)))

    truth = np.array([[5.0, 20.0], [10.0, 35.0], [15.0, 45.0]])
    r = track(render_hand(truth))
    print("example truth (MCP, PIP deg per finger):\n", truth)
    print("IK estimate:\n", np.round(r[0], 1))
    print("PWM (us, MCP/PIP):", r[1])

    Xtr, Ytr = make_dataset(500, rng)
    Xte, Yte = make_dataset(150, np.random.default_rng(99))
    print("\nVIB beta trade-off (loss = MSE + beta * KL)")
    print("beta      test_MAE_deg   KL_nats")
    for beta in [0.0, 0.001, 0.01, 0.1, 1.0]:
        net = VIB(Xtr.shape[1], 8, 32, 6, beta)
        net.fit(Xtr, Ytr)
        mae, kl = net.evaluate(Xte, Yte)
        print("%-8g  %-12.2f   %.2f" % (beta, mae, kl))


if __name__ == "__main__":
    main()