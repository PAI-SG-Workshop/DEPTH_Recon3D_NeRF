"""
Phase 2 W4 items on one KITTI sequence (tracking 0005, frames 0-99, copied from the 4090 server to
~/Phase2/datasets/kitti_seq0005: image_02/*.png (left colour camera, KITTI-MOTS copy), velodyne/*.bin, oxts.txt, calib.txt).
Camera poses come from the OXTS GPS/IMU track and the KITTI calibration (no SfM). Test views = every 10th frame
(0, 10, ..., 90); the other 90 frames are used for fitting.

  nerf   NeuralRadianceFields: a small NeRF (positional encoding, MLP 6 x 192, 64 disparity-linear samples on
         [2, 80] m, no fine network), images at 1/4 resolution (310 x 94). Value = test PSNR; minimum = PSNR of the
         mean training image (also reported: PSNR of the nearest training frame copied).
  gs     GaussianSplatting: 3D Gaussians initialised from the LiDAR points of the training frames (coloured by
         projection), optimised with gsplat's rasteriser (no densification), same images and split. Same value and
         minimum as nerf. Needs the `gsplat` package (blocked(install) if it does not import).
  sflow  SceneFlow_Estimation: Neural Scene Flow Prior (per-pair MLP optimised at run time, Chamfer loss) on LiDAR
         pairs (t, t+1), t = 0, 10, ..., 90; ego motion removed with the OXTS poses, ground (z < -1.4 m) and points
         beyond 35 m dropped, 8,192 points. Value = 1 - Chamfer(source + flow, target) / Chamfer(ego-compensated source,
         target); minimum 0.10.
"""

import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import p2common as P

SEQ = Path.home() / "Phase2" / "datasets" / "kitti_seq0005"
DS = 4
TEST = list(range(0, 100, 10))


# ============================================================================ KITTI sequence
def read_calib(path):
    c = {}
    for line in Path(path).read_text().splitlines():
        if ":" not in line and " " in line:
            k, v = line.split(" ", 1)
        elif ":" in line:
            k, v = line.split(":", 1)
        else:
            continue
        c[k.strip()] = np.array([float(x) for x in v.split()])
    def h(m, rows):
        out = np.eye(4)
        out[:rows] = m.reshape(rows, -1)[:, :4] if m.size >= rows * 4 else np.pad(m.reshape(rows, -1), ((0, 0), (0, 1)))
        return out
    P2 = c["P2"].reshape(3, 4)
    Rr = np.eye(4)
    Rr[:3, :3] = c.get("R_rect", c.get("R0_rect")).reshape(3, 3)
    Tvc = h(c.get("Tr_velo_cam", c.get("Tr_velo_to_cam")), 3)
    Tiv = h(c.get("Tr_imu_velo", c.get("Tr_imu_to_velo")), 3)
    return P2, Rr, Tvc, Tiv


def oxts_poses(path):
    rows = np.array([[float(x) for x in l.split()] for l in Path(path).read_text().splitlines() if l.strip()])
    er = 6378137.0
    scale = math.cos(rows[0, 0] * math.pi / 180)
    poses = []
    for lat, lon, alt, roll, pitch, yaw in rows[:, :6]:
        t = np.array([scale * lon * math.pi * er / 180, scale * er * math.log(math.tan((90 + lat) * math.pi / 360)), alt])
        Rx = np.array([[1, 0, 0], [0, math.cos(roll), -math.sin(roll)], [0, math.sin(roll), math.cos(roll)]])
        Ry = np.array([[math.cos(pitch), 0, math.sin(pitch)], [0, 1, 0], [-math.sin(pitch), 0, math.cos(pitch)]])
        Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        T = np.eye(4)
        T[:3, :3] = Rz @ Ry @ Rx
        T[:3, 3] = t
        poses.append(T)
    T0 = np.linalg.inv(poses[0])
    return np.stack([T0 @ T for T in poses])          # imu-to-world, world = first IMU frame


def load_seq(n=100):
    P2, Rr, Tvc, Tiv = read_calib(SEQ / "calib.txt")
    T_wi = oxts_poses(SEQ / "oxts.txt")[:n]
    K = P2[:, :3].copy()
    t2 = np.linalg.inv(K) @ P2[:, 3]
    T_c2_c0 = np.eye(4)
    T_c2_c0[:3, 3] = t2
    T_c2_w = [T_c2_c0 @ Rr @ Tvc @ Tiv @ np.linalg.inv(T) for T in T_wi]       # world -> camera 2 (rectified)
    imgs = []
    for i in range(n):
        im = cv2.imread(str(SEQ / "image_02" / f"{i:06d}.png"))[:, :, ::-1]
        imgs.append(cv2.resize(im, (im.shape[1] // DS, im.shape[0] // DS), interpolation=cv2.INTER_AREA))
    Ks = K.copy()
    Ks[:2] /= DS
    return dict(imgs=np.stack(imgs).astype(np.float32) / 255, K=Ks, w2c=np.stack(T_c2_w), T_wi=T_wi, Tiv=Tiv, Tvc=Tvc, Rr=Rr,
                T_c2_c0=T_c2_c0)


def velo(i):
    return np.fromfile(SEQ / "velodyne" / f"{i:06d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3]


def psnr(a, b):
    return float(-10 * torch.log10(F.mse_loss(a, b)))


def baselines(S, dev):
    tr = [i for i in range(len(S["imgs"])) if i not in TEST]
    imgs = torch.from_numpy(S["imgs"]).to(dev)
    mean = imgs[tr].mean(0)
    p_mean = float(np.mean([psnr(mean, imgs[i]) for i in TEST]))
    p_near = float(np.mean([psnr(imgs[min(tr, key=lambda j: abs(j - i))], imgs[i]) for i in TEST]))
    return tr, imgs, p_mean, p_near


# ============================================================================ NeRF
def pe(x, L):
    f = 2.0 ** torch.arange(L, device=x.device) * math.pi
    xf = x[..., None] * f
    return torch.cat([x, torch.sin(xf).flatten(-2), torch.cos(xf).flatten(-2)], -1)


class NeRF(nn.Module):
    def __init__(self, Lx=10, Ld=4, W=192):
        super().__init__()
        self.Lx, self.Ld = Lx, Ld
        dx, dd = 3 + 6 * Lx, 3 + 6 * Ld
        self.a = nn.Sequential(nn.Linear(dx, W), nn.ReLU(), nn.Linear(W, W), nn.ReLU(), nn.Linear(W, W), nn.ReLU())
        self.b = nn.Sequential(nn.Linear(W + dx, W), nn.ReLU(), nn.Linear(W, W), nn.ReLU(), nn.Linear(W, W + 1))
        self.c = nn.Sequential(nn.Linear(W + dd, W // 2), nn.ReLU(), nn.Linear(W // 2, 3))

    def forward(self, x, d):
        ex = pe(x, self.Lx)
        h = self.a(ex)
        h = self.b(torch.cat([h, ex], -1))
        sigma, feat = F.softplus(h[..., :1] - 1), h[..., 1:]
        return sigma[..., 0], torch.sigmoid(self.c(torch.cat([feat, pe(d, self.Ld)], -1)))


def rays(S, idx, dev):
    H, W = S["imgs"].shape[1:3]
    v, u = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing="ij")
    Kinv = torch.from_numpy(np.linalg.inv(S["K"])).float().to(dev)
    d_cam = torch.stack([u, v, torch.ones_like(u)], -1) @ Kinv.T
    O, D = [], []
    for i in idx:
        c2w = torch.from_numpy(np.linalg.inv(S["w2c"][i])).float().to(dev)
        d = d_cam @ c2w[:3, :3].T
        O.append(c2w[:3, 3].expand_as(d))
        D.append(d / d.norm(dim=-1, keepdim=True))
    return torch.stack(O), torch.stack(D)          # [n, H, W, 3]


def render_nerf(model, o, d, scale, n=64, near=2.0, far=80.0, train=True):
    t = torch.linspace(0, 1, n, device=o.device)
    disp = 1 / near * (1 - t) + 1 / far * t
    if train:
        disp = disp + (torch.rand(o.shape[0], n, device=o.device) - 0.5) * (1 / near - 1 / far) / n
    z = 1 / disp.expand(o.shape[0], n)
    x = (o[:, None] + d[:, None] * z[..., None]) / scale
    sigma, rgb = model(x, d[:, None].expand_as(x))
    dz = torch.cat([z[:, 1:] - z[:, :-1], torch.full_like(z[:, :1], 1e3)], 1)
    alpha = 1 - torch.exp(-sigma * dz)
    T = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha[:, :-1] + 1e-10], 1), 1)
    w = alpha * T
    return (w[..., None] * rgb).sum(1) + (1 - w.sum(1, keepdim=True))           # white-free: background = 1


def m_nerf(a, job, dev):
    S = load_seq()
    tr, imgs, p_mean, p_near = baselines(S, dev)
    O, D = rays(S, range(len(imgs)), dev)
    scale = float(np.abs(np.linalg.inv(S["w2c"])[:, :3, 3]).max() + 80)
    model = NeRF().to(dev)
    opt = torch.optim.Adam(model.parameters(), 5e-4)
    Otr, Dtr, Ctr = O[tr].reshape(-1, 3), D[tr].reshape(-1, 3), imgs[tr].reshape(-1, 3)
    g = torch.Generator(device=dev).manual_seed(P.SEED)
    t0, step = time.time(), 0
    while step < a.steps and time.time() - t0 < a.minutes * 60:
        idx = torch.randint(0, len(Otr), (a.rays,), device=dev, generator=g)
        loss = F.mse_loss(render_nerf(model, Otr[idx], Dtr[idx], scale), Ctr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        for pg in opt.param_groups:
            pg["lr"] = 5e-4 * 0.1 ** (step / a.steps)
        job.log_step(step, 0, float(loss))
        step += 1
    model.eval()
    ps = []
    with torch.no_grad():
        for i in TEST:
            o, d = O[i].reshape(-1, 3), D[i].reshape(-1, 3)
            out = torch.cat([render_nerf(model, o[k:k + 8192], d[k:k + 8192], scale, train=False) for k in range(0, len(o), 8192)])
            pr = out.view_as(imgs[i]).clamp(0, 1)
            ps.append(psnr(pr, imgs[i]))
            if i == TEST[3]:
                cv2.imwrite(str(job.dir / "test_view_30.png"),
                            (np.concatenate([pr.cpu().numpy(), imgs[i].cpu().numpy()], 0)[:, :, ::-1] * 255).astype(np.uint8))
    torch.save(model.state_dict(), job.dir / "model.pth")
    job.extra(item="NeuralRadianceFields", steps=step, psnr_test=[round(p, 2) for p in ps], psnr_mean_image=round(p_mean, 2),
              psnr_nearest_train_frame=round(p_near, 2), image_size=list(imgs.shape[1:3]), train_frames=len(tr),
              test_frames=TEST, poses="OXTS + KITTI calib", scene_scale_m=round(scale, 1))
    job.res["criteria"]["metric_min"] = round(p_mean, 3)
    job.finish(float(np.mean(ps)))


# ============================================================================ 3D Gaussian splatting (gsplat)
def m_gs(a, job, dev):
    try:
        from gsplat import rasterization
    except Exception as e:      # noqa: BLE001
        job.extra(item="GaussianSplatting", error=f"{type(e).__name__}: {str(e)[:200]}")
        job.finish(None, "blocked", "install")
        return
    S = load_seq()
    tr, imgs, p_mean, p_near = baselines(S, dev)
    H, W = imgs.shape[1:3]
    pts, cols = [], []
    rng = np.random.RandomState(P.SEED)
    for i in tr[::3]:
        pv = velo(i)
        pv = pv[(pv[:, 0] > 1) & (np.linalg.norm(pv, axis=1) < 60)]
        ph = np.c_[pv, np.ones(len(pv))]
        T_w_v = S["T_wi"][i] @ np.linalg.inv(S["Tiv"])
        pw = (ph @ T_w_v.T)[:, :3]
        pc = (np.c_[pw, np.ones(len(pw))] @ S["w2c"][i].T)[:, :3]
        uv = pc @ S["K"].T
        uv = uv[:, :2] / uv[:, 2:3]
        ok = (pc[:, 2] > 1) & (uv[:, 0] >= 0) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
        pw, uv = pw[ok], uv[ok]
        sel = rng.choice(len(pw), min(len(pw), 6000), replace=False)
        pts.append(pw[sel])
        cols.append(S["imgs"][i][uv[sel, 1].astype(int), uv[sel, 0].astype(int)])
    means = torch.tensor(np.concatenate(pts), dtype=torch.float32, device=dev)
    N = len(means)
    color_logit = torch.logit(torch.tensor(np.concatenate(cols), dtype=torch.float32, device=dev).clamp(0.02, 0.98))
    params = {
        "means": nn.Parameter(means),
        "scales": nn.Parameter(torch.full((N, 3), math.log(0.15), device=dev)),
        "quats": nn.Parameter(torch.tensor([1.0, 0, 0, 0], device=dev).repeat(N, 1)),
        "opac": nn.Parameter(torch.full((N,), torch.logit(torch.tensor(0.3)).item(), device=dev)),
        "col": nn.Parameter(color_logit),
    }
    lrs = {"means": 1.6e-4 * 10, "scales": 5e-3, "quats": 1e-3, "opac": 5e-2, "col": 2.5e-2}
    opt = torch.optim.Adam([{"params": [p], "lr": lrs[k]} for k, p in params.items()])
    Kt = torch.from_numpy(S["K"]).float().to(dev)
    vm = torch.from_numpy(S["w2c"]).float().to(dev)
    bg = torch.ones(1, 3, device=dev)

    def render(i):
        img, _, _ = rasterization(params["means"], F.normalize(params["quats"], dim=-1), torch.exp(params["scales"]),
                                  torch.sigmoid(params["opac"]), torch.sigmoid(params["col"]), vm[i:i + 1], Kt[None],
                                  W, H, backgrounds=bg)
        return img[0]
    g = np.random.RandomState(P.SEED)
    t0, step = time.time(), 0
    while step < a.steps and time.time() - t0 < a.minutes * 60:
        i = int(g.choice(tr))
        pr = render(i)
        loss = 0.8 * F.l1_loss(pr, imgs[i]) + 0.2 * F.mse_loss(pr, imgs[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        job.log_step(step, 0, float(loss))
        step += 1
    ps = []
    with torch.no_grad():
        for i in TEST:
            pr = render(i).clamp(0, 1)
            ps.append(psnr(pr, imgs[i]))
            if i == TEST[3]:
                cv2.imwrite(str(job.dir / "test_view_30.png"),
                            (np.concatenate([pr.cpu().numpy(), imgs[i].cpu().numpy()], 0)[:, :, ::-1] * 255).astype(np.uint8))
    torch.save({k: v.detach().cpu() for k, v in params.items()}, job.dir / "gaussians.pth")
    import gsplat
    job.extra(item="GaussianSplatting", steps=step, gaussians=N, gsplat=getattr(gsplat, "__version__", "?"),
              psnr_test=[round(p, 2) for p in ps], psnr_mean_image=round(p_mean, 2), psnr_nearest_train_frame=round(p_near, 2),
              image_size=[H, W], init="LiDAR points of every 3rd training frame, coloured by projection", densification=False)
    job.res["criteria"]["metric_min"] = round(p_mean, 3)
    job.finish(float(np.mean(ps)))


# ============================================================================ scene flow (NSFP)
def chamfer(a, b):
    d = torch.cdist(a, b)
    return d.min(1).values.mean() + d.min(0).values.mean()


def prep_pts(p, rng, n=8192):
    p = p[(p[:, 2] > -1.4) & (np.linalg.norm(p[:, :2], axis=1) < 35)]
    return p[rng.choice(len(p), n, replace=len(p) < n)]


def m_sflow(a, job, dev):
    S = load_seq()
    rng = np.random.RandomState(P.SEED)
    Tiv = S["Tiv"]
    curves, ratios, raw = [], [], []
    for t in range(0, 99, 10):
        src, tgt = prep_pts(velo(t), rng), prep_pts(velo(t + 1), rng)
        # velodyne(t) -> velodyne(t+1) through the OXTS poses
        T = Tiv @ np.linalg.inv(S["T_wi"][t + 1]) @ S["T_wi"][t] @ np.linalg.inv(Tiv)
        src_c = (np.c_[src, np.ones(len(src))] @ T.T)[:, :3]
        s = torch.tensor(src_c, dtype=torch.float32, device=dev)
        tg = torch.tensor(tgt, dtype=torch.float32, device=dev)
        net = nn.Sequential(nn.Linear(3, 128), nn.ReLU(), *[m for _ in range(6) for m in (nn.Linear(128, 128), nn.ReLU())],
                            nn.Linear(128, 3)).to(dev)
        opt = torch.optim.Adam(net.parameters(), 8e-3)
        cur = []
        for it in range(a.iters):
            loss = chamfer(s + net(s), tg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            cur.append(float(loss))
        with torch.no_grad():
            c_flow = float(chamfer(s + net(s), tg))
            c_id = float(chamfer(s, tg))
            c_raw = float(chamfer(torch.tensor(src, dtype=torch.float32, device=dev), tg))
        curves.append(cur)
        ratios.append(c_flow / c_id)
        raw.append(c_raw)
        print(f"pair {t}->{t + 1}: chamfer raw {c_raw:.3f}  ego-comp {c_id:.3f}  with flow {c_flow:.3f}", flush=True)
    mean_curve = np.mean(curves, 0)
    for i, v in enumerate(mean_curve):
        job.log_step(i, 0, float(v))
    job.extra(item="SceneFlow_Estimation", pairs=len(ratios), iters=a.iters, points=8192,
              chamfer_ratio_per_pair=[round(r, 4) for r in ratios], chamfer_raw_mean=round(float(np.mean(raw)), 4),
              note="loss.jsonl = mean over the pairs of the per-iteration Chamfer loss (run-time optimisation, NSFP)")
    job.res["criteria"]["metric_min"] = 0.10
    job.finish(1 - float(np.mean(ratios)))


SPEC = {"nerf": ("NVS", "S-train", "psnr_test_mean", {"loss_drop": 0.8}),
        "gs": ("NVS", "S-train", "psnr_test_mean", {"loss_drop": 0.8}),
        "sflow": ("FLOW", "S-train", "chamfer_improvement", {"loss_drop": 0.8})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(SPEC))
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--rays", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=1000)
    a = ap.parse_args()
    torch.manual_seed(P.SEED)
    np.random.seed(P.SEED)
    grp, stage, metric, crit = SPEC[a.method]

    def body(job):
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        job.extra(seed=P.SEED, sequence="KITTI tracking 0005, frames 0-99")
        globals()["m_" + a.method](a, job, dev)

    P.run_guarded(lambda: P.Job(a.name, grp, stage, metric, criteria=dict(crit)), body)


if __name__ == "__main__":
    main()
