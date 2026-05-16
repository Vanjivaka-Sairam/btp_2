import sys, gc
sys.path.insert(0, '.')
import torch

PASS = "[PASS]"
FAIL = "[FAIL]"
results = []

try:
    from config import ModelConfig, TrainConfig
    cfg_m = ModelConfig()
    cfg_t = TrainConfig()
    results.append((PASS, "Config", "ModelConfig + TrainConfig OK"))
except Exception as e:
    results.append((FAIL, "Config", str(e))); cfg_m = cfg_t = None

try:
    from models import build_darkhazeir
    model = build_darkhazeir(cfg_m)
    params = model.count_params() / 1e6
    results.append((PASS, "Model build", f"{params:.2f}M parameters"))
except Exception as e:
    results.append((FAIL, "Model build", str(e))); model = None

try:
    from data.dataset import build_dataset
    ds = build_dataset(cfg_t, split='train')
    results.append((PASS, "Dataset", f"{len(ds)} paired training samples"))
except Exception as e:
    results.append((FAIL, "Dataset", str(e))); ds = None

try:
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    low       = batch['low']
    high      = batch['high']
    haze_mask = batch['haze_mask']
    results.append((PASS, "DataLoader", f"low:{tuple(low.shape)} high:{tuple(high.shape)}"))
except Exception as e:
    results.append((FAIL, "DataLoader", str(e))); low = high = haze_mask = None

try:
    model.eval()
    with torch.no_grad():
        pred_eval, x_lol_eval = model(low)
        pred_eval  = torch.clamp(pred_eval,  0, 1)
        x_lol_eval = torch.clamp(x_lol_eval, 0, 1)
    results.append((PASS, "Forward pass",
                    f"pred:{tuple(pred_eval.shape)}  x_lol:{tuple(x_lol_eval.shape)}"))
except Exception as e:
    results.append((FAIL, "Forward pass", str(e))); pred_eval = x_lol_eval = None

try:
    from losses import DarkHazeIRLoss
    criterion = DarkHazeIRLoss(
        lambda_pixel  = cfg_t.lambda_pixel,
        lambda_percep = cfg_t.lambda_percep,
        lambda_edge   = cfg_t.lambda_edge,
        lambda_lol    = cfg_t.lambda_lol,
        lambda_haze   = cfg_t.lambda_haze,
    )
    with torch.no_grad():
        losses = criterion(pred_eval, high, x_lol=x_lol_eval, haze_mask=haze_mask)
    comp_str = "  ".join(f"{k}:{v.item():.3f}" for k, v in losses.items() if k != 'total')
    results.append((PASS, "Loss",
                    f"total={losses['total'].item():.4f}  [{comp_str}]"))
    del pred_eval, x_lol_eval, losses
    gc.collect()
except Exception as e:
    results.append((FAIL, "Loss", str(e)))

try:
    model.train()
    pred_tr, x_lol_tr = model(low)
    pred_tr  = torch.clamp(pred_tr,  0, 1)
    x_lol_tr = torch.clamp(x_lol_tr, 0, 1)
    loss_tr = criterion(pred_tr, high, x_lol=x_lol_tr, haze_mask=haze_mask)
    loss_tr['total'].backward()
    bad_grads = [n for n, p in model.named_parameters()
                 if p.grad is not None and not torch.isfinite(p.grad).all()]
    if bad_grads:
        results.append((FAIL, "Backward pass", f"NaN/Inf grads in: {bad_grads[:3]}"))
    else:
        results.append((PASS, "Backward pass",
                        f"loss={loss_tr['total'].item():.4f}  all grads finite"))
    del pred_tr, x_lol_tr, loss_tr
    gc.collect()
except Exception as e:
    results.append((FAIL, "Backward pass", str(e)))

try:
    from torch.optim import AdamW
    optimizer = AdamW(model.parameters(),
                      lr=cfg_t.learning_rate,
                      weight_decay=cfg_t.weight_decay)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    pred_opt, x_lol_opt = model(low)
    pred_opt  = torch.clamp(pred_opt, 0, 1)
    x_lol_opt = torch.clamp(x_lol_opt, 0, 1)
    loss_opt  = criterion(pred_opt, high, x_lol=x_lol_opt, haze_mask=haze_mask)
    loss_opt['total'].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    results.append((PASS, "Optimizer step", "AdamW step completed OK"))
    del pred_opt, x_lol_opt, loss_opt
    gc.collect()
except Exception as e:
    results.append((FAIL, "Optimizer step", str(e)))

try:
    from torch.optim.lr_scheduler import CosineAnnealingLR
    scheduler = CosineAnnealingLR(optimizer,
                                  T_max=cfg_t.num_epochs,
                                  eta_min=cfg_t.lr_min)
    scheduler.step()
    lr = optimizer.param_groups[0]['lr']
    results.append((PASS, "LR Scheduler",
                    f"CosineAnnealingLR OK  lr after step 1: {lr:.2e}"))
except Exception as e:
    results.append((FAIL, "LR Scheduler", str(e)))

try:
    import lpips
    results.append((PASS, "lpips", "Perceptual loss ENABLED"))
except ImportError:
    results.append(("[WARN]", "lpips",
                    "Not installed — perceptual loss DISABLED (pip install lpips)"))

if torch.cuda.is_available():
    dev = torch.cuda.get_device_name(0)
    mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    results.append((PASS, "CUDA", f"{dev}  {mem:.1f} GB VRAM"))
else:
    results.append(("[WARN]", "CUDA", "No GPU found — training will be slow on CPU"))

print()
print("=" * 70)
print("  DarkHazeIR — Training Readiness Report")
print("=" * 70)
for status, name, detail in results:
    print(f"  {status:<8}  {name:<20}  {detail}")
print("=" * 70)

n_pass = sum(1 for s, _, _ in results if s == PASS)
n_fail = sum(1 for s, _, _ in results if s == FAIL)
n_warn = sum(1 for s, _, _ in results if s == "[WARN]")
print(f"  Result: {n_pass} passed  {n_warn} warnings  {n_fail} failed")
print("=" * 70)
if n_fail == 0:
    print("  STATUS: READY TO TRAIN")
else:
    print("  STATUS: NOT READY — fix FAIL items above")
print("=" * 70)
