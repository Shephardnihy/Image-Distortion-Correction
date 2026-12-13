"""Reproduce the three-frame pilot comparison from the repository root."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from image_distortion_correction import DisplacementConfig, JointRegistration, OptimizerConfig, RegistrationConfig
from image_distortion_correction.losses import registration_loss

torch.set_num_threads(4)
with np.load("data/pilot_inputs.npz") as a:
    frames, src = [torch.tensor(a[k], dtype=torch.float32, device="cuda")[:, None]
                   for k in ("frames", "registration_frames")]

def score(u):
    return -registration_loss(src[:1], src[1:], u, 0).similarity.mean().item()

images = [frames.mean(0).squeeze().cpu().numpy()]
scores = [score(src.new_zeros((2, 2, 512, 512)))]
fields = []
for name in ("temporal_siren", "dense"):
    cfg = RegistrationConfig(displacement=DisplacementConfig(model=name),
        levels=((256, 256), (512, 512)), extra_stages=0, accumulate=False,
        reduce_deformations=False, optimizer=OptimizerConfig(iterations=12), regularization=20.)
    result = JointRegistration(cfg, device="cuda").fit(frames, registration_images=src)
    u = result.displacements[1:]
    scores.append(score(u))
    images.append(result.reconstruction.squeeze().cpu().numpy())
    fields.append(u[0].cpu().numpy())
    print(name, scores, np.percentile(images[-1], [1,99]), fields[-1].min(), fields[-1].max())
    print("Within-row RMS variation dx,dy", fields[-1].var(axis=2).mean(axis=1)**.5)

plt.rcParams.update({"font.size": 11, "text.color": "#142e44", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#9aaeba"})
fig, ax = plt.subplots(2, 3, figsize=(12, 8.7))
fig.subplots_adjust(left=.06, right=.945, top=.86, bottom=.09, wspace=.25, hspace=.29)
fig.text(.045,.945,"STEM registration   /   Temporal SIREN vs. dense",fontsize=21,weight="bold")
fig.text(.045,.902,"Three HAADF scans   •   512 × 512 pixels   •   Center 128 × 128 crop   •   Shared intensity scale",fontsize=12)
lo, hi = np.percentile(images[0],[.5,99.5])
print(lo,hi)
for a, im, title, value in zip(ax[0],images,["Unregistered","Temporal SIREN","Dense"],scores):
    a.imshow(im[192:320,192:320],cmap="gray",vmin=lo,vmax=hi,interpolation="nearest")
    a.set_title(f"{title}    /    NCC {value:.3f}",weight="bold")
    a.axis("off")
colors = ["#007e82","#c14b1c"]
for j, (field, name) in enumerate(zip(fields,["SIREN","Dense"])):
    for k in range(2):
        a = ax[1,k]
        a.plot(field[k].mean(1),color=colors[j],label=name,lw=1.6,alpha=.87)
        a.set_title(["Horizontal shift  /  dx (px)","Vertical shift  /  dy (px)"][k],weight="bold")
        a.set_xlabel("Scan row   ·   slow axis")
        a.grid(alpha=.2)
        a.set_xlim(0,511)
ax[1,0].legend(frameon=False)
a = ax[1,2]
delta = np.linalg.norm(fields[0]-fields[1],axis=0)
m = a.imshow(delta,cmap="magma",vmin=0,vmax=np.percentile(delta,99))
a.set_title("Field disagreement (px)",weight="bold")
a.set_xlabel("Column   ·   fast axis")
a.set_ylabel("Row")
fig.colorbar(m,ax=a,fraction=.046,pad=.04,extend="max")
fig.text(.045,.015,"Bottom panels: frame 2 relative to frame 1. Curves average each row. Map shows the vector difference magnitude, clipped at the 99th percentile.",fontsize=10)
fig.savefig("data/siren_dense.png",dpi=165)
fig.savefig("data/siren_dense.pdf")
fig.savefig("data/siren_dense_preview.png",dpi=75)
