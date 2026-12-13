"""Compare fixed-target caching and CUDA Graph replay on saved solver inputs."""
from pathlib import Path
from statistics import median
import json, time
import numpy as np
import torch
from image_distortion_correction.losses import _mass, registration_loss, dirichlet
from image_distortion_correction.deformation import pull
from image_distortion_correction.optimization import reference_smoother

root = Path("data")
out = root / "profile20"
out.mkdir(exist_ok=True)
def cached_loss(target, images):
    dims = (1, 2, 3)
    eps = torch.finfo(torch.float32).tiny
    a = target - _mass(target).sum(dim=dims, keepdim=True)
    norm_a = (a * _mass(a)).sum(dim=dims)
    root_a = norm_a.clamp_min(eps).sqrt()
    def evaluate(field):
        warped, valid = pull(images, field, padding="border")
        overlap = valid.float().mean(dim=dims)
        b = warped - _mass(warped).sum(dim=dims, keepdim=True)
        mb = _mass(b)
        norm_b = (b * mb).sum(dim=dims)
        similarity = -(a * mb).sum(dim=dims) / (root_a * norm_b.clamp_min(eps).sqrt())
        return similarity + dirichlet(field), (overlap >= .5) & (norm_a > eps) & (norm_b > eps)
    return evaluate

def bench(funcs):
    for _ in range(10):
        for f in funcs.values():
            f()
    samples = {k:[] for k in funcs}
    for _ in range(5):
        for name, fn in funcs.items():
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(40):
                fn()
            torch.cuda.synchronize()
            samples[name].append((time.perf_counter()-start)*1000/40)
    return {k:median(v) for k,v in samples.items()}

def check(fn, x):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        static = x.clone()
        for _ in range(5):
            fn(static)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = fn(static)
    torch.cuda.current_stream().wait_stream(stream)
    def replay(inp):
        static.copy_(inp)
        graph.replay()
        return result
    return replay

def run(size):
    def tensor(a):
        return torch.tensor(a, device="cuda", dtype=torch.float32)
    with np.load(root/'reference20_inputs.npz') as data:
        images = tensor(data['registration_frames'][:4])[:,None]
    images = (images-images.amin())/(images.amax()-images.amin())
    with np.load(root/'gpu20_final.stage2.npz') as data:
        field = tensor(data['fields'][1:2])
    factor = 512//size
    images = torch.nn.functional.avg_pool2d(images, factor)
    field = torch.nn.functional.avg_pool2d(field, factor)/factor
    target,moving=images[:1],images[1:2]
    def original(x):
        loss = registration_loss(target,moving,x,2.,ncc="quocmesh")
        return loss.total,loss.valid
    cached = cached_loss(target,moving)
    replay = check(cached,field)
    smooth = reference_smoother(field)
    width = field.new_tensor([.5])
    def cycle(x):
        return smooth(x,width)
    graph_cycle = check(cycle,field)
    for dx in (0., .21, -1.1):
        trial = field + dx
        ref = original(trial)
        for fn in (cached, replay):
            for lhs,rhs in zip(ref,fn(trial)):
                torch.testing.assert_close(lhs,rhs,rtol=0,atol=0)
        torch.testing.assert_close(cycle(trial),graph_cycle(trial),rtol=0,atol=0)
    return bench({name:lambda f=f:f(field) for name,f in (
        ("trial",original),("trial_cached",cached),("trial_cached_graph",replay),
        ("smoothing",cycle),("smoothing_graph",graph_cycle))})

if __name__ == "__main__":
    results={size:run(size) for size in (256,512)}
    print(results)
    (out/"microbench_ms.json").write_text(json.dumps(results,indent=2))
