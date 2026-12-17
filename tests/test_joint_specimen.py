import torch
from image_distortion_correction.joint_specimen import JointSpecimen


def test_joint_gradients_and_gauge():
    torch.manual_seed(42)
    model = JointSpecimen(3,192,width=16)
    f = torch.arange(100)%3
    y = torch.arange(100)
    x = y.flip(0)
    pred, field = model(f,y,x)
    torch.testing.assert_close(pred,model.specimen(torch.stack([x,y],1)))
    with torch.no_grad():
        for w in model.motion.weights:
            w.normal_()
    pred, field = model(f,y,x)
    assert field.mean(1).abs().max()<1e-5
    pred.square().mean().backward()
    for p in model.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
