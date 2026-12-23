"""Joint specimen fitting, motion bases and held-out patch loss."""
import torch

from image_distortion_correction.joint_specimen import JointSpecimen
from image_distortion_correction.shared_row import SharedRowINR
from image_distortion_correction.patch_loss import inverse_axis, leave_one_out_ncc, patch_loss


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


def test_shared_row_bands_and_gradients():
    torch.manual_seed(42)
    model = SharedRowINR(5, 128, depths=(1, 3), ranks=(4, 6), split=8, ceiling=40)
    low, high = model.bases()
    basis = torch.cat([low, high], 1)
    torch.testing.assert_close(basis.T @ basis / 128, torch.eye(10), atol=2e-6, rtol=0)
    for b, band in [(low, model.low), (high, model.high)]:
        torch.testing.assert_close(band @ (band.T @ b), b, atol=3e-6, rtol=1e-5)
    with torch.no_grad():
        for w in model.weights:
            w.normal_()
    dx = sum(model())
    assert dx.mean(0).abs().max() < 1e-5
    assert dx.mean(1).abs().max() < 1e-5
    (dx - torch.randn_like(dx)).square().mean().backward()
    for p in model.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_reference_excludes_self():
    p = torch.tensor([[[1.,2.,3.]], [[3.,2.,1.]]])
    torch.testing.assert_close(leave_one_out_ncc(p), -torch.ones(2,1))
    torch.testing.assert_close(leave_one_out_ncc(p.abs().square()*0),torch.zeros(2,1))


def test_inverse():
    y = torch.tensor([[0.,1.5,2.,4.]])
    t = torch.tensor([[.75,1.75,3.]])
    torch.testing.assert_close(inverse_axis(y,t),torch.tensor([[.5,1.5,2.5]]))


def test_mask_and_gradients():
    torch.manual_seed(42)
    data = torch.randn(4,100,180,requires_grad=True)
    field = torch.full((2,4,100),.2,requires_grad=True)
    profile = torch.full((4,180),.1,requires_grad=True)
    allowed = torch.ones(180,dtype=torch.bool)
    allowed[60:105] = False
    loss = patch_loss(data, field, profile, allowed, torch.Generator().manual_seed(7))
    loss.backward()
    assert data.grad[:,:,60:105].count_nonzero()==0
    for v in [field.grad[0],field.grad[1],profile.grad,data.grad]:
        assert torch.isfinite(v).all() and v.abs().sum()>0
