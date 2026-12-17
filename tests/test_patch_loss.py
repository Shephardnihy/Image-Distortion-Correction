import torch
from image_distortion_correction.patch_loss import inverse_axis, leave_one_out_ncc, patch_loss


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
