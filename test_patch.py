import torch

from model import exact
from patch_study import expectations, route

torch.manual_seed(77)
t = torch.randn(2, 4, 2, dtype=torch.double, requires_grad=True)
z = torch.rand(8, 4, dtype=torch.double, requires_grad=True)
sign = 1.0 - 2 * ((torch.arange(16)[:, None] >> torch.arange(3, -1, -1)) % 2)
a = expectations(z, t)
b = exact(z, t, rotate_basis=True) @ sign.double()
torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-9)
for x, y in zip(
    torch.autograd.grad(a.sum(), (z, t)), torch.autograd.grad(b.sum(), (z, t))
):
    torch.testing.assert_close(x, y, atol=1e-9, rtol=1e-9)
base = torch.randn(20, 3)
other = torch.randn(20, 3)
labels = torch.arange(20) % 3
v = torch.arange(10)
p, active, cut = route(base, other, v, labels)
labels[10:] = (labels[10:] + 1) % 3
assert route(base, other, v, labels)[2] == cut
assert torch.equal(p[~active], base[~active])
print("Circuit values, both gradients and test-label independence passed.")
